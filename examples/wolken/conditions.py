"""Shared set-up of Wolken's He-LiF problem (J. Chem. Phys. 58, 3047, 1973)."""

import warnings
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from scipy.constants import angstrom, atomic_mass, electron_volt
from slate_core import basis
from slate_quantum import operator

from multiscat import get_scattering_matrix
from multiscat.basis import (
    as_scattering_potential,
    scattering_metadata_from_stacked_delta_x,
)
from multiscat.config import OptimizationConfig, ScatteringCondition

MEV = 1e-3 * electron_volt
HELIUM_4_MASS = 4.002602 * atomic_mass
UNIT_CELL = 2.84 * angstrom
# Wolken eq. 14, with the surface shifted to z = 3 A inside the box
MORSE_PARAMETERS = operator.build.CorrugatedMorseParameters(
    depth=7.63 * MEV,
    height=(1.0 / 1.1) * angstrom,
    offset=3.0 * angstrom,
    beta=0.10,
)
# Conditions of Wolken figure 7
THETA = np.deg2rad(40)
PHI = 0.0


@dataclass(frozen=True)
class Resolution:
    """Numerical parameters of the close-coupling calculation."""

    n_xy: int  # diffraction channels along each reciprocal vector
    n_z: int  # Lobatto points
    z_height: float  # length of the box in angstrom
    precision: float = 1e-9

    def as_dict(self) -> dict[str, float]:
        """Get the parameters, for saving alongside results."""
        return asdict(self)


# Doubling the box or adding channels changes the specular intensity by < 0.001
CONVERGED = Resolution(n_xy=12, n_z=150, z_height=16)


def build_potential(resolution: Resolution):  # noqa: ANN201
    metadata = scattering_metadata_from_stacked_delta_x(
        (
            np.array([UNIT_CELL, 0, 0]),
            np.array([0, UNIT_CELL, 0]),
            np.array([0, 0, resolution.z_height * angstrom]),
        ),
        (resolution.n_xy, resolution.n_xy, resolution.n_z),
    )
    return as_scattering_potential(
        operator.build.corrugated_morse_potential(metadata, MORSE_PARAMETERS),
        metadata,
    )


def specular_intensity(
    energy_mev: float,
    potential,  # noqa: ANN001
    resolution: Resolution,
    *,
    backend: Literal["fortran", "scipy"],
) -> tuple[float, float]:
    """Get the specular intensity, and the total flux as a unitarity check."""
    condition = ScatteringCondition.from_angles(
        mass=HELIUM_4_MASS,
        energy=energy_mev * MEV,
        theta=THETA,
        phi=PHI,
        potential=potential,
    )
    config = OptimizationConfig(precision=resolution.precision, max_iterations=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        s_matrix = get_scattering_matrix(condition, config, backend=backend)
    intensities = np.real(
        s_matrix.with_basis(
            basis.transformed_from_metadata(s_matrix.basis.metadata()),
        ).raw_data,
    )
    # Closed channels carry no flux
    k = np.array(condition.incident_k)
    g = 2 * np.pi / UNIT_CELL
    m = np.fft.fftfreq(resolution.n_xy, 1 / resolution.n_xy)  # cspell: disable-line
    open_channels = (
        (k[0] + g * m[:, None]) ** 2 + (k[1] + g * m[None, :]) ** 2
    ) < np.dot(k, k)
    return float(intensities[0]), float(
        np.sum(intensities.reshape(open_channels.shape)[open_channels]),
    )
