"""Wolken's corrugated Morse model of the He-LiF interaction."""

import numpy as np
from scipy.constants import (  # type: ignore[import-untyped]
    angstrom,
    atomic_mass,
    electron_volt,
)
from slate_core import array, plot
from slate_quantum import operator

from multiscat.basis import (
    as_scattering_potential,
    scattering_metadata_from_stacked_delta_x,
)

HELIUM_MASS = 4.002602 * atomic_mass
HELIUM_ENERGY = 20 * electron_volt * 10**-3

UNIT_CELL = 2.84 * angstrom
Z_HEIGHT = 16 * angstrom

# Wolken eq. 14, with the surface shifted to z = 3 A inside the box
MORSE_PARAMETERS = operator.build.CorrugatedMorseParameters(
    depth=7.63 * electron_volt * 10**-3,
    height=(1.0 / 1.1) * angstrom,
    offset=3.0 * angstrom,
    beta=0.10,
)


def build_potential(shape: tuple[int, int, int]):  # noqa: ANN201
    """Build the potential on a grid of (x, y, z) points."""
    metadata = scattering_metadata_from_stacked_delta_x(
        (
            np.array([UNIT_CELL, 0, 0]),
            np.array([0, UNIT_CELL, 0]),
            np.array([0, 0, Z_HEIGHT]),
        ),
        shape,
    )
    return as_scattering_potential(
        operator.build.corrugated_morse_potential(metadata, MORSE_PARAMETERS),
        metadata,
    )


if __name__ == "__main__":
    shape = (12, 12, 70)
    fig, ax, mesh = plot.array_against_axes_2d(
        array.extract_diagonal(build_potential(shape)),
        axes=(0, 2),
    )
    # Truncate at the classical turning point
    mesh.set_clim(None, HELIUM_ENERGY)
    ax.set_title(
        (
            "A corrugated Morse potential as used by wolken for He-Li scattering,\n"
            f"in a lobatto basis with ({shape}) points"
        ),
    )
    fig.show()
    plot.wait_for_close()
