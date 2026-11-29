"""
Validate multiscat against Cambridge Multiscat on Wolken's He-LiF problem.

Compares the specular intensity of 4He as a function of incident energy, under
the conditions of figure 7 of Wolken (J. Chem. Phys. 58, 3047, 1973). The results
of the original FORTRAN code are stored in cambridge_specular.json (see
run_cambridge.py), so no Fortran compiler is needed.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from conditions import CONVERGED, build_potential, specular_intensity
from slate_core import plot
from slate_core.util import cached

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _solve_specular(energy_mev: float, potential) -> float:  # noqa: ANN001
    intensity, _flux = specular_intensity(
        energy_mev,
        potential,
        CONVERGED,
        backend="scipy",
    )
    return intensity


@cached(Path(__file__).parents[2] / "data" / "wolken_specular.multiscat.pkl")
def _calculate_specular(energies: list[float]) -> np.ndarray:
    solve = partial(_solve_specular, potential=build_potential(CONVERGED))
    # The workers would otherwise each start many threads, and run far slower
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor() as executor:
        return np.array(list(executor.map(solve, energies)))


def plot_intensity(
    ax: Axes,
    energies: list[float],
    original: np.ndarray,
    new: np.ndarray,
) -> None:
    """Plot the specular intensity calculated by each code."""
    ax.plot(energies, original, label="original")
    ax.plot(energies, new, linestyle="--", label="multiscat")
    ax.set_ylabel("Intensity")
    ax.legend()


def plot_difference(
    ax: Axes,
    energies: list[float],
    original: np.ndarray,
    new: np.ndarray,
) -> None:
    """Plot the absolute difference between the two codes."""
    ax.plot(energies, np.abs(new - original))
    ax.set_ylabel("Error")
    ax.set_xlabel("Incident energy (meV)")


if __name__ == "__main__":
    reference = json.loads(
        (Path(__file__).parent / "cambridge_specular.json").read_text("utf-8"),
    )
    energies = reference["energy_mev"]
    original = np.array(reference["specular_intensity"])
    new = _calculate_specular(energies)

    fig, (ax_intensity, ax_difference) = plt.subplots(
        2,
        1,
        sharex=True,
        height_ratios=(3, 1),
        layout="constrained",
    )
    plot_intensity(ax_intensity, energies, original, new)
    plot_difference(ax_difference, energies, original, new)
    fig.show()

    plot.wait_for_close()
