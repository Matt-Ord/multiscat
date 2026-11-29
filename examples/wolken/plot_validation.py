"""
Validate multiscat against Cambridge Multiscat on Wolken's He-LiF resonances.

Calculates the specular intensity of Wolken figure 7 (J. Chem. Phys. 58, 3047,
1973) with the scipy backend, and compares it to the results of the Cambridge
FORTRAN code stored in cambridge_specular.json (see run_cambridge.py), so no
Fortran compiler is needed. Unlike Wolken, who used 29 channels, both
calculations are converged.

    python plot_validation.py [output.pdf] [--recompute]

The specular intensities are cached in the data directory. Pass --recompute
after changing the potential or the solver.
"""

import os

# One thread per worker process, set before numpy is imported
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np
from slate_core.util import cached

mpl.use("Agg")

import matplotlib.pyplot as plt
from conditions import CONVERGED, Resolution, build_potential, specular_intensity

if TYPE_CHECKING:
    from matplotlib.axes import Axes

HERE = Path(__file__).parent
REFERENCE = HERE / "cambridge_specular.json"
CACHE = HERE.parents[1] / "data"

# Energies (meV) of the arrows on Wolken figure 7, taken from his table V.
# B: bound state (selective adsorption) resonance, where a closed diffraction
# channel matches a bound level of the laterally averaged potential.
# T: threshold, where a diffraction channel opens.
WOLKEN_ARROWS = [
    ("B", 2.10),
    ("B", 2.34),
    ("T", 2.82),
    ("B", 3.43),
    ("T", 4.36),
    ("B", 5.03),
    ("B", 8.16),
    ("T", 8.52),
    ("B", 9.79),
    ("B", 10.80),
    ("B", 13.22),
]

MARKER_SPACING = 0.2  # meV between the reference markers which are drawn
LABEL_SPACING = 0.4  # meV, below which arrow labels would collide


@dataclass(frozen=True)
class Colors:
    """Colours of the curves."""

    new: str = "#2a78d6"
    reference: str = "#eb6834"
    difference: str = "0.25"


_worker_state: dict = {}


def _initialize_worker(resolution: Resolution) -> None:
    _worker_state["potential"] = build_potential(resolution)


def _calculate(energy: float, resolution: Resolution) -> float:
    # The solver prints progress, which is unreadable from many processes
    with (
        Path(os.devnull).open("w") as sink,
        contextlib.redirect_stdout(sink),
        contextlib.redirect_stderr(sink),
    ):
        value, _flux = specular_intensity(
            energy,
            _worker_state["potential"],
            resolution,
            backend="scipy",
        )
    return value


def _cache_path(energies: np.ndarray, resolution: Resolution) -> Path:
    key = hashlib.sha256(
        energies.tobytes() + json.dumps(resolution.as_dict()).encode(),
    ).hexdigest()[:12]
    return CACHE / f"wolken_specular.{key}.pkl"


@cached(_cache_path)
def calculate_specular(energies: np.ndarray, resolution: Resolution) -> np.ndarray:
    """Solve at each energy, keeping (and caching) only the specular intensity."""
    with ProcessPoolExecutor(
        initializer=_initialize_worker,
        initargs=(resolution,),
    ) as executor:
        values = executor.map(
            partial(_calculate, resolution=resolution),
            energies.tolist(),
            chunksize=4,
        )
        return np.array(list(values))


@dataclass(frozen=True)
class Comparison:
    """Specular intensities from each code at the same energies."""

    energies: np.ndarray
    new: np.ndarray
    cambridge: np.ndarray


def load_comparison(*, recompute: bool = False) -> Comparison:
    reference = json.loads(REFERENCE.read_text())
    energies = np.array(reference["energy_mev"])
    calculate = calculate_specular.call_cached if recompute else calculate_specular
    return Comparison(
        energies,
        calculate(energies, CONVERGED),
        np.array(reference["specular_intensity"]),
    )


def draw(
    ax: Axes,
    ax_difference: Axes,
    data: Comparison,
    colors: Colors | None = None,
) -> None:
    """Draw the comparison onto a pair of axes which share an energy axis."""
    colors = colors or Colors()
    energies = data.energies
    ax.plot(energies, data.new, color=colors.new, label="multiscat")
    targets = np.arange(energies[0], energies[-1], MARKER_SPACING)
    markers = np.unique(np.abs(energies[:, None] - targets).argmin(axis=0))
    ax.plot(
        energies[markers],
        data.cambridge[markers],
        linestyle="none",
        marker="o",
        markerfacecolor="none",
        markeredgecolor=colors.reference,
        label="original",
    )
    ax.set_ylabel("Specular intensity")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="upper right")

    # Wolken's predicted positions, as arrows above the axes
    for index, (label, energy) in enumerate(WOLKEN_ARROWS):
        # Stagger the labels of neighbouring arrows which would collide
        close = index > 0 and energy - WOLKEN_ARROWS[index - 1][1] < LABEL_SPACING
        ax.annotate(
            label,
            xy=(energy, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 21 if close else 11),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
            arrowprops={"arrowstyle": "->", "shrinkB": 0},
        )

    ax_difference.plot(
        energies,
        np.abs(data.new - data.cambridge),
        color=colors.difference,
    )
    ax_difference.set_ylabel("|difference|")
    ax_difference.set_ylim(0, 1e-5)
    ax_difference.set_yticks([0, 5e-6, 1e-5])
    ax_difference.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    # The power of ten goes inside the axes, to keep the two panels close
    ax_difference.yaxis.get_offset_text().set_visible(False)
    ax_difference.text(
        0.01,
        0.95,
        r"$\times 10^{-5}$",
        transform=ax_difference.transAxes,
        va="top",
        fontsize=8,
    )
    ax_difference.set_xlabel("Incident energy (meV)")
    ax_difference.set_xlim(0, 14)


def print_summary(data: Comparison) -> None:
    difference = np.abs(data.new - data.cambridge)
    worst = int(difference.argmax())
    print(f"Energies compared: {data.energies.size}")
    print(
        f"Max difference {difference[worst]:.2e} at {data.energies[worst]:.4f} meV, "
        f"median {np.median(difference):.2e}",
    )


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--recompute"]
    output = Path(arguments[0]) if arguments else HERE / "wolken_validation.pdf"
    comparison = load_comparison(recompute="--recompute" in sys.argv)

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, (axes, axes_difference) = plt.subplots(
        2,
        1,
        figsize=(6.3, 4.2),
        sharex=True,
        height_ratios=(3, 1.3),
        layout="constrained",
    )
    draw(axes, axes_difference, comparison)
    for a in (axes, axes_difference):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(output)

    print_summary(comparison)
    print(f"Saved {output}")
