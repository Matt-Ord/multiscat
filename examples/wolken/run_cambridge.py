"""
Generate reference data with the Cambridge Atom Scattering Centre's Multiscat.

Needs git, make and gfortran. Downloads the original FORTRAN code, builds it,
runs it on Wolken's He-LiF problem and saves cambridge_specular.json, so that
plot_validation.py can be run without a Fortran compiler.

The solver source is unmodified. Only the array sizes in multiscat.inc are
changed, to allow a finely tabulated potential with few Fourier components.
"""

# Building and running the FORTRAN needs git and make from the path
# ruff: file-ignore[S603, S607]
import json
import os
import re
import resource
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from potential import HELIUM_MASS, MORSE_PARAMETERS, UNIT_CELL, Z_HEIGHT
from scipy.constants import angstrom, atomic_mass, electron_volt, hbar

HERE = Path(__file__).parent
OUTPUT = HERE / "cambridge_specular.json"
REPOSITORY = "https://github.com/Cambridge-Atom-Scattering-Centre/Multiscat"
COMMIT = "29c1a6ad40458b649906e7455e322327838fcb06"
SOURCE = HERE.parents[1] / "data" / "cambridge_multiscat"

ARRAY_SIZES = {
    "NZFIXED_MAX": 20001,  # z points of the input potential  # cspell: disable-line
    # Fourier components of the input potential
    "NVFCFIXED_MAX": 16,  # cspell: disable-line
    "nfcx": 16,  # cspell: disable-line
    "nmax": 256,  # diffraction channels  # cspell: disable-line
}
Z_MIN, Z_MAX = 0.0, round(Z_HEIGHT / angstrom, 6)  # angstrom
THETA, PHI = 40.0, 0.0  # degrees, as for figure 7 of Wolken
MEV = 1e-3 * electron_volt
N_Z_POTENTIAL = ARRAY_SIZES["NZFIXED_MAX"]  # cspell: disable-line
MAX_CLOSED_ENERGY = (
    200  # dmax, largest k_parallel^2 - k^2 of a channel, A^-2  # cspell: disable-line
)
MAX_INDEX = 6  # imax, largest Fourier index of a channel
# Above 5 the FORTRAN demands 1e-10, which its single precision cannot reach
SIGNIFICANT_FIGURES = 5
FOURIER_LABELS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
# The constant hbar^2 / (amu A^2 meV) assumed by the FORTRAN, in single precision
FORTRAN_HBAR_SQUARED = float(np.float32(4.18020))

E_MIN, E_MAX = 0.01, 14.0  # meV
COARSE_STEP = 0.1
MIN_STEP = 2e-4
TOLERANCE = 5e-3  # largest allowed error of linear interpolation
N_WORKERS = min(6, os.cpu_count() or 1)


def build_executable() -> Path:
    if not SOURCE.exists():
        subprocess.run(["git", "clone", REPOSITORY, str(SOURCE)], check=True)
    subprocess.run(["git", "-C", str(SOURCE), "fetch", "-q"], check=True)
    subprocess.run(["git", "-C", str(SOURCE), "checkout", "-q", COMMIT], check=True)
    build = SOURCE.parent / "cambridge_build"
    shutil.rmtree(build, ignore_errors=True)
    shutil.copytree(SOURCE, build, ignore=shutil.ignore_patterns(".git", "multiscat"))

    include = build / "multiscat.inc"
    text = include.read_text()
    for name, size in ARRAY_SIZES.items():
        text, count = re.subn(rf"\b{name} = \d+", f"{name} = {size}", text)
        if count != 1:
            msg = f"Could not set {name} in multiscat.inc"
            raise RuntimeError(msg)
    include.write_text(text)

    for stale in build.glob("*.o"):
        stale.unlink()
    subprocess.run(["make", "-s", "-C", str(build)], check=True)
    return build / "multiscat"


def write_inputs(directory: Path) -> None:
    """Write the potential and configuration in the format of the FORTRAN code."""
    z = np.linspace(Z_MIN, Z_MAX, N_Z_POTENTIAL)
    depth = MORSE_PARAMETERS.depth / MEV
    decay = np.exp(
        -(z - MORSE_PARAMETERS.offset / angstrom)
        / (MORSE_PARAMETERS.height / angstrom),
    )
    specular = depth * (decay**2 - 2 * decay)
    # Wolken eq. 14: V1 cos(x) contributes V1 / 2 to each of the two components
    corrugated = -MORSE_PARAMETERS.beta * depth * decay**2

    (directory / "FourierLabels.in").write_text(
        "".join(f"{i} {j}\n" for i, j in FOURIER_LABELS),
    )
    with (directory / "pot10001.in").open("w") as f:
        f.write("Wolken He-LiF potential, meV\n" * 5)
        for label in FOURIER_LABELS:
            values = specular if label == (0, 0) else corrugated
            f.writelines(f"({value:.16e}, 0.0)\n" for value in values)

    # The FORTRAN takes the mass in amu, rescaled here to use the exact hbar
    hbar_squared = hbar**2 / (atomic_mass * angstrom**2 * MEV)
    mass = HELIUM_MASS / atomic_mass * FORTRAN_HBAR_SQUARED / hbar_squared
    lattice = UNIT_CELL / angstrom
    config = [
        "FourierLabels.in",
        "scatCond.in",
        0,  # output the specular intensity only
        0,  # GMRES preconditioner flag
        SIGNIFICANT_FIGURES,
        len(FOURIER_LABELS),
        f"{Z_MIN},{Z_MAX}",
        MORSE_PARAMETERS.depth / MEV,
        MAX_CLOSED_ENERGY,
        MAX_INDEX,
        lattice,
        0,
        lattice,
        N_Z_POTENTIAL,
        Z_MIN,
        Z_MAX,
        10001,
        10001,
        repr(float(mass)),
    ]
    (directory / "Multiscat.conf").write_text("".join(f"{v}\n" for v in config))


def run_batch(executable: Path, energies: list[float]) -> list[tuple[float, float]]:
    """Run the FORTRAN code, giving (specular intensity, total flux) per energy."""
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        write_inputs(directory)
        (directory / "scatCond.in").write_text(
            "Energy (meV), theta, phi\n"
            + "".join(f"{e!r},{THETA},{PHI}\n" for e in energies),
        )
        output = subprocess.run(
            [str(executable), "Multiscat.conf"],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    # Results are lines of five fixed width numbers: E, theta, phi, I00, sum
    number = r"\s*-?\d\.\d{6}E[+-]\d\d"
    results = [
        (float(line[42:56]), float(line[56:70]))
        for line in output.splitlines()
        if re.fullmatch(f"(?:{number}){{5}}", line)
    ]
    if len(results) != len(energies) or any(i < 0 for i, _ in results):
        msg = f"FORTRAN Multiscat failed:\n{output[-2000:]}"
        raise RuntimeError(msg)
    return results


def run(executable: Path, energies: list[float]) -> list[tuple[float, float]]:
    batches = [energies[i::N_WORKERS] for i in range(N_WORKERS)]
    results: list[tuple[float, float]] = [(0.0, 0.0)] * len(energies)
    with ThreadPoolExecutor(N_WORKERS) as executor:
        outputs = executor.map(
            lambda b: run_batch(executable, b) if b else [],
            batches,
        )
        for i, output in enumerate(outputs):
            results[i::N_WORKERS] = output
    return results


def adaptive_scan(executable: Path) -> tuple[list[float], list[float], float]:
    """Sample the specular intensity, refining around sharp resonances."""
    values: dict[float, float] = {}
    flux_error = 0.0

    def evaluate(energies: set[float]) -> None:
        nonlocal flux_error
        new = sorted(energies - values.keys())
        for energy, (specular, flux) in zip(new, run(executable, new), strict=True):
            values[energy] = specular
            flux_error = max(flux_error, abs(flux - 1))

    n_coarse = round(E_MAX / COARSE_STEP)
    coarse = np.array([E_MIN, *np.linspace(COARSE_STEP, E_MAX, n_coarse)])
    intervals = list(zip(coarse[:-1].tolist(), coarse[1:].tolist(), strict=True))
    evaluate(set(coarse.tolist()))
    while intervals:
        evaluate({0.5 * (low + high) for low, high in intervals})
        refined = []
        for low, high in intervals:
            mid = 0.5 * (low + high)
            error = abs(values[mid] - 0.5 * (values[low] + values[high]))
            if error > TOLERANCE and high - low > 2 * MIN_STEP:
                refined += [(low, mid), (mid, high)]
        intervals = refined

    energies = sorted(values)
    return energies, [values[e] for e in energies], flux_error


if __name__ == "__main__":
    # The FORTRAN puts large arrays on the stack
    _soft, hard = resource.getrlimit(resource.RLIMIT_STACK)  # cspell: disable-line
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))  # cspell: disable-line

    energies, specular, flux_error = adaptive_scan(build_executable())
    OUTPUT.write_text(
        json.dumps(
            {
                "description": (
                    "Specular intensity of 4He on Wolken's LiF potential "
                    "(beta=0.1, theta=40 deg, phi=0)"
                ),
                "source": f"{REPOSITORY} at {COMMIT}",
                "theta_deg": THETA,
                "phi_deg": PHI,
                "z_range_angstrom": [Z_MIN, Z_MAX],
                "max_closed_energy": MAX_CLOSED_ENERGY,
                "max_index": MAX_INDEX,
                "significant_figures": SIGNIFICANT_FIGURES,
                "max_flux_error": flux_error,
                "energy_mev": energies,
                "specular_intensity": specular,
            },
        )
        + "\n",
    )
