## Wolken HeLi Scattering from a Corrugated Surface

This example demonstrates how to use multiscat to simulate scattering from the
Wolken HeLi surface.

This model was originally developed by [Wolken (1973)](https://doi.org/10.1063/1.1679617).
It was used in [Manolopoulos et al. (1990)](https://doi.org/10.1039/FT9908601641) to compare
the performance of the Log-Derivative technique, which we use here as a comparison.

### Validation against Cambridge Multiscat

`plot_validation.py` calculates the specular intensity of 4He as a function of
incident energy, under the conditions of figure 7 of Wolken (beta = 0.1,
theta = 40 deg, phi = 0), and compares it to the
[original FORTRAN code](https://github.com/Cambridge-Atom-Scattering-Centre/Multiscat).
Wolken used 29 channels, so the curves here, which are converged, are not
identical to the original.

The arrows are Wolken's analytic positions. B is a bound state (selective
adsorption) resonance, where the energy of motion normal to the surface in a
closed diffraction channel matches a bound level of the laterally averaged
potential. T is a threshold, where a diffraction channel opens.

The FORTRAN results are stored in `cambridge_specular.json`, so no Fortran
compiler is needed:

```sh
uv run --extra dev python examples/wolken/plot_validation.py
```

Only the specular intensities are cached (in `data/`). Add `--recompute` after
changing the potential or the solver.

To regenerate the FORTRAN data (needs `git`, `make` and `gfortran`):

```sh
uv run python examples/wolken/run_cambridge.py
```
