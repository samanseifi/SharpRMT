# Validation cases

Run from the repository root, for example `python benchmarks/iim_tg_cases.py jain_rm 64`. Each file's
docstring gives the setup and the arguments. Results are cached under `outputs/`; a second call with the
same arguments reads the cache.

| Driver | Case | Compared with |
|---|---|---|
| `constitutive.py` | relaxing branch: shear, step strain, oscillation, extension | exact solutions |
| `iim_eigenstress.py`, `iim_eigenstress_pressure.py` | steady Stokes flow driven by a stressed ellipse | exact solution |
| `iim_nonuniform_stress.py` | non-uniform isotropic stress in a disc | exact solution, no flow |
| `iim_wall_static.py` | the static tests next to a no-slip wall | exact solution, successive grids |
| `iim_layer_shear.py` | viscoelastic layer in oscillatory shear | exact solution |
| `iim_transport_tests.py` | transport of the reference map alone | exact shapes |
| `iim_moving_disc.py`, `iim_moving_convergence.py`, `iim_pressure_jitter.py` | stretched disc carried across the grid | successive grids, smoothness of the pressure |
| `iim_galilean.py` | released disc in moving frames | the same disc at rest |
| `iim_vortex_disc.py` | disc in a single vortex | successive grids |
| `iim_tg_cases.py` | discs in the four-cell Taylor–Green vortex | Jain et al. (2019), Zhao et al. (2008) |
| `iim_lid_disc.py` | disc in a lid-driven cavity | Casquero et al. (2018), Sugiyama et al. (2011) |
| `iim_disc_shear.py` | elastic and viscoelastic disc in plane shear | steady-state theory |

Reference curves read from published figures are in `data/`.
