# Development

## Layout

| Path | Contents |
|---|---|
| `sharprmt/` | the library: grid operators and solvers (`mac.py`), sharp-interface corrections (`iim.py`), time integration (`timestep.py`), transport, extension and stress (`functions.py`), relaxing branch (`refconf.py`, `viscoelastic.py`), interpolation |
| `examples/` | a minimal, self-contained simulation (printed in the user manual and run by the tests) |
| `docs/` | `method.md`, this page, and the technical and user manuals (LaTeX: `latexmk -pdf <name>.tex`) |
| `benchmarks/` | case drivers, one per validation problem (see `benchmarks/README.md`) |
| `data/` | digitised reference curves from the literature |
| `scripts/figures/` | figure scripts; `run_all.sh` does every run and draws every figure |
| `tests/` | the unit and regression tests |
| `outputs/` | cached results, not tracked |

## Tests

```bash
pip install -e ".[test]"
pytest
```

`pytest.ini` puts the repository root on the path, so the tests can import the drivers. CI runs the
suite on Python 3.10 and 3.11 for every push and pull request.

## Runs and caches

The drivers cache their results under `outputs/<case>/` and read the cache when called again with the
same arguments. The cache name includes the settings below, so
changing one never returns a stale result.

## Settings

The defaults reproduce the validated results. Optional settings are environment variables, read by
the drivers that support them (see each driver's header).

| Variable | Default | Effect |
|---|---|---|
| `SHARPRMT_TIME_SCHEME` | `euler` | `euler` (first order) or `ars222` (second order, `sharprmt/timestep.py`); default transport, stress and stabiliser settings only |
| `SHARPRMT_XI_VELOCITY` | `kink` | transport velocity of the solid fields: `kink` (continued from the solid side) or `grid` |
| `SHARPRMT_SOLID_VISC` | `0` | artificial solid viscosity α ρ c_s Δx (α = 0.4 stabilises stiff solids at low viscosity); `iim_tg_cases.py` with the first-order scheme |
| `SHARPRMT_LID_SLS` | unset | lid-driven case with a standard linear solid, `"mu_s,G,tau"` |

## Open work

- Replace the first-order time steps still written out in the drivers by `SharpSolver`
  (`sharprmt/timestep.py`), guarded by the regression tests.
- Second-order accuracy of the velocity right at the interface.
- An implicit elastic force, to lift the elastic time-step limit.
- Several bodies and contact.
- Viscosity and density contrast.
- Three dimensions.
