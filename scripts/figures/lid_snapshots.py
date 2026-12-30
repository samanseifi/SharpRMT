"""Snapshots of the soft disc in the lid-driven cavity at the times of Jain et al. (2019), Fig. 16, for
main_figures.py. Cached in outputs/iim_lid/. Usage: python scripts/figures/lid_snapshots.py [N=192]
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]
from iim_lid_disc import run_sharp, OUT, XI_VELOCITY, TIME_SCHEME

TIMES = [1.17, 2.34, 3.52, 4.69, 5.86, 7.03, 8.20]

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 192
    fn = os.path.join(OUT, f"snaps_gform{'' if XI_VELOCITY == 'grid' else '_' + XI_VELOCITY}{'' if TIME_SCHEME == 'euler' else '_' + TIME_SCHEME}_N{N}.npz")
    if not os.path.isfile(fn):
        _, snaps = run_sharp(N, 4.0, TIMES[-1] + 0.05, snap_times=TIMES)
        os.makedirs(OUT, exist_ok=True); np.savez(fn, snaps=np.array(snaps, dtype=object))
    print("snapshots in", fn)
