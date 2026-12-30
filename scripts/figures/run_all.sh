#!/bin/bash
# Every run behind the figures, then the figures. Second-order time scheme; one single-threaded job at a
# time. Runs are cached under outputs/, so the script can be stopped and started again. Takes days.
# Usage: scripts/figures/run_all.sh [figure directory]
cd "$(dirname "$0")/../.." || exit 1
FIG=${1:-outputs/figures}; mkdir -p "$FIG"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SHARPRMT_TIME_SCHEME=ars222
B=benchmarks; S=scripts/figures
r() { echo "[$(date +%H:%M)] $*"; nice -n 19 python3 -W ignore "$@"; }

# disc in a vortex: convergence
for N in 32 64 128 256 512; do
    r -c "import sys; sys.path[:0] = ['.', '$B']; import iim_vortex_disc as V
V.cached($N); V.sampled($N); V.sampled($N, scheme='euler')
if $N < 512: V.cached($N, tau=0.25); V.sampled($N, 0.25)"
done
# discs in the four-cell Taylor-Green vortex
for N in 64 128 256; do r $B/iim_tg_cases.py jain_rm $N; done
r $S/tg_snapshots.py
r $B/iim_tg_cases.py neo 128
for tau in 1 0.25; do r $B/iim_tg_cases.py sls 128 $tau gform; done
r $B/iim_tg_cases.py jain_sls 128 1 gform
# the transported form of the relaxing branch, for comparison (first-order scheme only)
for tau in 1 0.25; do SHARPRMT_TIME_SCHEME=euler r $B/iim_tg_cases.py sls 128 $tau conf; done
# soft disc in the lid-driven cavity
for N in 128 192; do r $B/iim_lid_disc.py $N 4 50; done
r $S/lid_snapshots.py 192
r $B/iim_lid_disc.py 128 1 24
for f in 8 4 2 1 0.5; do r $B/iim_lid_disc.py 96 $f 1.5; done
for sls in 0.05,0.05,inf 0.05,0,inf 0.05,0.05,10 0.05,0.05,3 0.05,0.05,1 0.05,0.05,0.3; do
    SHARPRMT_LID_SLS=$sls r $B/iim_lid_disc.py 128 4 24
done
# solid fields moved with the grid velocity, for comparison
export SHARPRMT_XI_VELOCITY=grid
r $B/iim_tg_cases.py jain_rm 128; r $B/iim_tg_cases.py neo 128
for tau in 1 0.25; do r $B/iim_tg_cases.py sls 128 $tau gform; done
for N in 128 192; do r $B/iim_lid_disc.py $N 4 24; done
unset SHARPRMT_XI_VELOCITY
# layer in oscillatory shear, with both time schemes
r $B/iim_layer_shear.py conv; r $B/iim_layer_shear.py sweep 128
SHARPRMT_TIME_SCHEME=euler r $B/iim_layer_shear.py conv
# disc in plane shear at two confinements; the slow cases run longer
for c in 0.05 0.1 0.2 0.3 0.4 0.6; do r $B/iim_disc_shear.py --small elastic $c 192; r $B/iim_disc_shear.py elastic $c 96; done
for N in 64 128; do r $B/iim_disc_shear.py elastic 0.2 $N; done
for c in 0.4 0.2; do for w in 0.1 0.3 1 3 10; do
    r $B/iim_disc_shear.py --small sls $c $w 192; r $B/iim_disc_shear.py sls $c $w 96
done; done
r $B/iim_disc_shear.py --small elastic 0.6 192 12; r $B/iim_disc_shear.py elastic 0.6 96 12
for c in 0.4 0.2; do for wt in "1 20" "3 35"; do set -- $wt
    r $B/iim_disc_shear.py --small sls $c $1 192 $2; r $B/iim_disc_shear.py sls $c $1 96 $2
done; done

r $S/main_figures.py "$FIG" conv static lid snaps
for w in lid_energy lid_sls transport tg_snaps; do r $S/main_figures.py "$FIG" $w; done
r $S/tg_energy.py "$FIG/sharp_disc_tg_energy.png"
r $S/shear_figures.py "$FIG"
r $S/sls_figures.py "$FIG"
r $S/lid_temporal.py "$FIG/lid_temporal.png"
r $S/quoted_numbers.py
