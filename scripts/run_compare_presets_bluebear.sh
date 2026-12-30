#!/bin/bash
# Task 10 phase C: build the preset sensitivity comparison from a finished sens_<id> grid.
#
#   cd /rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
#   CMSNE_SENS_DIR=sens_64909327 sbatch scripts/run_compare_presets_bluebear.sh
#
# compare_presets.py reads every class pickle to get rate-weighted z quantiles, ESS and the
# top-10% z-edge share, so this is real analysis and must not run on the login node. It loads
# one pickle at a time and frees it (analyse_preset: pickle.load -> del pkl), so the peak is set
# by the LARGEST SINGLE class, not the 77G grid total: lensed_Ia at ~2.6G of pickle, ~17 GB by
# the ~6.5 GB-per-GB rule. 96G leaves generous room for the bootstrap arrays.
#
# --brute15-dir checks that preset 'legacy' reproduces the brute15 annual rates within MC error.
#SBATCH --job-name=cmsne-compare-presets
#SBATCH --output=slurm_logs/compare-%j.out
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --constraint=icelake
#SBATCH --mail-type=END,FAIL

set -euo pipefail
module purge
module load bluebear
module load bear-apps/2021b
module load Python/3.9.6-GCCcore-11.2.0
module load SciPy-bundle/2021.10-foss-2021b
module load astropy/5.0.4-foss-2021b
module load matplotlib/3.4.3-foss-2021b
module load scikit-learn/1.0.1-foss-2021b
source /rds/projects/s/smithgp-lensed-transients/andres/virtual-environments/cmsne-icelake/bin/activate

ROOT=/rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
cd "$ROOT"
export SNCOSMO_DATA_DIR="$ROOT/sncosmo_data"
export CMSNE_OPSIM_DB="${CMSNE_OPSIM_DB:-/rds/projects/s/smithgp-lensed-transients/andres/opsim_data/baseline_v5.3.5_10yrs.db}"

SENS_DIR="${CMSNE_SENS_DIR:?set CMSNE_SENS_DIR, e.g. sens_64909327}"
BRUTE15="${CMSNE_BRUTE15_DIR:-/rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude/results/brute15_62368493}"
OUT_DIR="docs/figures/population_model/sensitivity"
mkdir -p "$OUT_DIR" slurm_logs

echo "host=$(hostname) run=results/$SENS_DIR out=$OUT_DIR brute15=$BRUTE15"
exec python -u scripts/compare_presets.py \
    --run-dir "results/$SENS_DIR" \
    --out-dir "$OUT_DIR" \
    --brute15-dir "$BRUTE15"
