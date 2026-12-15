#!/bin/bash
# Task 10 phase B: rank_candidates.py on ONE preset's sensitivity results, all 6 targets.
#
#   cd /rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
#   sbatch scripts/rank_sensitivity_bluebear.sh results/sens_64909327/v19_base
#   (one job per preset; optional 2nd arg = output dir, default <preset dir>/rank)
#
# rank_candidates.py loads all 10 class pickles at 1.5e6 attempts and fits a classifier per target,
# so memory is the binding constraint: 240G (brief).
#SBATCH --job-name=cmsne-rank-sens
#SBATCH --output=slurm_logs/ranksens-%j.out
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=240G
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

DATA_DIR="${1:?usage: sbatch rank_sensitivity_bluebear.sh <preset results dir> [out dir]}"
OUT_DIR="${2:-$DATA_DIR/rank}"
mkdir -p "$OUT_DIR" slurm_logs
echo "host=$(hostname) data=$DATA_DIR out=$OUT_DIR"

for TARGET in lensed_ia all_lensed lensed_sn1bc lensed_sn2l lensed_sn2n lensed_sn2p; do
    echo "=== target=$TARGET ==="
    python -u scripts/rank_candidates.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --target "$TARGET"
done
echo "Done!"
