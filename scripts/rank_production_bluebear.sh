#!/bin/bash
# Task 11 phase B: rank_candidates.py over the production run, ONE array task per target.
#
#   cd /rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
#   CMSNE_PROD_OUT=prod_v19bs sbatch scripts/rank_production_bluebear.sh
#
# Walltime: the sensitivity grid (1.5e6 attempts/class, 12-19G of pickles) ranked in 0:30-8:27
# per (preset, target) on job 65809951. This run is 40.2e6 attempts over ten classes and 27G of
# pickles, so scale up and keep the 72 h that covered the worst historical case (all_lensed on
# brute15, 2-14:38 on job 62886633, before 6fca21f's KDE-cache fix). `scontrol update TimeLimit=`
# is admin-only here, so the walltime has to be right at submission.
#
# Memory: rank_candidates.py loads ALL ten class pickles for every target, so the peak is set by
# the dataset total, not the target -- ~6.5 GB RAM per GB of pickle. This set is 27G on disk,
# the same size as esstarget_62886623, which peaked at 177 GB on all_lensed (job 63814174) and
# was OOM-killed at 96G and 128G. 240G is the project default (c999647) and the proven figure
# at exactly this scale. Do NOT lower it.
#SBATCH --job-name=cmsne-rank-prod
#SBATCH --output=slurm_logs/rankprod-%A_%a.out
#SBATCH --array=0-5
#SBATCH --time=72:00:00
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

TARGETS=(lensed_ia all_lensed lensed_sn1bc lensed_sn2l lensed_sn2n lensed_sn2p)
PROD_DIR="${CMSNE_PROD_OUT:?set CMSNE_PROD_OUT, e.g. prod_v19bs}"

T="${SLURM_ARRAY_TASK_ID:?run as an array job}"
TARGET="${TARGETS[$T]}"
DATA_DIR="results/${PROD_DIR}"
OUT_DIR="${DATA_DIR}/rank"
mkdir -p "$OUT_DIR" slurm_logs

echo "host=$(hostname) task=$T target=$TARGET data=$DATA_DIR"
exec python -u scripts/rank_candidates.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --target "$TARGET"
