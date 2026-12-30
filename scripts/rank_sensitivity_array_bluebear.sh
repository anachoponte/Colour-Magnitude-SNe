#!/bin/bash
# Task 10 phase B: rank_candidates.py over the sensitivity grid, ONE array task per
# (preset, target) -- 6 presets x 6 targets = 36 tasks.
#
#   cd /rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
#   CMSNE_SENS_DIR=sens_64909327 sbatch scripts/rank_sensitivity_array_bluebear.sh
#
# Why an array and not the per-preset loop in rank_sensitivity_bluebear.sh: ranking is slow and
# the walltime is per job, not per target. Measured single-target runs on brute15 (same 1.5e6
# attempts per class, 9.5G of pickles -- these presets are 12-19G, so no faster):
#   all_lensed      62886633  2-14:38  (62.6 h)
#   single-class    62886634-7, 62764080, 62758741-5   6:40 - 21:30
# Six of those in one 12 h job cannot finish; the job dies mid-grid and `scontrol update
# TimeLimit=` is admin-only here, so the walltime has to be right at submission. 72 h covers
# the worst case (all_lensed) with headroom.
#
# Memory: rank_candidates.py loads ALL ten class pickles for every target, so the peak is set by
# the dataset total, not the target -- ~6.5 GB RAM per GB of pickle. Largest preset is legacy at
# 19G -> ~124 GB. 240G matches the project default and leaves room.
#SBATCH --job-name=cmsne-rank-sens
#SBATCH --output=slurm_logs/ranksens-%A_%a.out
#SBATCH --array=0-35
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

PRESETS=(legacy nugent_ext v19_base v19_base_supp v19_iin v19_raw)
TARGETS=(lensed_ia all_lensed lensed_sn1bc lensed_sn2l lensed_sn2n lensed_sn2p)
SENS_DIR="${CMSNE_SENS_DIR:?set CMSNE_SENS_DIR, e.g. sens_64909327}"

T="${SLURM_ARRAY_TASK_ID:?run as an array job}"
PRESET="${PRESETS[$((T / 6))]}"
TARGET="${TARGETS[$((T % 6))]}"
DATA_DIR="results/${SENS_DIR}/${PRESET}"
OUT_DIR="${DATA_DIR}/rank"
mkdir -p "$OUT_DIR" slurm_logs

echo "host=$(hostname) task=$T preset=$PRESET target=$TARGET data=$DATA_DIR"
exec python -u scripts/rank_candidates.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --target "$TARGET"
