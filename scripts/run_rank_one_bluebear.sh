#!/bin/bash
#SBATCH --job-name=cmsne-rank1
#SBATCH --output=slurm_logs/rank1-%j.out
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=240G
#SBATCH --constraint=icelake
#SBATCH --mail-type=END,FAIL

# One ranked-candidate target per job, so each gets its own memory allocation.
#
# WHY THIS EXISTS: run_rank_candidates_bluebear.sh loops all six targets in a
# single job, which was fine on the 100k-per-class baseline but not on the 15x
# brute-force data. Splitting also lets the six targets run concurrently.
#
# MEMORY: every target loads all ten class pickles, so the peak is set at load
# time by the dataset's TOTAL pickle size, not by which target is ranked.
# Measured peaks:
#   results/brute15_62368493   (9.5 GB of pickles):  61 GB  (job 62740406)
#   results/esstarget_62886623 (27 GB of pickles):  177 GB  (job 63814174)
# i.e. ~6.5 GB RAM per GB of pickle. On esstarget, 96G and 128G requests were
# OOM-killed while loading for every single-class target. The 240G default
# fits both datasets; for a new dataset check `du -ch <DATA>/*.pkl` first and
# override --mem on the sbatch line if it is larger:
#   sbatch --mem=<N>G scripts/run_rank_one_bluebear.sh <TARGET> <DATA> <OUT>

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

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

TARGET="${1:?usage: run_rank_one_bluebear.sh TARGET [DATA_DIR] [OUT_DIR]}"
DATA_DIR="${2:-results/brute15_62368493}"
OUT_DIR="${3:-docs/figures/purity_investigation/brute15}"
mkdir -p "$OUT_DIR"

echo "host=$(hostname)  commit=$(git rev-parse --short HEAD 2>/dev/null || echo ?)"
echo "target=$TARGET  data=$DATA_DIR  out=$OUT_DIR  mem=${SLURM_MEM_PER_NODE:-?}M"
exec python -u scripts/rank_candidates.py \
    --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --target "$TARGET"
