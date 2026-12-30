#!/bin/bash
# Task 10 phase C2: per-epoch TPR/purity table across presets.
#
#   cd /rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
#   CMSNE_SENS_DIR=sens_64909327 sbatch scripts/run_preset_epoch_table_bluebear.sh
#
# Reads only the rank_candidates*.json files (no pickles), so this is small and quick -- but it
# is still analysis, so it goes through the scheduler rather than running on the login node.
#SBATCH --job-name=cmsne-epoch-table
#SBATCH --output=slurm_logs/epochtable-%j.out
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --constraint=icelake

set -euo pipefail
module purge
module load bluebear
module load bear-apps/2021b
module load Python/3.9.6-GCCcore-11.2.0
module load SciPy-bundle/2021.10-foss-2021b
source /rds/projects/s/smithgp-lensed-transients/andres/virtual-environments/cmsne-icelake/bin/activate

ROOT=/rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
cd "$ROOT"
SENS_DIR="${CMSNE_SENS_DIR:?set CMSNE_SENS_DIR, e.g. sens_64909327}"
OUT_DIR="docs/figures/population_model/sensitivity"
mkdir -p "$OUT_DIR" slurm_logs
echo "host=$(hostname) run=results/$SENS_DIR out=$OUT_DIR"
exec python -u scripts/preset_epoch_table.py --run-dir "results/$SENS_DIR" --out-dir "$OUT_DIR"
