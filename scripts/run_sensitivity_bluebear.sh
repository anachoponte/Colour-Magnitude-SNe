#!/bin/bash
# Task 10: template-sensitivity run. One array task per (preset, class): 6 presets x 10 classes.
#
#   cd /rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
#   CMSNE_GIT_COMMIT=<local sha> sbatch scripts/run_sensitivity_bluebear.sh      # --array=0-59
#
# Task id t -> preset = PRESETS[t / 10], class index = t % 10 (CLASSES order of run_dual_schema.py):
#   0 lensed_Ia   1 unlensed_Ia   2 unlensed_sn1bc  3 lensed_sn1bc  4 unlensed_sn2l
#   5 lensed_sn2l 6 unlensed_sn2n 7 lensed_sn2n      8 unlensed_sn2p 9 lensed_sn2p
# Presets: 0 legacy, 1 nugent_ext, 2 v19_base, 3 v19_base_supp, 4 v19_iin, 5 v19_raw.
#
# N = 1.5e6 attempts per class = brute15 (results/brute15_62368493, n_attempted 1500000 in every
# summary.json), so legacy is directly comparable to brute15. mu_tilt 0, no z_cap (presets).
# Walltime: brute15 took 3.5-7.75 h/class at 1.5e6; x1.5 = 11.6 h; V19 adds a per-event
# template draw + host dust + IGM, so 24 h. Memory 120 G as brute15.
# Boosting stays ON (default), seed 1 for every task (the preset is the only thing that varies).
#
# sncosmo data comes from the rsynced cache; tasks must never download (non-atomic writes).
#SBATCH --job-name=cmsne-sens
#SBATCH --output=slurm_logs/sens-%A_%a.out
#SBATCH --array=0-59
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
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
export CMSNE_OPSIM_DB=/rds/projects/s/smithgp-lensed-transients/andres/opsim_data/baseline_v5.3.5_10yrs.db
export CMSNE_GIT_COMMIT="${CMSNE_GIT_COMMIT:-unknown}"

PRESETS=(legacy nugent_ext v19_base v19_base_supp v19_iin v19_raw)
T="${SLURM_ARRAY_TASK_ID:?run as an array job}"
PRESET="${PRESETS[$((T / 10))]}"
CLS=$((T % 10))
N="${CMSNE_N:-1500000}"
# CMSNE_SENS_DIR lets a resubmit write into an earlier run's directory, so a partial array
# finished later still lands in one place. Only do that when the tree is byte-identical to the
# one the first attempt ran from -- otherwise the directory mixes code versions.
OUT="results/${CMSNE_SENS_DIR:-sens_${SLURM_ARRAY_JOB_ID}}/${PRESET}"
mkdir -p "$OUT" slurm_logs

echo "host=$(hostname) task=$T preset=$PRESET class=$CLS n=$N out=$OUT"
echo "commit=$CMSNE_GIT_COMMIT db=$CMSNE_OPSIM_DB sncosmo=$SNCOSMO_DATA_DIR"
exec python -u scripts/run_dual_schema.py --preset "$PRESET" --class-index "$CLS" --n "$N" --out "$OUT"
