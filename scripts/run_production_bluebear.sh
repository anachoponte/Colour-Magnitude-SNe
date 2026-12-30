#!/bin/bash
# Task 11: production run -- preset v19_base_supp + mu^-1 pilot tilt, ESS-targeted per-class
# budgets. One array task per class.
#
#   cd /rds/projects/s/smithgp-lensed-transients/andres/Colour_Magnitude_popmodel
#   CMSNE_PROD_OUT=prod_v19bs sbatch scripts/run_production_bluebear.sh     # --array=0-9
#
# CLASSES order is INTERLEAVED after the first two (run_dual_schema.py builds it by appending
# unlensed_<x> then lensed_<x>), and a budget table written against the wrong order silently
# funds the wrong classes -- that happened once already on array 62886623. Verified order:
#   0 lensed_Ia   1 unlensed_Ia   2 unlensed_sn1bc  3 lensed_sn1bc  4 unlensed_sn2l
#   5 lensed_sn2l 6 unlensed_sn2n 7 lensed_sn2n     8 unlensed_sn2p 9 lensed_sn2p
#
# Budgets: max(1, 13/worst_ESS) from the v19_base_supp ranking of sens_64909327, worst over all
# five decision epochs at the 0.1% FPR budget (signal classes use tp_ess, background classes the
# worst fp_ess across targets, 6.2). The mu^-1 tilt is credited a factor 2 -- the CONSERVATIVE
# end of the spike's measured 2-6x (00c4e42) -- on lensed_sn2l, lensed_sn2n and lensed_sn2p.
# Extending it to lensed_sn2p is a user ruling: the spike measured sn2n/sn2l, but under this
# preset sn2p is equally thin (worst ESS 1.4) and its rate tripled to 29.4/yr.
#
#   idx class            worstESS  scale  mu           N   est h
#   0   lensed_Ia            24.1   1.00   1     1500000     5.1
#   1   unlensed_Ia           6.2   2.10   1     3160000    11.0
#   2   unlensed_sn1bc        6.2   2.10   1     3160000    13.8
#   3   lensed_sn1bc         11.6   1.12   1     1680000     8.2
#   4   unlensed_sn2l         6.2   2.10   1     3160000    11.5
#   5   lensed_sn2l           1.1   6.02   2     9030000    32.6
#   6   unlensed_sn2n         6.2   2.10   1     3160000    12.9
#   7   lensed_sn2n           1.8   3.67   2     5510000    22.1
#   8   unlensed_sn2p         6.2   2.10   1     3160000    15.9
#   9   lensed_sn2p           1.4   4.48   2     6720000    30.8
#   total 40.2M attempts, ~164 h core time.
#
# Walltime: the two longest classes are 32.6 h and 30.8 h, just over the plan's 30 h chunking
# threshold. They run as SINGLE jobs at 72 h rather than being chunked: chunking would add a
# merge that divides each chunk's weights by k, an untested code path on the quantity the whole
# analysis rests on, to save 2.6 h. 72 h also beats two 16 h chunks for headroom, and
# `scontrol update TimeLimit=` is admin-only here so the limit must be right at submission.
#
# Memory 120G, as the sensitivity array, which peaked well inside it at the same per-class N.
# Boosting stays at the default pilot_frac=0.85: ESS scales linearly with N only at a FIXED
# proposal, so do not add --no-boost.
#SBATCH --job-name=cmsne-prod
#SBATCH --output=slurm_logs/prod-%A_%a.out
#SBATCH --array=0-9
#SBATCH --time=72:00:00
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
# Explicit: the script's old default was baseline_v5.3.2, which is GONE from disk. Absolute
# rates are only comparable to runs on this same cadence.
export CMSNE_OPSIM_DB=/rds/projects/s/smithgp-lensed-transients/andres/opsim_data/baseline_v5.3.5_10yrs.db
export CMSNE_GIT_COMMIT="${CMSNE_GIT_COMMIT:-unknown}"

N_MAP=(1500000 3160000 3160000 1680000 3160000 9030000 3160000 5510000 3160000 6720000)
CLS="${SLURM_ARRAY_TASK_ID:?run as an array job}"
N="${N_MAP[$CLS]}"
OUT="results/${CMSNE_PROD_OUT:-prod_${SLURM_ARRAY_JOB_ID}}"
mkdir -p "$OUT" slurm_logs

echo "host=$(hostname) class=$CLS n=$N out=$OUT commit=$CMSNE_GIT_COMMIT"
echo "preset=v19_base_supp mu_tilt=1 db=$CMSNE_OPSIM_DB"
exec python -u scripts/run_dual_schema.py \
    --preset v19_base_supp --mu-tilt 1 \
    --class-index "$CLS" --n "$N" --out "$OUT"
