#!/bin/bash
# Task 10 probe: with SNCOSMO_DATA_DIR pointing at the rsynced cache and downloads impossible to
# need, load every source of every preset + the six LSST bands (scripts/smoke_presets.py
# prefetch_templates), then time two small real runs to size the array walltime.
#
#   cd .../Colour_Magnitude_popmodel && sbatch scripts/probe_sncosmo_bluebear.sh
#SBATCH --job-name=cmsne-probe
#SBATCH --output=slurm_logs/probe-%j.out
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --constraint=icelake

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
echo "host=$(hostname) data=$SNCOSMO_DATA_DIR db=$CMSNE_OPSIM_DB"

# Any download attempt must fail the probe loudly: block network access via a bogus proxy.
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9

python -u - <<'PY'
import sys, time
sys.path.insert(0, 'scripts')
import sncosmo
print('sncosmo', sncosmo.__version__, 'data_dir', sncosmo.conf.data_dir)
import smoke_presets
t = time.time(); smoke_presets.prefetch_templates(); print('prefetch ok %.1fs' % (time.time() - t), flush=True)
PY

# Timing: 20000 attempts of a legacy and a V19 lensed class.
for spec in "legacy 7" "v19_base 7" "v19_base_supp 7" "v19_base 1"; do
    set -- $spec
    s=$(date +%s)
    python -u scripts/run_dual_schema.py --preset "$1" --class-index "$2" --n 20000 --out "results/probe_${SLURM_JOB_ID}_$1" | tail -3
    echo "TIMING preset=$1 class=$2 n=20000 wall=$(( $(date +%s) - s ))s"
done
