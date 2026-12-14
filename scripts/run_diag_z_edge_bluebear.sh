#!/bin/bash
#SBATCH --job-name=cmsne-zedge
#SBATCH --output=slurm_logs/zedge-%j.out
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --constraint=icelake
#SBATCH --mail-type=END,FAIL

# z-edge pile-up diagnostic (scripts/diag_z_edge_share.py). Loads one class
# pickle at a time; peak RAM is set by the largest (lensed_sn2n, 9 GB pickle,
# ~6.5x -> ~60 GB), so 120G has headroom. No generation: CMSNE_OPSIM_DB unused.
#   sbatch scripts/run_diag_z_edge_bluebear.sh DATA_DIR OUT_DIR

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

DATA_DIR="${1:?usage: run_diag_z_edge_bluebear.sh DATA_DIR OUT_DIR}"
OUT_DIR="${2:?OUT_DIR required}"
mkdir -p "$OUT_DIR" slurm_logs
echo "host=$(hostname)  commit=$(git rev-parse --short HEAD 2>/dev/null || echo ?)"
echo "data=$DATA_DIR  out=$OUT_DIR  mem=${SLURM_MEM_PER_NODE:-?}M"
exec python -u scripts/diag_z_edge_share.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR"
