#!/bin/bash
#SBATCH --job-name=cmsne-lowmu
#SBATCH --output=slurm_logs/lowmu-%j.out
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=240G
#SBATCH --constraint=icelake
#SBATCH --mail-type=END,FAIL

# Low-mu proposal spike (scripts/spike_lowmu_proposal.py), throwaway.
# Same data loading as rank_candidates.py, so the same memory rule applies:
# ~6.5 GB RAM per GB of pickle (61 GB on brute15, 177 GB on esstarget).
#   sbatch scripts/run_spike_lowmu_bluebear.sh TARGET DATA_DIR OUT_DIR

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

TARGET="${1:?usage: run_spike_lowmu_bluebear.sh TARGET DATA_DIR OUT_DIR}"
DATA_DIR="${2:?DATA_DIR required}"
OUT_DIR="${3:?OUT_DIR required}"
mkdir -p "$OUT_DIR"
echo "host=$(hostname)  commit=$(git rev-parse --short HEAD 2>/dev/null || echo ?)"
echo "target=$TARGET  data=$DATA_DIR  out=$OUT_DIR  mem=${SLURM_MEM_PER_NODE:-?}M"
exec python -u scripts/spike_lowmu_proposal.py \
    --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --target "$TARGET"
