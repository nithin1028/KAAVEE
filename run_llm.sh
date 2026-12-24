set -euo pipefail
cd "$(dirname "$0")"
python -m LLM.Train_model "$@"
