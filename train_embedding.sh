set -euo pipefail
cd "$(dirname "$0")"
python -m Embedding.Loss "$@"
