#!/usr/bin/env bash
# Push offline Spyre Compile Kit to IBM Power11 Server (no internet / no PyPI needed on server)
# Usage:
#   bash scripts/push_spyre_kit.sh <user@power11-host> [remote_dir]
# Example:
#   bash scripts/push_spyre_kit.sh root@10.x.x.x /home/models/spyre_compile_kit

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT_DIR="${REPO_ROOT}/dist/spyre_compile_kit"

cp -f "${REPO_ROOT}/scripts/spyre_env.sh" "${KIT_DIR}/spyre_env.sh"
cp -f "${REPO_ROOT}/scripts/spyre_compile_probe.py" "${KIT_DIR}/spyre_compile_probe.py"
chmod +x "${KIT_DIR}/spyre_env.sh" "${KIT_DIR}/spyre_compile_probe.py"

if [[ $# -lt 1 ]]; then
  echo "Offline Spyre Compile Kit is staged and ready at:"
  echo "  ${KIT_DIR}"
  echo ""
  echo "To push to IBM Power11 server, run:"
  echo "  bash scripts/push_spyre_kit.sh <user@power11-ip> [/home/models/spyre_compile_kit]"
  echo ""
  echo "Then on the Power11 server (inside container registry.redhat.io/rhaiis/vllm-spyre-rhel9:3.3):"
  echo "  podman run --rm -it --user 0 --privileged -v /dev/vfio:/dev/vfio \\"
  echo "    -v /home/models/spyre_compile_kit:/workspace/spyre_compile_kit \\"
  echo "    registry.redhat.io/rhaiis/vllm-spyre-rhel9:3.3 bash -lc '\\"
  echo "      cd /workspace/spyre_compile_kit && \\"
  echo "      source spyre_env.sh 0484:70:00.0 && \\"
  echo "      python3 spyre_compile_probe.py --mode sendnn-compile --probe-ops --batch-sizes 1 4 8'"
  exit 0
fi

REMOTE_HOST="$1"
REMOTE_DIR="${2:-/home/models/spyre_compile_kit}"

echo "[push_spyre_kit] Syncing ${KIT_DIR} -> ${REMOTE_HOST}:${REMOTE_DIR} ..."
rsync -avh --progress "${KIT_DIR}/" "${REMOTE_HOST}:${REMOTE_DIR}/"
echo "[push_spyre_kit] Transfer complete."
