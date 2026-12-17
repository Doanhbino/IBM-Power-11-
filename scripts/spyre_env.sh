#!/usr/bin/env bash
# Setup environment variables for IBM Spyre (VFIO + torch_sendnn offline compilation)
# Usage: source spyre_env.sh [PCIE_BDF]
# Real PCIe BDFs on rhel-ai:
#   0181:50:00.0, 0182:60:00.0, 0481:50:00.0, 0482:60:00.0,
#   0483:70:00.0, 0484:80:00.0, 0485:90:00.0, 0486:a0:00.0

SPYRE_CARD_BDF="${1:-0484:80:00.0}"

export AIU_WORLD_SIZE=1
export AIU_WORLD_RANK_0="${SPYRE_CARD_BDF}"
export AIU_PCIE_IDS="${SPYRE_CARD_BDF}"

# Required for Vision / non-LLM static graph compilation in vllm-spyre container:
# Prevents "DtException: Insufficient sengraphs ... decoder"
export COMPILATION_MODE=offline

# Prevents "No module named 'torch.accelerator.memory'" autoload conflict
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

# Prevents PyTorch >= 2.6 weights_only load error on legacy checkpoints
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Locate or synchronize senlib.json with AIU_WORLD_RANK_0 to prevent RAS::PCI::CardRequestFailed (0x3cf3)
BDF_SAFE="${SPYRE_CARD_BDF//[:.]/_}"
SENLIB_TMP="/tmp/senlib_${BDF_SAFE}.json"
CANDIDATE_SENLIB="${SENLIB_CONFIG_FILE:-}"
if [[ -z "${CANDIDATE_SENLIB}" || ! -f "${CANDIDATE_SENLIB}" ]]; then
  CANDIDATE_SENLIB="$(find /tmp /etc /opt /usr -maxdepth 5 -name '*senlib*.json' 2>/dev/null | head -n 1 || true)"
fi
if [[ -n "${CANDIDATE_SENLIB}" && -f "${CANDIDATE_SENLIB}" ]]; then
  sed "s/[0-9a-fA-F]\{4\}:[0-9a-fA-F]\{2\}:[0-9a-fA-F]\{2\}\.[0-9]/${SPYRE_CARD_BDF}/g" \
    "${CANDIDATE_SENLIB}" > "${SENLIB_TMP}" 2>/dev/null && export SENLIB_CONFIG_FILE="${SENLIB_TMP}"
fi

echo "[spyre_env] Configured IBM Spyre compile environment:"
echo "  AIU_WORLD_RANK_0               = ${AIU_WORLD_RANK_0}"
echo "  SENLIB_CONFIG_FILE             = ${SENLIB_CONFIG_FILE:-<auto/default>}"
echo "  COMPILATION_MODE               = ${COMPILATION_MODE}"
echo "  TORCH_DEVICE_BACKEND_AUTOLOAD  = ${TORCH_DEVICE_BACKEND_AUTOLOAD}"
