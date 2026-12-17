#!/usr/bin/env bash
# Official IBM Spyre single-card environment setup for vllm-spyre-rhel9:3.3
# Synchronizes SENLIB_DEVEL_CONFIG_FILE (sen_bus_id) and AIU_WORLD_RANK_0 for torch_sendnn offline compilation.
# Usage: source spyre_env.sh [PCIE_BDF]
# Available cards on rhel-ai:
#   0181:50:00.0, 0182:60:00.0, 0481:50:00.0, 0482:60:00.0,
#   0483:70:00.0, 0484:80:00.0, 0485:90:00.0, 0486:a0:00.0

SPYRE_CARD_BDF="${1:-0484:80:00.0}"

# Clean multi-card ranks populated by /etc/profile.d/ibm-aiu-setup.sh
unset AIU_WORLD_RANK_1 AIU_WORLD_RANK_2 AIU_WORLD_RANK_3 AIU_WORLD_RANK_4 \
      AIU_WORLD_RANK_5 AIU_WORLD_RANK_6 AIU_WORLD_RANK_7

export AIU_WORLD_SIZE=1
export AIU_WORLD_RANK_0="${SPYRE_CARD_BDF}"
export AIU_PCIE_IDS="${SPYRE_CARD_BDF}"
export COMPILATION_MODE=offline
export VLLM_SPYRE_REQUIRE_PRECOMPILED_DECODERS=0
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TORCH_SENDNN_CACHE_DIR="/tmp/sendnn_cache_${SPYRE_CARD_BDF//[:.]/_}"
mkdir -p "${TORCH_SENDNN_CACHE_DIR}"

SENLIB_SINGLE="/tmp/senlib_${SPYRE_CARD_BDF//[:.]/_}.json"
cat > "${SENLIB_SINGLE}" <<JSONEOF
{
  "GENERAL": {
    "target": "SOC",
    "doom": false,
    "sen_bus_id": [
      "${SPYRE_CARD_BDF}"
    ]
  },
  "METRICS": {
    "general": {
      "enable": false
    }
  },
  "SNT_MCI": {
    "init": true,
    "DCR": {
      "MCI_CTRL": {
        "ENABLE_RISCV": "0x0"
      }
    }
  },
  "RISCV": {
    "DOOM": {
      "enable": false
    }
  }
}
JSONEOF

export SENLIB_DEVEL_CONFIG_FILE="${SENLIB_SINGLE}"
export AIU_AUTOGEN_SENLIB_CONFIG_FILE="${SENLIB_SINGLE}"
mkdir -p /opt/app-root/src 2>/dev/null || true
cp -f "${SENLIB_SINGLE}" /opt/app-root/src/senlib.json 2>/dev/null || true

echo "[spyre_env] Active IBM Spyre card configuration:"
echo "  SENARCH                   = ${SENARCH:-rcudd1a}"
echo "  AIU_WORLD_SIZE            = ${AIU_WORLD_SIZE}"
echo "  AIU_WORLD_RANK_0          = ${AIU_WORLD_RANK_0}"
echo "  SENLIB_DEVEL_CONFIG_FILE  = ${SENLIB_DEVEL_CONFIG_FILE}"
echo "  COMPILATION_MODE          = ${COMPILATION_MODE}"
