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

# 1. Run official IBM AIU Device Discovery & Environment Setup inside vllm-spyre container
#    (without launching vllm api_server.py) so /tmp/etc/ibm/spyre/topo.json and senlib.json are properly generated.
python3 - "${SPYRE_CARD_BDF}" <<'PYEOF' > /tmp/aiu_bootstrap_run.sh
import os, pathlib, re

search_roots = [pathlib.Path(p) for p in ("/usr/local/bin", "/usr/bin", "/opt", "/etc/ibm", "/etc/profile.d", "/")]
ep_file = None
for root in search_roots:
    if not root.exists():
        continue
    candidates = [p for p in (root.iterdir() if root == pathlib.Path("/") else root.rglob("*")) if p.is_file()]
    for p in candidates:
        try:
            if p.stat().st_size > 256 * 1024:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "IBM AIU Device Discovery" in txt or "AIU Environment Setup" in txt or "senlib" in txt.lower():
                if txt.startswith("#!") and ("sh" in txt.splitlines()[0]):
                    ep_file = p
                    if "IBM AIU Device Discovery" in txt:
                        break
        except Exception:
            continue
    if ep_file and "IBM AIU Device Discovery" in ep_file.read_text(encoding="utf-8", errors="ignore"):
        break

if ep_file:
    lines = []
    for line in ep_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if any(tok in stripped for tok in ("api_server", "vllm.entrypoints", 'exec "$@"', "exec python", "python3 -m vllm", "python -m vllm")):
            break
        lines.append(line)
    pathlib.Path("/tmp/aiu_entrypoint_init.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f'echo "[spyre_env] Sourcing container AIU init from {ep_file}"')
    print("source /tmp/aiu_entrypoint_init.sh || true")
PYEOF

if [[ -f /tmp/aiu_bootstrap_run.sh ]]; then
  # shellcheck disable=SC1091
  source /tmp/aiu_bootstrap_run.sh
fi

# 2. Enforce offline static graph compilation & single-card rank 0 variables
export AIU_WORLD_SIZE=1
export AIU_WORLD_RANK_0="${SPYRE_CARD_BDF}"
export AIU_PCIE_IDS="${SPYRE_CARD_BDF}"
export COMPILATION_MODE=offline
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# 3. Validate & patch SENLIB_CONFIG_FILE JSON so every PCIe address field has legal BDF format (e.g. 0484:80:00.0)
python3 - "${SPYRE_CARD_BDF}" <<'PYEOF' > /tmp/senlib_export.sh
import glob, json, os, pathlib, re, sys

bdf = sys.argv[1]
bdf_re = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]$")

candidates = []
if os.environ.get("SENLIB_CONFIG_FILE") and os.path.isfile(os.environ["SENLIB_CONFIG_FILE"]):
    candidates.append(os.environ["SENLIB_CONFIG_FILE"])
for root in ("/tmp", "/etc", "/opt", "/usr"):
    for p in glob.glob(f"{root}/**/*senlib*.json", recursive=True):
        if os.path.isfile(p) and p not in candidates and not p.startswith("/tmp/senlib_patched"):
            candidates.append(p)

def patch_obj(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kl = k.lower()
            if isinstance(v, str) and (
                bdf_re.match(v.strip())
                or any(tag in kl for tag in ("pci", "bdf", "bus_id", "device_id", "addr"))
                and ("_" not in v or "PCI" in v.upper() or v.strip() == "" or ":" in v or "UNDEFINED" in v.upper())
            ):
                # Only replace if it looks like a PCIe address slot (empty, placeholder, or BDF)
                if bdf_re.match(v.strip()) or v.strip() == "" or "PCI" in v.upper() or "ADDR" in v.upper() or "0000:" in v:
                    out[k] = bdf
                else:
                    out[k] = v
            elif isinstance(v, list) and any(tag in kl for tag in ("pci", "bdf", "devices", "addrs")):
                if all(isinstance(x, str) for x in v):
                    out[k] = [bdf]
                else:
                    out[k] = [patch_obj(x) for x in v]
            else:
                out[k] = patch_obj(v)
        return out
    if isinstance(obj, list):
        return [patch_obj(x) for x in obj]
    return obj

chosen = None
for c in candidates:
    try:
        data = json.loads(pathlib.Path(c).read_text(encoding="utf-8"))
        patched = patch_obj(data)
        txt = json.dumps(patched, indent=2)
        if bdf in txt:
            out_p = "/tmp/senlib_patched.json"
            pathlib.Path(out_p).write_text(txt + "\n", encoding="utf-8")
            chosen = (c, out_p)
            break
    except Exception:
        continue

if chosen:
    src, dst = chosen
    print(f'export SENLIB_CONFIG_FILE="{dst}"')
    print(f'echo "[spyre_env] Patched SENLIB_CONFIG_FILE from {src} -> {dst}"')
else:
    # Do NOT export a broken template if no valid senlib JSON with PCIe field was found
    if os.environ.get("SENLIB_CONFIG_FILE", "").startswith("/tmp/senlib_0484"):
        print("unset SENLIB_CONFIG_FILE")
    print(f'echo "[spyre_env] Candidate senlib files seen: {candidates}"')
PYEOF

if [[ -f /tmp/senlib_export.sh ]]; then
  # shellcheck disable=SC1091
  source /tmp/senlib_export.sh
fi

echo "[spyre_env] Final active Spyre configuration:"
echo "  AIU_WORLD_RANK_0               = ${AIU_WORLD_RANK_0}"
echo "  AIU_PCIE_IDS                   = ${AIU_PCIE_IDS}"
echo "  SENLIB_CONFIG_FILE             = ${SENLIB_CONFIG_FILE:-<unset>}"
echo "  COMPILATION_MODE               = ${COMPILATION_MODE}"
echo "  TORCH_DEVICE_BACKEND_AUTOLOAD  = ${TORCH_DEVICE_BACKEND_AUTOLOAD}"
if [[ -n "${SENLIB_CONFIG_FILE:-}" && -f "${SENLIB_CONFIG_FILE}" ]]; then
  echo "  --- SENLIB_CONFIG_FILE preview ---"
  head -n 30 "${SENLIB_CONFIG_FILE}"
fi
