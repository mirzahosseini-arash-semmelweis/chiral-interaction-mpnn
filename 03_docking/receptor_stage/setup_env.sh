#!/usr/bin/env bash
# setup_env.sh — create the 'cspdock' environment in WSL and verify it, including the OpenMM CUDA platform.
#
#   bash setup_env.sh                 # installs micromamba into ~/.local/bin if it is not already present
#   MAMBA=conda bash setup_env.sh     # use an existing conda/mamba instead
#
# Safe to re-run: an existing environment is reused unless you pass --recreate.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENV_NAME="${ENV_NAME:-cspdock}"
RECREATE=""
[[ "${1:-}" == "--recreate" ]] && RECREATE="--yes"

# ---------------------------------------------------------------- 1. package manager
MAMBA="${MAMBA:-}"
if [[ -z "$MAMBA" ]]; then
  if command -v micromamba >/dev/null 2>&1; then MAMBA=micromamba
  elif command -v mamba      >/dev/null 2>&1; then MAMBA=mamba
  elif command -v conda      >/dev/null 2>&1; then MAMBA=conda
  else
    echo "== installing micromamba into ~/.local/bin"
    mkdir -p "$HOME/.local/bin"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$HOME/.local" bin/micromamba
    export PATH="$HOME/.local/bin:$PATH"
    MAMBA=micromamba
    echo "   add this to ~/.bashrc:  export PATH=\"\$HOME/.local/bin:\$PATH\""
  fi
fi
echo "== package manager: $MAMBA ($($MAMBA --version 2>&1 | head -1))"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"

# ---------------------------------------------------------------- 2. GPU visibility (informational)
echo "== GPU check"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
  echo "   driver CUDA version: $(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)"
else
  echo "   nvidia-smi not found inside WSL. The MD will fall back to CPU."
  echo "   Fix on Windows: install a current NVIDIA driver with WSL support, then reopen WSL."
fi

# ---------------------------------------------------------------- 3. environment
if [[ -n "$RECREATE" ]]; then
  echo "== removing any existing '$ENV_NAME'"
  $MAMBA env remove -n "$ENV_NAME" -y >/dev/null 2>&1 || true
fi
if $MAMBA env list 2>/dev/null | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "== environment '$ENV_NAME' exists; reusing it (pass --recreate to rebuild)"
else
  echo "== creating '$ENV_NAME' from environment.yml (several minutes)"
  if [[ "$MAMBA" == "conda" ]]; then
    conda env create -f "$HERE/environment.yml" -n "$ENV_NAME"
  else
    $MAMBA create -y -n "$ENV_NAME" -f "$HERE/environment.yml"
  fi
fi

PY="$($MAMBA run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)' 2>/dev/null | tail -1)"
[[ -x "$PY" ]] || { echo "could not locate the environment's python"; exit 1; }
echo "== python: $PY"
echo "$PY" > "$HERE/.python_path"

# ---------------------------------------------------------------- 4. verify
echo "== versions"
"$PY" - <<'EOF'
import importlib, sys
for m in ["rdkit", "openmm", "openff.toolkit", "openff.interchange", "openff.nagl", "mdtraj", "meeko", "vina", "numpy", "scipy", "pandas"]:
    try:
        print(f"   {m:22s} {getattr(importlib.import_module(m), '__version__', '?')}")
    except Exception as e:
        print(f"   {m:22s} MISSING ({type(e).__name__})")
        sys.exit(1)
EOF
echo "== packmol: $(dirname "$PY")/packmol"
[[ -x "$(dirname "$PY")/packmol" ]] || { echo "   packmol missing from the environment"; exit 1; }

echo "== OpenMM platforms"
"$PY" -c "
import openmm
names = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
print('   available:', names)
print('   CUDA present:', 'CUDA' in names)
"
echo "== OpenMM self-test (forces must agree across platforms)"
"$PY" -m openmm.testInstallation || echo "   testInstallation reported problems; see README.md"

echo
echo "Done. Next:  bash run_receptor.sh --prod-ns 100"
