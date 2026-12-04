#!/usr/bin/env bash
# run_pilot.sh — the docking pilot, end to end. Each step is resumable; re-running skips finished work.
#
#   DATA=/path/to/export bash run_pilot.sh --probe        # 10 molecules, measure throughput, then stop
#   DATA=/path/to/export bash run_pilot.sh                # the full pilot
#   DATA=... RECEPTOR_STAGE=/path/to/receptor_stage bash run_pilot.sh
#
# Steps:  pilot_select -> prep_ligands -> prep_receptor -> dock -> analyze_docking -> gates
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
: "${DATA:?set DATA=/path/to/export (the folder containing ml_ready/)}"
RS="${RECEPTOR_STAGE:-../receptor_stage}"
RUNS="${RUNS:-../chiral_benchmarks1/runs_reg}"
TARGETS="${TARGETS:-../chiral_benchmarks1/targets/targets.parquet}"
RUN="${RUN:-L1_log_alpha}"
N_PER_CSP="${N_PER_CSP:-400}"
SNAPSHOTS="${SNAPSHOTS:-5}"
CONFORMERS="${CONFORMERS:-3}"
SEEDS="${SEEDS:-2}"
SEARCH_MODE="${SEARCH_MODE:-balance}"
PROBE=""
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --probe) PROBE="--limit-molecules ${2:-10}"; shift; [[ "${1:-}" =~ ^[0-9]+$ ]] && shift || true ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

PY="${PY:-}"
if [[ -z "$PY" ]]; then
  for M in micromamba mamba conda; do
    command -v $M >/dev/null 2>&1 && PY="$($M run -n "${ENV_NAME:-cspdock}" python -c 'import sys; print(sys.executable)' 2>/dev/null | tail -1)" && break
  done
fi
[[ -x "${PY:-}" ]] || { echo "No python found; activate the cspdock environment or set PY=..."; exit 1; }
export PATH="$(dirname "$PY"):$PATH"
echo "python: $PY"
step() { echo; echo "################ $*"; }

# ---- 1. pilot set from the locked holdout
if [[ ! -f pilot/pilot.csv ]]; then
  step "pilot_select"
  "$PY" pilot_select.py --data-dir "$DATA" --runs-dir "$RUNS" --run "$RUN" --targets "$TARGETS" \
      --out pilot --n-per-csp "$N_PER_CSP"
else
  echo "pilot/pilot.csv exists; skipping pilot_select"
fi

# ---- 2. ligands: matched enantiomer pairs with frozen axes
if [[ ! -f pilot/ligands.csv ]]; then
  step "prep_ligands"
  "$PY" prep_ligands.py --pilot pilot/pilot_molecules.csv --out pilot --n-confs "$CONFORMERS"
else
  echo "pilot/ligands.csv exists; skipping prep_ligands"
fi

# ---- 3. receptors: the ADMPC ensemble serves CSP core AD, CDMPC serves OD
for pair in "ADMPC:AD" "CDMPC:OD"; do
  POLY="${pair%%:*}"; CSP="${pair##*:}"
  if [[ -f "receptors_dock/$CSP/boxes.json" ]]; then
    echo "receptors_dock/$CSP exists; skipping"
  elif [[ -d "$RS/md/$POLY/snapshots" ]]; then
    step "prep_receptor $POLY -> $CSP"
    "$PY" prep_receptor.py --md "$RS/md/$POLY" --out receptors_dock --name "$CSP"
  else
    echo "WARNING: no snapshots at $RS/md/$POLY/snapshots; CSP $CSP will be skipped"
  fi
done

# ---- 4. dock
step "dock (plan)"
"$PY" dock.py --pilot pilot --receptors receptors_dock --out dock --snapshots "$SNAPSHOTS" \
    --conformers "$CONFORMERS" --seeds "$SEEDS" --search-mode "$SEARCH_MODE" --dry-run
step "dock (run)"
"$PY" dock.py --pilot pilot --receptors receptors_dock --out dock --snapshots "$SNAPSHOTS" \
    --conformers "$CONFORMERS" --seeds "$SEEDS" --search-mode "$SEARCH_MODE" $PROBE "${EXTRA[@]+"${EXTRA[@]}"}"

# ---- 5. analyse and gate
step "analyze_docking"
"$PY" analyze_docking.py --dock dock --pilot pilot --receptors receptors_dock
step "gates"
"$PY" gates.py --summary dock/molecule_summary.csv --poses dock/poses.parquet \
    --mirror dock/mirror_control.csv --out dock

echo
if [[ -n "$PROBE" ]]; then
  echo "This was a probe run ($PROBE). Check the dockings/h figure above, then re-run without --probe."
fi
exit 0
