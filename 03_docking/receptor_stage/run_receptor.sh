#!/usr/bin/env bash
# run_receptor.sh — build both CSP helices and relax them in explicit hexane/IPA.
#
#   bash run_receptor.sh                          # 100 ns each, both polymers
#   bash run_receptor.sh --prod-ns 20             # shorter, to check throughput first
#   bash run_receptor.sh --only ADMPC             # one polymer
#   bash run_receptor.sh --prod-restraint 0.1     # weak backbone restraint (only if a helix unwinds)
#
# Everything is resumable: re-running continues an interrupted production run and skips finished stages.
# Extra flags are passed through to md_receptor.py (see: python md_receptor.py --help).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

ONLY=""
PASS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only) ONLY="$2"; shift 2 ;;
    *) PASS+=("$1"); shift ;;
  esac
done

# ---------------------------------------------------------------- python
PY="${PY:-}"
if [[ -z "$PY" && -f "$HERE/.python_path" ]]; then PY="$(cat "$HERE/.python_path")"; fi
if [[ -z "$PY" ]]; then
  for M in micromamba mamba conda; do
    command -v $M >/dev/null 2>&1 && PY="$($M run -n "${ENV_NAME:-cspdock}" python -c 'import sys; print(sys.executable)' 2>/dev/null | tail -1)" && break
  done
fi
[[ -x "${PY:-}" ]] || { echo "No python found. Run: bash setup_env.sh"; exit 1; }
echo "python: $PY"

mkdir -p receptors md logs
run() { echo; echo "################ $*"; "$@"; }

for SPEC in "ADMPC:12" "CDMPC:9"; do
  NAME="${SPEC%%:*}"; N="${SPEC##*:}"
  [[ -n "$ONLY" && "$ONLY" != "$NAME" ]] && continue
  PREFIX="receptors/${NAME}_${N}mer"

  if [[ -f "$PREFIX.sdf" && -f "$PREFIX""_atoms.json" ]]; then
    echo "== $NAME: build present, skipping build_helix"
  else
    run "$PY" build_helix.py --polymer "$NAME" --out receptors 2>&1 | tee "logs/build_$NAME.log"
  fi

  run "$PY" md_receptor.py --receptor "$PREFIX" --out "md/$NAME" --stage all "${PASS[@]+"${PASS[@]}"}"
done

# ---------------------------------------------------------------- summary
echo
echo "################ summary"
"$PY" - <<'EOF'
import json, os, glob
for p in sorted(glob.glob("md/*/qc.json")):
    name = p.split(os.sep)[1]
    q = json.load(open(p))
    b = q.get("build", {})
    print(f"\n{name}")
    for k, label in [("res_per_turn", "residues/turn"), ("rise_A", "rise (A)"),
                     ("backbone_rmsd_A", "central backbone RMSD (A)"),
                     ("interresidue_NH_O_bonds", "inter-residue N-H...O=C"),
                     ("phi_H", "phi_H (deg)"), ("psi_H", "psi_H (deg)")]:
        if k in q:
            ref = b.get(k.replace("res_per_turn", "residues_per_turn"))
            tail = f"   (build: {ref})" if ref is not None else ""
            print(f"  {label:28s} {q[k]['mean']:8.2f} +- {q[k]['sd']:.2f}{tail}")
    print(f"  snapshots: {[s['name'] for s in q.get('snapshots', [])]}")
    print(f"  populations: {[s['population'] for s in q.get('snapshots', [])]}")
    for w in q.get("warnings", []):
        print(f"  WARNING: {w}")
if not glob.glob("md/*/qc.json"):
    print("no qc.json yet")
EOF
