#!/usr/bin/env bash
# run_ladder.sh — featurise once, then run every rung for every head on the same locked holdout.
#
#   DATA=/path/to/export bash run_ladder.sh             # export root = folder that contains ml_ready/
#   TASKS="cls" MODEL=catboost DEVICE=gpu DATA=... bash run_ladder.sh
#
# Rem3Di (step 3) runs automatically if features/rem3di.parquet exists (make it with featurize_rem3di.py
# in its own environment first). Steps 4-6 (GSF-chi, ChIRo, SphereNet) are not included — see README.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${DATA:?set DATA=/path/to/export}"
FEAT="${FEAT:-features}"; OUT="${OUT:-runs}"; TASKS="${TASKS:-cls rt dt}"
MODEL="${MODEL:-lgbm}"; DEVICE="${DEVICE:-cpu}"; GROUP="${GROUP:-auto}"; JOBS="${JOBS:-$(($(nproc) - 1))}"
EXTRA="${EXTRA:-}"

if [[ ! -f "$FEAT/symchiral_ecfp.npz" || ! -f "$FEAT/stereo_env.parquet" ]]; then
  python "$HERE/featurize_mol.py" --data-dir "$DATA" --out-dir "$FEAT" --n-jobs "$JOBS"
fi

run() {  # name task blocks [extra args...]
  local name=$1 task=$2 blocks=$3; shift 3
  echo; echo "################ $name"
  python "$HERE/benchmark.py" --data-dir "$DATA" --feat-dir "$FEAT" --out-dir "$OUT" --run-name "$name" \
    --task "$task" --blocks "$blocks" --model "$MODEL" --device "$DEVICE" --group "$GROUP" --n-jobs "$JOBS" $EXTRA "$@"
}

M="csp,eluent"
for T in $TASKS; do
  run "L0method_$T"  "$T" "$M"                                                    # method only (ablation)
  run "L0mol_$T"     "$T" "ecfp,physchem"                                         # molecule only (ablation)
  run "L1_$T"        "$T" "ecfp,physchem,$M"                                      # (1) achiral ECFP
  run "L2_$T"        "$T" "chiral_ecfp,physchem,$M"                               # (2) as requested
  run "L2s_$T"       "$T" "symchiral_ecfp,physchem,$M"                            # (2s) mirror-symmetrised
  run "L2x_$T"       "$T" "symchiral_ecfp,physchem,$M,stereo_flags,stereo_env"    # (2x) + axial/planar block
  if [[ -f "$FEAT/rem3di.parquet" ]]; then
    run "L3_$T"      "$T" "symchiral_ecfp,physchem,$M,stereo_flags,stereo_env,rem3di"   # (3) + Rem3Di
  fi
done

# label / target variants on the reference feature set
[[ " $TASKS " == *" cls "* ]] && run "L1margin_cls" cls "ecfp,physchem,$M" --label-margin 0.03,0.08
[[ " $TASKS " == *" rt "* ]]  && run "L1vr_rt"      rt  "ecfp,physchem,$M" --rt-target log_vr_max
[[ " $TASKS " == *" rt "* ]]  && run "L1all_rt"     rt  "ecfp,physchem,$M" --rt-records all
# harder out-of-distribution split (different holdout: compare these two with each other, not with the rest)
[[ " $TASKS " == *" cls "* ]] && run "L1scaf_cls"   cls "ecfp,physchem,$M" --group scaffold
[[ " $TASKS " == *" cls "* ]] && run "L2xscaf_cls"  cls "symchiral_ecfp,physchem,$M,stereo_flags,stereo_env" --group scaffold

python "$HERE/summarize_runs.py" --out-dir "$OUT"
