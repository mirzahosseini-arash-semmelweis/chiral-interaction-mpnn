#!/usr/bin/env bash
# run_diagnostics.sh — the two follow-ups to a pilot that failed its gates, plus the reliability report that
# says whether either can help.
#
# The pilot's DDG had a split-half reliability of 0.165, which caps |rho| at about 0.41 however good the
# underlying quantity is, and gave a noise-corrected rho of roughly 0.18 against a 0.20 bar. Two things could
# be responsible, and they need different fixes:
#
#   rescore    the scoring function. Vina is a smooth pairwise function with no directional hydrogen bonding
#              and no real electrostatics, which is where enantiodiscrimination lives. GFN-FF/GFN2-xTB
#              interaction energies on the poses you ALREADY have test this, with no re-docking.
#   tightbox   the search. The pilot's box spanned the whole central region, several grooves at once, so two
#              runs with different seeds were not scoring the same site. Single-groove boxes test this, and
#              need a re-dock.
#
# Run rescore first: it is far cheaper and it is the more likely culprit.
#
#   bash run_diagnostics.sh reliability     # on the existing run; costs nothing, run this first of all
#   bash run_diagnostics.sh rescore
#   bash run_diagnostics.sh tightbox
#   bash run_diagnostics.sh all
#
# Environment: DATA, RECEPTOR_STAGE as in run_pilot.sh. XTB_METHOD=gfnff|gfn2, SITES=4, N_RESCORE=
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
RS="${RECEPTOR_STAGE:-../receptor_stage}"
SITES="${SITES:-4}"
SITE_BOX="${SITE_BOX:-15}"
SNAPSHOTS="${SNAPSHOTS:-5}"
CONFORMERS="${CONFORMERS:-3}"
SEEDS="${SEEDS:-2}"
SEARCH_MODE="${SEARCH_MODE:-balance}"
XTB_METHOD="${XTB_METHOD:-gfnff}"
N_RESCORE="${N_RESCORE:-}"
STAGE="${1:-all}"

PY="${PY:-}"
if [[ -z "$PY" ]]; then
  for M in micromamba mamba conda; do
    command -v $M >/dev/null 2>&1 && PY="$($M run -n "${ENV_NAME:-cspdock}" python -c 'import sys; print(sys.executable)' 2>/dev/null | tail -1)" && break
  done
fi
[[ -x "${PY:-}" ]] || { echo "No python found; activate the cspdock environment or set PY=..."; exit 1; }
export PATH="$(dirname "$PY"):$PATH"
echo "python: $PY   stage: $STAGE"
step() { echo; echo "################ $*"; }

# ---------------------------------------------------------------- reliability of what you already have
if [[ "$STAGE" == "reliability" || "$STAGE" == "all" ]]; then
  if [[ -f dock/poses.parquet ]]; then
    step "reliability of the existing run"
    "$PY" reliability.py --poses dock/poses.parquet --pilot pilot --out dock --per-csp
    echo
    echo "Read the last lines per CSP. If the noise-corrected rho is itself below the bar, neither diagnostic"
    echo "below will rescue this run: the scoring function or the rigid receptor is the limit, and the next"
    echo "step is a different model, not more compute."
  else
    echo "no dock/poses.parquet; run run_pilot.sh first"
  fi
fi

# ---------------------------------------------------------------- re-prep ligands (needed by rescore)
prep_ligands_v2() {
  if [[ -f pilot_diag/ligands.csv ]]; then
    echo "pilot_diag/ligands.csv exists; skipping"
    return
  fi
  step "prep_ligands (axis audit + per-ligand SDF for rescoring)"
  mkdir -p pilot_diag
  cp pilot/pilot.csv pilot_diag/ 2>/dev/null || true
  "$PY" prep_ligands.py --pilot pilot/pilot_molecules.csv --out pilot_diag --n-confs "$CONFORMERS" \
      --require-frozen-axes
  echo
  echo "axis_freeze_report.csv now says, per axis, whether the engine could still rotate it. The old"
  echo "branch-count check reported 29 failures; most of those are expected to be axes that were already"
  echo "rigid, which that check could not tell apart from a real failure."
}

# ---------------------------------------------------------------- 1. xTB rescoring of existing poses
if [[ "$STAGE" == "rescore" || "$STAGE" == "all" ]]; then
  prep_ligands_v2
  LIM=""
  [[ -n "$N_RESCORE" ]] && LIM="--n-molecules $N_RESCORE"
  step "rescore_xtb (plan)"
  "$PY" rescore_xtb.py --dock dock --pilot pilot_diag --receptors receptors_dock --out rescore \
      --method "$XTB_METHOD" $LIM --dry-run
  echo
  echo "Check the cost line. If it is hours, set N_RESCORE=60 for a first pass: 60 molecules is enough to"
  echo "see whether the rescored DDG correlates better than the Vina one."
  step "rescore_xtb (run)"
  "$PY" rescore_xtb.py --dock dock --pilot pilot_diag --receptors receptors_dock --out rescore \
      --method "$XTB_METHOD" $LIM
  step "gates + reliability on the rescored DDG"
  "$PY" gates.py --summary rescore/molecule_summary_xtb.csv --out rescore \
      --sane-dg-min -200 --sane-dg-max 20
  "$PY" reliability.py --poses rescore/rescore_poses.csv --score-col e_int --pilot pilot --out rescore --per-csp
  echo
  echo "Compare rescore/reliability.json with dock/reliability.json: if the noise-corrected rho rose, the"
  echo "scoring function was the limit and a QM-rescored pipeline is worth building. If it did not, it was not."
fi

# ---------------------------------------------------------------- 2. single-groove boxes, re-docked
if [[ "$STAGE" == "tightbox" || "$STAGE" == "all" ]]; then
  for pair in "ADMPC:AD" "CDMPC:OD"; do
    POLY="${pair%%:*}"; CSP="${pair##*:}"
    if [[ -f "receptors_tight/$CSP/boxes.json" ]]; then
      echo "receptors_tight/$CSP exists; skipping"
    elif [[ -d "$RS/md/$POLY/snapshots" ]]; then
      step "prep_receptor $POLY -> $CSP with $SITES single-groove boxes"
      "$PY" prep_receptor.py --md "$RS/md/$POLY" --out receptors_tight --name "$CSP" \
          --sites "$SITES" --site-box "$SITE_BOX"
      cp "$RS/md/$POLY/atoms.json" "receptors_tight/$CSP/atoms.json" 2>/dev/null || true
    else
      echo "WARNING: no snapshots at $RS/md/$POLY/snapshots; CSP $CSP skipped"
    fi
  done
  step "dock into the site boxes (plan)"
  "$PY" dock.py --pilot pilot --receptors receptors_tight --out dock_tight --snapshots "$SNAPSHOTS" \
      --conformers "$CONFORMERS" --seeds "$SEEDS" --search-mode "$SEARCH_MODE" --dry-run
  echo
  echo "The batch count is multiplied by the number of sites, but each box is roughly 9x smaller, so the"
  echo "search per box is much cheaper. Time a --limit-molecules 10 run before committing."
  step "dock into the site boxes (run)"
  "$PY" dock.py --pilot pilot --receptors receptors_tight --out dock_tight --snapshots "$SNAPSHOTS" \
      --conformers "$CONFORMERS" --seeds "$SEEDS" --search-mode "$SEARCH_MODE"
  step "analyze + gates + reliability on the tight-box run"
  "$PY" analyze_docking.py --dock dock_tight --pilot pilot --receptors receptors_tight
  "$PY" gates.py --summary dock_tight/molecule_summary.csv --poses dock_tight/poses.parquet \
      --mirror dock_tight/mirror_control.csv --out dock_tight
  "$PY" reliability.py --poses dock_tight/poses.parquet --pilot pilot --out dock_tight --per-csp
  echo
  echo "The number to watch is reliability, not rho: a tighter box should raise the reliability (two seeds"
  echo "scoring the same pocket). If reliability rose but rho did not, the DDG is reproducible and wrong,"
  echo "which points at the scoring function or the receptor model rather than the search."
fi

exit 0
