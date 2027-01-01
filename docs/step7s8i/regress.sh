#!/bin/bash
set -euo pipefail
T=$(mktemp -d /tmp/akane-i-regression.XXXXXXXX)
P="$PWD/.venv/bin/python"
mkdir -p "$T/maintained/docs/step7b-planning" "$T/maintained/tests" "$T/maintained/scripts"
git archive HEAD docs/STEP7S5C_NATIVE_RESULTS.md docs/step7s8{a,b,c,e} pyproject.toml | tar -xf - -C "$T/maintained"
git ls-files -z app | "$P" -c 'import os,sys,shutil,pathlib
for file in os.fsdecode(sys.stdin.buffer.read()).split("\0"):
 if os.path.isfile(file):
  dest=pathlib.Path(sys.argv[1],file)
  dest.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(file,dest)' "$T/maintained"
cp tests/*.py tests/*.cjs "$T/maintained/tests/"
cp -R tests/fixtures "$T/maintained/tests/"
cp scripts/*.py scripts/*.json "$T/maintained/scripts/"
cp docs/step7b-planning/gguf.json "$T/maintained/docs/step7b-planning/"
cp docs/step5b-baseline-character.md "$T/maintained/docs/"
ln -s "$PWD/models" "$T/maintained/models"
cd "$T/maintained"
export PYTHONPATH=.:tests HOME="$T" PYTHONDONTWRITEBYTECODE=1
unset AKANE_NEXT_L2_CONCURRENT NEXT_L2_CONCURRENT AKANE_TTS
"$P" -B -m pytest -q -rfs --tb=short -p no:cacheprovider tests/test_{step7s8*,voice_projection,adaptive_generation,local_exchange,routing_marker_leakage,lazy_duplex,independent_runtime,native,native_background,native_recovery,native_calibration,gemma_native,automatic_finding_delivery,async_delegation,autodelegation,late_delivery,result_handoff,background,background_run,cancellation,scheduler,semantic_history,unified_history,chronological_context,periodic_context,compaction,incremental_compaction,automatic_context,context_integration,static_prefix_audit,advanced_memory,memory,model_configuration_evaluation,step7b6_admission,step7b6p1_admission,long_session,session_resume,startup,remote_l2}.py
