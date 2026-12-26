#!/bin/bash
# From checkout root, supply an immutable revision and a new scratch directory.
set -euo pipefail
rev=$(git rev-parse --verify "$1^{commit}")
T=$2
mkdir "$T"
P="$PWD/.venv/bin/python"
for tree in tracked maintained; do
  mkdir "$T/$tree"
  git archive "$rev" app tests scripts pyproject.toml docs/STEP7S5C_NATIVE_RESULTS.md docs/step7s8{a,b,c,e} | tar -xf - -C "$T/$tree"
done
cp scripts/verify.py "$T/tracked/scripts/"
cp tests/*.py tests/*.cjs "$T/maintained/tests/"
if [[ "$rev" != "$(git rev-parse 3e7f8d6)" ]]; then
  patch -s -F0 -p1 -d "$T/maintained" < docs/step7s7cb/maintained.patch
fi
cp -R tests/fixtures "$T/maintained/tests/"
cp scripts/*.py scripts/*.json "$T/maintained/scripts/"
mkdir -p "$T/maintained/docs/step7b-planning"
cp docs/step7b-planning/gguf.json "$T/maintained/docs/step7b-planning/"
cp docs/step5b-baseline-character.md "$T/maintained/docs/"
diff -qr "$T/maintained/app" "$T/tracked/app"
git diff --exit-code "$rev" -- app
cp docs/step7s8f/vocabulary.py "$T/"
export PYTHONPATH=.:tests HOME="$T" PYTHONDONTWRITEBYTECODE=1
unset AKANE_NEXT_L2_CONCURRENT NEXT_L2_CONCURRENT AKANE_TTS
failed=0
check() {
  local log=$1
  shift
  "$@" > "$T/$tree.$log.log" 2>&1 || failed=1
  tail -2 "$T/$tree.$log.log"
}
for tree in tracked maintained; do
  cd "$T/$tree"
  extra=()
  if [[ "$tree" == maintained ]]; then
    mkdir models
    "$P" -B -c "from scripts.gguf_fixture import metadata_only_gguf; from pathlib import Path; Path('models/Qwen3.5-9B-Q4_K_M.gguf').write_bytes(metadata_only_gguf('qwen35'))"
    extra=(--deselect=tests/test_llama_memory_benchmark.py::LlamaMemoryBenchmarkTests::test_resume_guard_never_retries_a_native_failure)
  fi
  check verify "$P" -B -m scripts.verify
  if [[ "$tree" == maintained ]]; then mv models "$T/metadata"; fi
  check pytest "$P" -B -m pytest -q -rfs --tb=short -p no:cacheprovider tests ${extra[@]+"${extra[@]}"}
  check node node --test tests/*.cjs
done
exit "$failed"
