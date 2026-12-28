#!/bin/bash
set -euo pipefail
D=docs/step7s7g
P=.venv/bin/python
T=$1
revision=$(git rev-parse HEAD)
git rev-parse HEAD HEAD:app > "$D/tested.txt"
bash docs/step7s7cb/regression.sh "$revision" "$T" > "$D/suite.txt" 2>&1
bash docs/step7s7cb/native.sh "$T" vocabulary
bash docs/step7s7cb/summarize.sh "$T" > "$D/regression.txt"
cp "$T/V1.jsonl" "$D/"
"$P" -B -m pytest -q -p no:cacheprovider tests/test_adaptive_generation.py tests/test_adaptive_context.py tests/test_step7s8g.py tests/test_l1_context_reliability.py docs/step7s7cb/test_recovery.py tests/test_gemma_native.py tests/test_advanced_memory.py > "$D/release-focused.txt"
"$P" -B -m pytest -q -p no:cacheprovider docs/step7s7ca/test_evidence.py -k 'speech or public_only_transport' > "$D/transport.txt"
"$P" -B -m pytest -v --tb=short -p no:cacheprovider tests/test_native.py tests/test_cancellation.py tests/test_scheduler.py tests/test_async_delegation.py tests/test_lazy_duplex.py tests/test_native_background.py tests/test_step7s8f.py -k 'deadline or cancel or failure_then_new' | sed 's/ *$//' > "$D/cancellation.txt"
mkdir "$D/regression-logs"
for f in "$T"/{tracked,maintained}.{verify,pytest,node}.log; do
    cp "$f" "$D/regression-logs/$(basename "$f").txt"
done
"$P" -B -m pytest -q -p no:cacheprovider tests/test_{indented_finding,evidence_pair,voice_projection,opening_perspective,local_exchange,adaptive_context,adaptive_generation,step7s8h_admission,step7s8h_idle,step7s8h_diagnostics,step7s5d,step7s5f}.py > "$D/release-tests.txt"
