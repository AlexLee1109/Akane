#!/bin/bash
set -eu
cd "$1"
for f in {tracked,maintained}.{verify,pytest,node}.log; do
  shasum -a 256 "$f"
  grep -E '^(FAIL:|ERROR:|Ran |FAILED|SKIPPED|[0-9]+ (failed|passed)|# (pass|fail|skipped)|\[verify\] (PASS|FAIL))' "$f"
done
