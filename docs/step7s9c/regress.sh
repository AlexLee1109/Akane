#!/bin/bash
# Preserve the maintained 7S8I export and include the eleven speech checks in one pytest invocation.
set -euo pipefail
D=docs/step7s9c
unset LLAMA_CPP_LIB_PATH
shasum -a 256 -c "$D/app.sha256" "$D/suite.sha256" >/dev/null
test ! -f app/ai/conversation/routing.py && test ! -f app/ai/conversation/context_selection.py || exit 1
sed 's/step7s8\*,voice_projection/step7s8*,step7s9ab,step7s9c,voice_projection/' docs/step7s8i/regress.sh | bash
