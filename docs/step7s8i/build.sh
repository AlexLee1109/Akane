#!/bin/bash
# Diagnostic build only. Run from repository root, passing an extracted 0.3.38 sdist.
set -eu
D="$PWD/docs/step7s8i"
lib="$PWD/.venv/lib/python3.13/site-packages/llama_cpp/lib"
cd "$1/vendor/llama.cpp"
test "$(git rev-parse HEAD)" = f5e6915c28f10330885fcb9243a93ae98d3115ab
if git apply --check "$D/experiment.patch" 2>/dev/null; then git apply "$D/experiment.patch"; fi
git -c diff.suppressBlankEmpty=true diff | cmp "$D/experiment.patch" -
mkdir -p diagnostic
cd diagnostic
printf '#define LLAMA_VERSION "1.0.0-dev"\n#define LLAMA_COMMIT "7s8i-diagnostic"\n' > llama-version.h
export LC_ALL=C
awk 'FNR==1 {print "#include \"" FILENAME "\"" > ("unity" int(i++ / 16) ".cpp")}' ../src/models/*.cpp
printf '%s\n' ../src/*.cpp unity*.cpp | xargs -P4 -n1 clang++ -std=c++17 -O3 -DNDEBUG -fPIC -DLLAMA_BUILD -DLLAMA_SHARED -DGGML_SHARED -I. -I../src -I../include -I../ggml/include -c
clang++ -dynamiclib -Wl,-install_name,@rpath/libllama.1.dylib -Wl,-rpath,@loader_path -compatibility_version 1.0.0 *.o -L"$lib" -lggml -lggml-cpu -lggml-blas -lggml-metal -lggml-base -o libllama.dylib
for f in "$lib"/libggml*.dylib; do ln -sf "$f" .; done
ln -sf libllama.dylib libllama.1.dylib
shasum -a 256 libllama.dylib
