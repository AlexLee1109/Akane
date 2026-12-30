# 7S8I closed

**No pending run.** See [accounting](step7s8i/ACCOUNTING.md), [progress](step7s8i/PROGRESS.md) and [results](step7s8i/results.json). Experimental concurrency remains opt-in. No endurance or subsequent phase was started.

The phase is isolated on branch 7s8i-native-efficiency from 739c7bc78cba954ff0b54564744c5f936cf74bec. Measurements used the existing, partly unpublished 7S7Q and H-B working tree. Those earlier edits, including the paired free/file-backed gate, are not part of the branch delta. Retain them when integrating. A clean remote checkout alone is not the exact tested application. [Working file hashes](step7s8i/final.sha256) identify the two resulting runtime files on this Mac.

## Retained configuration

The normal launcher keeps the installed library. It benefits from faster foreground guard queries and reuse of the immutable system frame across sessions within one profile. The additional token grammar filter and lazy Qwen input require **explicit** selection of the local release library. The virtual environment, Metal backend, sampling, contexts, templates, model files, Kokoro and admission settings are unchanged. No dylib is committed.

From the repository root on this machine, after stopping any other model owners, use the following for one optional launch.

```sh
shasum -a 256 -c docs/step7s8i/native.sha256 &&
LLAMA_CPP_LIB_PATH="$PWD/native/7s8i/lib" .venv/bin/python -m app popup
```

The launch leaves the environment setting scoped to that command. The 0.3.38 binding chooses the library before model creation. The adapter checks the selected libllama path, versioned ggml dependencies, binding files, GGUF directory and context. Qualified L2 reports lazy_input true only on the optional build. Unknown binaries do not receive the calibrated pair or optimized profiles. A missing library override may fail at import. Remove the override and restart to recover. The adapter never installs a replacement. Keep concurrency disabled for protected sequential use.

## Native provenance and rebuild

The installed library reports ggml 1.0.0 f5e6915-dirty. Its original complete compiler flags and local changes are unknown. The [hash manifest](step7s8i/native.sha256) and [observed capability flags](step7s8i/Before.jsonl) identify it. Python 3.13, llama-cpp-python 0.3.38. Both new builds used the [0.3.38 source distribution](https://pypi.org/project/llama-cpp-python/0.3.38/#files), binding 12b4de4141a7419080b451b8254a21abc99fb97f and vendor [f5e6915c28f10330885fcb9243a93ae98d3115ab](https://github.com/ggml-org/llama.cpp/tree/f5e6915c28f10330885fcb9243a93ae98d3115ab). The three inspected Python files matched the installation. Apple clang 21.0.0 clang-2100.4.1.1, arm64-apple-darwin27.2.0. The [release script](../native/7s8i/build.sh) records exact C++17, O3, NDEBUG, PIC, shared-library macros, unity batches, install name, rpath and link flags. It links the existing ggml CPU, BLAS, Metal and base libraries. No Metal source rebuild or ABI additions. Two clean source extractions produced the identical release hash. The [diagnostic build](step7s8i/build.sh) had hash 6fa83ce09497597495dca0ecf0ad3579fe9fa35791a9d0d2465045866d2fa556 and is excluded from production.

For a fresh build only, with no existing native/7s8i/lib, supply the verified archive and extract into a new temporary directory. The build stops before installation on a digest mismatch. Existing builds are never overwritten.

```sh
T=$(mktemp -d)
curl -fsSL https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz -o "$T/source.tar.gz" &&
echo "0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f  $T/source.tar.gz" | shasum -a 256 -c - &&
tar -xf "$T/source.tar.gz" -C "$T" --strip-components 1 &&
bash native/7s8i/build.sh "$T"
```

## Verification and rollback

Offline replay requires no model. The maintained H-B export ran once with the optional library and the model directory linked for vocabulary checks. See [suite list](step7s8i/regress.sh), [pytest](step7s8i/pytest.log), [focused](step7s8i/focused.log) and [Node](step7s8i/node.log). 810 tests and 181 subtests passed, plus 21 Node tests. Focused tests overlap. The suite covers the public boundary, isolation, cancellation, recovery, admission, lifecycle, publication, history and voice. All 15 new tests also passed on the staged app alone. Native mixed testing covers functional overlap, speech and publication. Cancellation coverage here is regression-based.

```sh
.venv/bin/python docs/step7s8i/reduce.py
shasum -a 256 -c docs/step7s8i/final.sha256
git apply --reverse --check docs/step7s8i/runtime.patch
```

To disable the optional native work, unset LLAMA_CPP_LIB_PATH and restart. To roll back the two application files on the measured overlay after shutdown, run the following from the root. It reverses only the phase hunks. For a clean branch use a normal revert of the phase commit instead.

```sh
shasum -a 256 -c docs/step7s8i/final.sha256 &&
git apply --reverse --check docs/step7s8i/runtime.patch &&
git apply --reverse docs/step7s8i/runtime.patch
```
