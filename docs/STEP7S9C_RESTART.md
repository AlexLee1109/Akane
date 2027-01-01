# 7S9C closeout and restart

The protected workload finished. No endurance restart is pending. Read the [tier decisions](step7s9c/RELEASE_QUALIFICATION.md), [measurements](step7s9c/ACCOUNTING.md), [timeline](step7s9c/PROGRESS.md) and [results](step7s9c/results.json). Phase 8 has not started.

## Identify the measured build

The release candidate includes the unpublished working copy. The Git branch alone lacks the earlier overlays. The base is 701b25c04cadb3ba149cc3dbcd26a92bb3bd52dc. The runtime patch captures 18 existing app paths, including the removal of routing.py and context_selection.py. The next two patches isolate the server fixes (6603cc6) and popup fix (e203bc1) against that overlay. Check the measured tree from the project root before launching.

```sh
D=docs/step7s9c
shasum -a 256 -c "$D/app.sha256" "$D/native.sha256" "$D/desktop.sha256" "$D/suite.sha256"
test ! -f app/ai/conversation/routing.py && test ! -f app/ai/conversation/context_selection.py
```

For an independent app export use an empty directory. Do not apply patches over an existing working copy. The middle hash identifies the backend used for endurance. Only popup.py and static/app.js differ at the final step.

```sh
D="$PWD/docs/step7s9c"
T=$(mktemp -d)
git archive 701b25c04cadb3ba149cc3dbcd26a92bb3bd52dc app | tar -xf - -C "$T"
(cd "$T" && git apply "$D/runtime.patch" && shasum -a 256 -c "$D/initial.sha256" &&
 git apply "$D/fix.patch" && shasum -a 256 -c "$D/server.sha256" &&
 git apply "$D/playback.patch" && shasum -a 256 -c "$D/app.sha256")
```

The export requires the local pinned Python environment, native dependencies, model files and avatar assets listed in the manifests. The ignored local-suite.tar.gz preserves the suite and script overlays on this Mac. Use it only in a fresh export with the tracked fixtures required by docs/step7s8i/regress.sh. The server and client suite commands are `bash docs/step7s9c/regress.sh` and `node --test tests/*.cjs`. The logs here are from the one final run. Offline reduction uses `.venv/bin/python docs/step7s9c/report.py`.

## Protected restart

Close Akane normally and verify no active GGUF holders, pressure 1 and sufficient headroom. Leave other applications and all resource guards alone. Wait on a refusal. The following selects the installed library and protected scheduling for this invocation, leaving the saved concurrency and voice preferences intact.

```sh
env -u LLAMA_CPP_LIB_PATH AKANE_NEXT_L2_CONCURRENT=false .venv/bin/python -m app popup
```

The measured tests used disposable profiles with speech enabled. Normal startup uses the saved voice setting. To return from the optional build, exit completely and use the same protected command in a fresh process. No dylib replacement is needed.

## Rollback

Use a separate verified export to avoid disturbing unpublished changes. Reverse only the desired patch. Rolling back playback can reintroduce stale audio. Reversing fix.patch restores the original first-draw failure and ambiguous cancellation diagnostics.

```sh
(cd "$T" && shasum -a 256 -c "$D/app.sha256" &&
 git apply -R --check "$D/playback.patch" && git apply -R "$D/playback.patch" &&
 shasum -a 256 -c "$D/server.sha256")
(cd "$T" && git apply -R --check "$D/fix.patch" && git apply -R "$D/fix.patch" &&
 shasum -a 256 -c "$D/initial.sha256")
```

On a clean branch, revert e203bc1 for playback or 6603cc6 for the server corrections. Keep the original runtime overlay and all user data. No migration is required.
