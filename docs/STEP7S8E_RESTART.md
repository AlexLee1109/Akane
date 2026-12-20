# 7S8E · Native CPU/Metal execution optimization

## E0 · Checkpoint before experiments

Start and latest before logging `52ba22fa5634f3222da8dc44bda51ee1c8fa795e` on main. C handoff `3298dd682197b186c49645c742d0a42371a176e3`, evidence `dbf4bf07ab034c025e725cb94f2189080659b819`. Application `59416aaae3698016f091f27eed3331a9f0b9e12b`. Resolve current HEAD and latest E checkpoint with `git rev-parse HEAD HEAD:app` and `git log -1 --format=%H -- docs/STEP7S8E_RESTART.md`. Last dated entries below supersede earlier actions. User brief c0d54114-556b-43b6-93c0-5b07fb59bef4. 7S8D SKIPPED BY USER. Local only, single session, stop after E.

Scope verified. Preserve all eight working paths and the index including staged popup.py and index.html. Preserve untracked 6329 and ignored 34 entries, all 202 asset checks, models, store, credentials, character, conversation, identity, UI and website. Compare `git diff --cached --binary | shasum` 8e4cc9d7d06cbed40db1977a21eab592d01f0038 and `git diff --binary | shasum` cc4e9a1ff5bcf863bf7ac5b46acb8d3afd43d8c6. Excluding E docs, `git ls-files --others --exclude-standard -z` SHA1 5d71648301ce36efe4e25356736c361800581d5c. `git ls-files --others --ignored --exclude-standard --directory` SHA1 ec1a31b4ae5632b7ad25645f1193fb110df09721. Verify H/assets and H/mouth with shasum -c. No existing E records, active diagnostic process, listener or model holder at start.

[Exact matrix](step7s8e/experiment-matrix.json) and [B guard settings](step7s8b/policy-before.json) govern these trials. Production unchanged, no temporary patches yet. Current choice 512/256, six/six, original contexts and Q8_0. C's smaller graphs and fixed-suffix fidelity survive, GI failed, no recovery request followed. No attribution to microbatch. Prior registers and pressure risk open. [Progress](STEP7S8E_PROGRESS.md) and docs/step7s8e/ID.jsonl are the decision and raw records. No E trial started.

Next E1 inventory and deterministic gates, prepare disposable exports, then review EC and EM before optional GT. A normal initial pool of at least 11000 MiB is a comparison screen to avoid repeating GI's low-headroom regime. Actual admission and monitors always use existing policy. No change to production thresholds. Require the full automatic journey and cleanup, compare actual headroom and performance before deciding. A material slowdown (roughly 10% or worse on matched public or sustained measures) needs stronger evidence. No retention solely for smaller graph reports.

From repository root in zsh

```sh
export R="$PWD" py="$PWD/.venv/bin/python" T=/private/tmp/akane8e.5deSKof8 H=/private/tmp/akane6h.qaNv2UoZ D="$PWD/docs/step7s8e" A=/private/tmp/akane8a.N5aBeWJo
mkdir "$T/tracked"
git archive 52ba22f app tests scripts docs pyproject.toml | tar -xf - -C "$T/tracked"
ln -s "$R/models" "$T/tracked/models"
sh "$H/over.sh" maintained
```

On interruption inspect latest records, ledger last events, `ps -axo pid,rss,comm`, `lsof -nP -iTCP -sTCP:LISTEN` and `lsof -t` on each model. Require empty outputs with exit 1 on file probes. Confirm drained scheduler, released owners and no leases. Any missing terminal record means interrupted until investigated. Preserve evidence. Never overwrite an ID or repeat completed work. Use a fresh mktemp directory only if T is missing. See [A](step7s8a/README.md) for equivalent overlay. No push.
