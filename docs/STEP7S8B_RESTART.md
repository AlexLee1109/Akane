# 7S8B restart · IN PROGRESS

Objective — calibrate existing resource admission on the 18 GiB M3 Pro. Preserve every guard. No overlap. One session only, no child agents, no push. User instructions in the 7S8B pasted request (local attachment 63cd6314-8eef-436a-b0ec-dea85fe648c6).

IN PROGRESS initial inventory. Resolve git rev-parse HEAD HEAD:app and inspect workspace before proceeding. Read STEP7S8A_RUNTIME_BASELINE_HANDOFF.md and step7s8a/README.md. Preserve staged, working, untracked and ignored paths including all UI, artwork, Celestial resources, private storage and credentials. Use only synthetic profiles. No change to production, model, sampling, deadlines or safety settings. NOT STARTED replay, adverse checks, weighted work, decision, verification and handoff. No model runs or modifications yet. On interruption inspect the ledger, processes and model holders before resuming. Never repeat completed work or retry a guard failure.

## Inventory COMPLETE · 19 Dec UTC, 18 Dec local

Start and last verified HEAD eef7fe6c78546bc57031f22e42f1b62d1b7d8ef1, parent 8377f8181830f1751b029540dddbee1dd683328b, app 59416aaae3698016f091f27eed3331a9f0b9e12b. Current HEAD resolves via git rev-parse HEAD (use latest checkpoint below). git status -sb -uno showed main +28, two staged UI files and eight working paths. git diff --cached --binary and git diff --binary piped to shasum match STEP7S8A_PROGRESS.md, as do git ls-files --others --exclude-standard -z excluding B files (6329), git ls-files --others --ignored --exclude-standard --directory (34) and shasum -c on both H manifests (202 rows).

Commands from repository root in zsh. Reuse this disposable export, never copy personal data.

```sh
export R="$PWD" py="$PWD/.venv/bin/python" T=/private/tmp/akane8b.DALfRG3m H=/private/tmp/akane6h.qaNv2UoZ D="$PWD/docs/step7s8b"
# T created by mktemp -d /private/tmp/akane8b.XXXXXXXX
mkdir "$D" "$T/tracked"
git archive HEAD app tests scripts docs pyproject.toml | tar -xf - -C "$T/tracked"
ln -s "$R/models" "$T/tracked/models"
"$py" -B - < docs/step7s8a/config.py > "$T/config.json"
cmp "$T/config.json" docs/step7s8a/config.json
```

Effective config unchanged. Independent lazy, automatic async on, concurrent enabled by default, protected sequential selection only in measurement. Gemma 4 E4B IT QAT UD-Q4_K_XL 4096, no thinking, 256/64/384, seed 320. Qwen3.5-9B Q4_K_M 2048, thinking 1024/256, 72/120 s, seed 84121. Metal mmap all layers, flash Q8_0 K/V, 512/256, six threads per model on 0.3.38. Keep sampling as recorded in step7s8a/idle.jsonl. Matched policy 5632/7680 MiB plus 1536 reserve, 7168/9216 entry, 512 inside cold allowance after weights. Availability 10%, pressure 1 and swap/pageout 0/8 MiB except resident foreground permits 2 and 32/32. Fresh restoration, monitoring, exclusivity, cancellation, cooldown and holder checks mandatory. No forced pressure.

IN PROGRESS B1. Next run no-load replay from 7S8A ledgers. Then B2 adverse records and targeted tests. B3/B6 one integrated B only if safe. B4/5 assess retention, verify and hand off. Question — do the observed margins justify changing either allowance? Production untouched. References STEP7S5_ISSUES.md, STEP7S5G6_FINAL_INTEGRATED_QUALIFICATION_HANDOFF.md, STEP7S6H_FINAL_ARCHITECTURE_HANDOFF.md, STEP7S4_FOREGROUND_RESPONSIVENESS_HANDOFF.md, STEP7S8A_PROGRESS.md and STEP7S8A_RUNTIME_BASELINE_HANDOFF.md under docs. No allowance meter assumed.

## B1 COMPLETE

Ran `PYTHONPATH=. "$py" -B "$D/replay.py"` before loads. Saved policy-before.json and replay.jsonl (686 references including duplicate/exported readings, 427 in-interval guards, no replay denials). Preserve originals. B1 checkpoint resolves with git log -1 --format=%H -- docs/step7s8b/replay.jsonl. Next B2 replay G6, H and S4 then deterministic tests in export. No weighted attempts, edits to production or failures.
