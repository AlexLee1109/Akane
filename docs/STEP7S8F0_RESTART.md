# 7S8F0 restart

Start on main at `246f046ecdd0833fd7a1a7d87c4509741c066337`, app `59416aaae3698016f091f27eed3331a9f0b9e12b`. Brief f9aa76ad-42a5-4dde-8c08-8585c6e4205a. Single-session documentation audit only through F0-3. No production edits, personal data, dependency changes, model experiments without a recorded decision, or remote writes. Check the **last** entry below and [progress](STEP7S8F0_PROGRESS.md) before resuming. Later entries supersede earlier next actions.

## Reconcile before work

- Run `git rev-parse HEAD HEAD:app`, `git log --oneline 246f046..HEAD`, `git diff --cached --binary | shasum`, `git diff --binary | shasum`. Compare [baseline](step7s8f0/inventory.json) including all 54 working app file digests, installed distributions, model lengths, runtime and host. Preserve staged popup.py and index.html, eight working paths, local UI additions and all unrelated files. Never reset the index. Stage and commit with explicit F0 pathspecs and `git commit --only`.
- Compare `git ls-files --others --exclude-standard -z | shasum` (6,329 entries before F0) and `git ls-files --others --ignored --exclude-standard --directory | shasum` (34 collapsed). Exclude only new uncommitted F0 files. Inventory records counts by root and stream hashes to avoid publishing private filenames. No model holder or Akane service at entry. Check `ps -axo pid,rss,comm`, TCP listeners and `lsof -t` on each model on resume. Never stop another process.
- Use [matrix](step7s8f0/AUDIT_MATRIX.md). Keep completed and adverse observations. No repetition for a favorable result. Reread only evidence needed for unresolved claims. No live load scheduled. If interrupted during a probe, verify its terminal event and release before continuing. Never treat absent evidence as success.

## Entry

Environment captured. Next F0-1, trace actual runtime and failure paths against the development records. Then F0-2 and F0-3 within this same audit.
