# Reproducing the 7S7B comparison

In a **disposable Git export** with the project interpreter and both local model files linked under models/, run from the export root. The commands overwrite only the exported guide. The harness redirects both storage roots before application import. Use a fresh export per batch. Do not reroll a poor response.

```sh
set -e
for variant in original lean thread turn
do
    cp "docs/step7s7b/$variant.md" app/ai/conversation/conversation.md
    python - "$variant" < docs/step7s7b/run.py > "$variant.log"
done
```

For the separate fresh runs use the corresponding exported guide with `python - "$variant" confirm < docs/step7s7b/run.py` or substitute `smoke`. The two input lists contain seed and user text. Keep stdout lines starting with an opening brace. A preflight failure or resource stop is a result. The native guards require working macOS memory counters and exclusive model admission.

## Evidence

Each output's first row contains native configuration plus [byte count, SHA-256, Gemma token count] per resource. Resource counts omit BOS and special parsing. Native prompt hashes and input counts include the rendered template. The final row records cold store verification, holder checks and samples at preflight and between turns. No weighted inference after reopening in those checks.

* **Live** uses Application.reserve and run_turn, a fresh profile per run and real spoken decisions. D denotes admission with public acknowledgment, R direct speech, plain a host-disabled turn. Dispatch is paused and admitted jobs are cancelled before execution. Compare decision hashes separately for D. The sampled count and output reservation refer to the public pass. Native sampled counts may include private prefix and stop positions. Streamed, returned, stored and cold-reopened strings must agree.
* **Fixed** holds the baseline history, including any earlier model mistakes. At startup the original writes baseline-frames.jsonl in scratch. Each trial decodes only frames whose conversation-neutral digest differs from its own live input. Equal inputs reuse their live observation. For a baseline D, the ID ending in D is its decision input, the numeric ID its separate acknowledgment. A replayed decision has no admission authority. Streaks never connect separate replays.
* **A-prefixed fixed** uses just the suffixes of selected synthetic 7S7A frames in history.jsonl. Restore the unchanged character and guide, verify against A's full prompt hashes, then substitute only the guide. A1 tea, A7 watercolor, A13 preference, A16 choice attribution, A20 unapproved ink change, A22 notebook request and A25 Pine synthesis. The query text is in the suffix or A's matching original case. **Validated** restores A's two synthetic receipt stores and delivers through the host. No fresh Qwen inference.

## Reading review.tsv

Join by run and case. Prefix l means live, f fixed, v validated. Live IDs 1–10 reproduce A's social thread, 11–18 the day, 19–21 the invitation. IDs 0 and 22–26 are controls. Confirmation and smoke restart numbering at 0. Fixed comparisons are paired diagnostics and never included as extra live conversations.

Words include contractions, hyphenated terms and digits. Sentence estimates split on terminal punctuation or newlines, treating ellipses as pauses. Questions count question marks, including rhetorical and echo questions. End ignores trailing whitespace, asterisks and closing quotes. Streak is the current run of question endings in that live session. Repeat marks a repeated pair of opening words, lowercased within the run's live turns. Measures describe the text. They do not determine the evaluation.

One human-readable judgment per reply follows. Fit codes are C naturally concise, D appropriately detailed, T excessively terse, V unnecessarily verbose, R repetitive, I incomplete, O overexplained. A dash means no applicable text or flag. Question codes in order are N necessary clarification, C relevant curiosity, U useful continuation, R redundant, G generic engagement, A already answered, W unwanted continuation after closure, X irrelevant diversion. N/C/U served the interaction. R includes rhetorical echoes that mainly repeated supplied information. A question about a fresh detail can be useful even in a run of questions.

Flags identify H generic service or process language, E opening echo of the user, B context or task error, S speaker confusion or ambiguity, F unsupported capability or action, P public label or internal instruction. No flag means no specific problem marked. Flags and fit are independent. A wrong answer may be concise. Read the actual output before drawing conclusions.

### Lean interruption

The initial runner at a2b3b3d asserted completion and stopped after logging l18. For exact historical staging, run the original and Lean at that checkpoint, retaining Lean stdout as lean-first.log. Then use the closing runner with the same frames file. Only Lean detects that file and skips the 19 attempts already recorded. Combine the JSON rows from the first run with those of the continuation, retaining one copy of their identical configuration. The first store was disposable and did not get a cold-read check. Its completed replies were checked at write time. A new preflight confirmed release. The final release and memory samples in lean.jsonl describe only the continuation. A clean rerun with the closing runner records an empty development failure and continues in the same store, so later live retrieval can differ. The fixed inputs remain anchored to the original.
