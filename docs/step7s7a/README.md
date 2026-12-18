# Reproducing 7S7A

Use a clean Git export with the qualified local GGUF files linked at models/ and the project virtual environment. Run from the export root. These commands replace **only the export's** character file. Never point the tests at personal storage. Use a fresh export for each batch so the baseline creates a new frames.jsonl. The scripts require access to Metal and the standard macOS counters. Leave admission failures intact.

```sh
set -e
for variant in original voice spark company
do
    cp "docs/step7s7a/$variant.md" app/ai/conversation/character.md
    python - "$variant" < docs/step7s7a/compare.py > "$variant.log"
done
```

For a separate application check, start again in an unmodified linked export and run `python - < docs/step7s7a/smoke.py`. Its first turn is the standalone H seating check. Only run the smoke script against a trial in a separate export with its character installed. Preserve the comparison files here as historical evidence.

## Reading the records

* The first row gives the effective settings. Each resource array holds bytes, SHA-256 and Gemma tokens (no BOS or special parsing). Prompt digests cover the actual formatted input. The fixed digest replaces only the character text, omitting its terminal newline from the replacement. Equal digests mean identical history, role rendering, source timestamps and remaining instructions. The original resource is also in Git at 9a471dc. Conversation and routing stayed there.
* The first 22 cases run through Application.reserve and run_turn with genuine routing. Within each key, each version sees its own prior replies. The hello session resumes after the four-turn opening and other sessions. All are siblings of H's synthetic fixture, so retrieval can also bring in other conversations. Each live reply must equal both the concatenated deltas and the committed text. An admitted job has a decision and a separate acknowledgment. Pause dispatch and cancel the queued work before execution, as in H's isolated controls.
* Rows 23–24 of the original restore validated press and conflict receipts and deliver through the host. Row 25 replays the exact rendered Pine synthesis. These are independent of the seating acknowledgment. No live worker. The original file also includes the separate clean seating application result after its first release row.
* The runner writes rendered baseline frames locally. Candidates reuse any identical fixed input already sampled. For other histories, replay indexes 1–25 point to the corresponding original case. Index 26 is the clean H seating decision and 27 the isolated acknowledgment with the original JSON grammar. Replays use guarded native decoding with the baseline stops, reserve and routing grammar, without host dispatch, memory edits or persistence. D has no public text. A separately tested acknowledgment does not imply admission. Do not count repeated contexts as independent samples.
* The final row checks cold storage reopen and exclusive model release. Resource extrema are from preflight and between-turn samples. First-run logs also have a non-JSON preflight line. Retain lines beginning with an opening brace for comparison. Native output may vary even with fixed seeds. Compare both meaning and prompt hashes.

The portable runner unpacks synthetic.json instead of copying H's temporary fixture folders. It holds the G.6 synthetic sibling sessions used by H, the two G.4 receipt stores and the three character-neutral H inputs. Restore the pending tea query from its original completed exchange. No live transcripts, configuration secrets, private model reasoning or model weights are needed in the fixture.
