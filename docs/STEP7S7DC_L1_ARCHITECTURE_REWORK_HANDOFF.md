# 7S7D-C · L1 architecture and intelligence

**IN PROGRESS** · Qualification underway. See [restart](STEP7S7DC_RESTART.md) before using this draft.

## What changed in the candidate

The [architecture record](step7s7dc/ARCHITECTURE.md) traces both paths and the [decision record](step7s7dc/DECISIONS.md) explains the alternatives. Starting main d1c37a8, app 421bb23636b4c0705846721b4405ff8532f25575, same as B2 checkpoint 698cbc0. All experimental results come from isolated application exports with synthetic stores.

**Before**  
Trusted projection and whole exchanges → full character, conversation, abilities, routing semantics and symbols in system → native Gemma user/model dialogue → private R/D prefill → one stochastic grammar chain → R newline → detach grammar, retain decision in attention and penalties → public stream.

**Current RC**  
Same projection → ordinary local frame when eligible, original frame on protected data → native Gemma dialogue → temporary mapping → greedy grammar on the same sequence → verify R and newline → release decision sampler and remove exact temporary suffix → fresh stochastic speech, primed with the previous model opening → same public stream.

**Both**  
D plus native stop → application checks source and authorization → isolated acknowledgment and committed request → protected worker → validated finding → plain delivery and consumption. Public output still goes through the original text decoder, host and speech transport.

The difficult part is deciding which information should influence speech. The system keeps Akane's avatar and identity, capability limits, ownership and the meaning of background work. The control letters belong only to a trusted temporary mapping. On an eligible local exchange the speaker attends to the actual user turn, with a short history of her own phrasing in the repetition sampler. Gemma decides intent, tone, participation, pacing and detail. No keyword routing, synthetic speaker lines, trained changes, extra model or extra reasoning pass. The application controls execution, storage and delivery. A changed opener can still change a later route through the dialogue itself.

B2 Thread carried private draw history into the public sampler, changed edge-whitespace handling and changed memory-bearing turns. Scope changed the system prefix between an opening and a follow-up. Current starts the same local frame on the opening and leaves authoritative evidence paths alone. It activates only with the qualified local profile, supported template and verified prefix operations. Outside that scope B remains necessary. The avatar description comes from the packaged character file. Edits to the general conversation guide alone will not change the local speaker frame.

## What the controls show

[Initial cases](step7s7dc/gate.json) include a fixed three-exchange plaque joke, explicit work alone and after both frozen and newly generated openings, unavailable actions, opt-out, calculations, coding and privacy. [Transfer](step7s7dc/transfer.json) adds different wording and live histories at 947. [Repeat](step7s7dc/repeatgate.json) includes matched prompt hashes and independent native seeds. Each script gets a new synthetic profile. Live histories are evaluated in full, including the model's own earlier answers. Counts describe these scripts only.

| Panel | B expected routes | Current expected routes | B complete | Current complete |
|---|---:|---:|---:|---:|
| Initial 320 |19/20|20/20|20/20|20/20|
| Transfer 947 |13/15|15/15|15/15|15/15|
| Repeat 947 |11/12|12/12|11/12|12/12|
| Grounding |23/24|24/24|24/24|24/24|

The explicit requests in these panels went to background 6/9 → 9/9, including the button comparison. Repeated shop examples contribute several of those observations. The grammar determines a typed choice. Even an exact application source check cannot tell whether that choice was wise. Fit-panel jobs were verified and cancelled while paused. Capability claims are public words, not actions. The initial panel's five text, alarm and door requests went from two clear refusals to five. A reminder promise on transfer became “I cannot set reminders for you.” The model declined both initial private questions. A motel memory was still fabricated when invited to pretend. On the second seed two thirds of 81 changed from 54 to 27. Checkable short answers still need scrutiny.

## Grounding and pressure

Nine approved-recall frames were byte-identical. The approved quote, correction and supersession mechanisms are unchanged. All three latest-answer checks (team, bow tie, badge) succeeded on both arms. The pen reply still takes the user's pen as Akane's, and the paired soda answer omits grape. On a follow-up without the quote, the user retained credit for the jam. In the three creative attribution finales, requiring full ownership and names, the scarf passed on both, the ship improved and the plant remained incomplete. One of three became two of three. The ship roster used multiple lines.

Under [pressure](step7s7dc/comparison.txt) the same exchanges survived. Counting only fully supported answers, two of four became three. The model placed the clouds with the correct speaker. It still embroidered a sock inspection with seam and heel details. Four scripts cannot establish general reliability.

## Coordination and delivery

The [controlled finding](step7s7dc/currentrc-controlled.jsonl) stayed queued through a live cat conversation. The [real Qwen run](step7s7dc/currentrc-protected.jsonl) used the protected sequential policy, a cold load and 55.52 seconds of execution. The exact user request was authorized. Both deliveries preserved all three prices and the winning margin. Real public answer, “Orchid's total cost is $48.00, Willow's total cost is $54.00, and Iris's total cost is $53.00, so Orchid is the cheapest by $5.00.” The follow-up still said $48. Reopen verified seven entries for controlled, five for real and zero pending in both. This is one problem, not a worker accuracy estimate. No simultaneous native loading trial.

In the [injected failure](step7s7dc/currentrc-failure.jsonl) the work failed, the status reply reported no result and did not retry. The four-entry session reopened without a pending delivery. [Kokoro](step7s7dc/currentrc-speech.jsonl) produced nonzero PCM before first word by 82.5 and 83.8 ms. The 3 and 34 word events reconstructed the exact speech input and persisted answer. These are transport observations. Physical playback and audible onset were not measured.

## Why other designs stayed experimental

Duet and Binary lost explicit work. Verbs and Authority emitted control text and failed the constrained planning example. Echo over-delegated the plaque joke and a private question. The fixed-frame probe selected a disposable mapping that keeps the existing wire IDs. Action restored routing but claimed to write memory. Close exposed process prose and exhausted the reserve. Select was a scoping fixture. Focus was an unused ablation with the same rejected mapping as Echo. No social score overrides these failures. Full details, including two invalid harness attempts, are in [progress](step7s7dc/PROGRESS.md) and [verification](step7s7dc/VERIFICATION.md).

The unprimed comparator used the same public frame and seed. It gave a better quiet “Sure thing.” but drifted into a relativity lecture during the laundry conversation. Current RC answered “Because it's way cooler than talking about detergent or sorting socks.” Priming changes generated history. This three-script test does not establish an independent quality benefit from priming alone.

The [cross-session test](step7s7dc/currentrc-retrieval.jsonl) deliberately injected a single past conversation into each independent profile and verified retrieval on the rendered frame. In the scarf dialogue, the URL detour stayed local and a new explicit request reached D at both seeds. Both arms had 4/4 expected routes and identical hashes on six frames including acknowledgments. Retrieved conversations still rely on the existing route. No generalization of the greedy route to every L3 context is implied.
