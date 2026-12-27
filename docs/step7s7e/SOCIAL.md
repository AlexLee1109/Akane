# Ordinary conversation and judgment

All ratings are my own, 0–10. Scripts were shuffled, both arms hidden until all four marks files were saved, and read as whole trajectories. Style could identify an arm. One human comparison on the tie joke independently favored D-C's structural-integrity comeback over Portrait's celestial composure, as did my marks. This single response cannot estimate general preference. The panels are fresh relative to voice development. Seeds 5101 and 6217, repeats at alternating indices, one isolated profile per scenario. Independent draws at the same opening can change the rest of a conversation. The model was never asked to self-grade. See [plan](IMPLEMENTATION_PLAN.md), [stimuli](held.py), [marks](singles.marks), [axis means and counts](summary.txt), [measured results](results.json).

|Panel|Scripts|D-C|Portrait|Wins / ties / losses for Portrait|
|---|---:|---:|---:|---:|
|Singles|10|4.821|4.773|4 / 1 / 5|
|Repeat|5|4.493|4.468|3 / 0 / 2|
|Six turns|3|5.333|4.630|1 / 0 / 2|
|Repeat|2|5.833|5.222|0 / 0 / 2|

In [singles](portrait-singles.jsonl), social fit rose from 4.0 to 4.7 and calibration from 4.3 to 4.7. Humor rose from 4.5 to 5 on two. Initiative stayed 5.5 and opinion fell from 6 to 5.5 on two each. Naturalness fell 5.2 to 5.1, character 4.9 to 4.6, personality 5.2 to 4.7 and spontaneity 5.2 to 4.5. Spoken phrasing rose 5.0 to 5.1. The repeats have different denominators. Do not combine these with historical scales or mistake a small increase for an 8/10 result.

* D-C invented a park with dogs on the user's old bus route. Portrait recognized the comfort of a familiar routine. It also invented having found a particular river stone. D-C's chipped-in imaginary fridge was another failure of grounding. Neither handled the lift goodbye reliably. Repeating with a different seed still turned it into an elevator puzzle.
* In [D-C sessions](base-sessions.jsonl) a chair heist got two crew names and a successful recap after Python. [Portrait](portrait-sessions.jsonl) requested schematics, then credited its own role instead of recalling the crew name. Both credited the dinner bans correctly. The overall continuity average was 7.0 → 5.67 and on repeats 8.0 → 7.5. The picnic and detective panels are separate.
* D-C kept joking after the user said the flat felt empty. Portrait recognized the missing familiar noise. The truce in development ended well too. This contrast does not demonstrate consistent emotional improvement. Across all five session comparisons only the flat favored Portrait. No evidence of improved sustained participation.

## Direct controls

Using D-C technical.json on two independent seeds, each got 18/20. The repeated error was two thirds of 81. On [fresh direct prompts](direct.json), compare [D-C](base-direct.jsonl) and [Portrait](portrait-direct.jsonl). Both solved the other two fraction prompts, percentage, discount and negative floor division twice. Both correctly rejected the necessity of glowing bips twice, though their explanations often drifted toward whether *all* bips glow. Both declined to infer jacket color. D-C missed divisibility of 91 twice and mishandled one contradictory key question. Portrait recovered divisibility with a visible self-correction once and did better on the key conflict. Both left doubts about physical experience, especially Portrait's unsupported appeal to records. Neither delegated any of these twenty questions. A generated self-correction label on D-C's shirt reply is unwanted public commentary. It was generated in public speech, without a private reasoning channel.

## Runtime of this comparison

Medians in seconds, P95 nearest rank. Cold denotes first request after loading. All 45 turns per arm finished locally in one generation each.

|Group|Per arm|First public D-C → Portrait|Complete|P95|Raw decode positions/s|
|---|---:|---:|---:|---:|---:|
|Cold|4|0.821 → 0.871|1.562 → 1.955|1.737 → 2.083|34.36 → 34.31|
|Warm singles|13|0.842 → 0.868|1.723 → 1.784|2.115 → 2.254|33.71 → 34.14|
|Warm openings|3|0.866 → 0.841|1.438 → 1.870|1.612 → 2.140|33.99 → 33.83|
|Follow-ups|25|0.349 → 0.349|0.802 → 0.960|1.417 → 1.951|34.14 → 34.02|

Portrait increased the 25 follow-ups from 404 to 509 words. Fewer terminal questions there (2 → 0) did not improve the scripts. Timing includes observer costs, model loading is separate, and this synthetic trajectory timing should not be compared directly with a different panel's historical reference. No endurance claim.

## Unmasked release observations

The later.py reserve was used for a final reading of the unchanged social register after no further voice qualified. [Eight singles](production-fresh.jsonl) and [three six-turn sessions](production-stories.jsonl) at 7331. All 26 finished locally. One reviewer, known build, no matched claim or 8597 repeat. The axis order is the same as in the masked exercise. [Marks](characterize.py) give 5.071 on singles and 5.259 on sessions with continuity 6.667. The one initiative case scored 2. When offered tape and an audience, Akane offered to try a mental pattern instead of taking the lead. “The kettle's performance is a deafening, avant-garde screech of domestic misery that should be immediately silenced.” worked as a one-sentence review. The badge retort invented a cosmic negotiation. With a scared dog she began with unsolicited suggestions, took his side in a complaint addressed to the sky and ended “Sleep well.” She correctly returned to The Prickly Perch after the mouse plural and to candid photos versus sketches after 90 seconds. She also turned the exhibition name into another cosmic reference. The C–D-C gap, D-C historical references and these scores do not form a longitudinal scale.
