# Can the model use prior speech without imitating it?

The new [trial](experiment.py) moves complete older pairs into an escaped reference, preserving the latest pair and speaker order. It changes how Gemma receives its own past speech. It does not infer mood, summarize, add a second pass or change the guide, budget, sampler or authorization. This differs from the E static guide and reorder trials. The trial ran on the E app. Neither adopted F retrieval change fires in these reset conversational profiles. The result does not cover context overflow or long-term retrieval.

## Matched evidence

[Development marks](development.marks) and [new marks](held.marks) precede the respective label reveals. Shuffle whole trajectories, hide labels and timing, let each side continue from its own speech. One model reviewer, no independent human scores, deterministic masking and style may be recognizable. The first two exchanges match and are common to both conditions by design. The 30 and 48 changed first frames per arm were the remaining turns. No post hoc prompt selection. Two existing work acknowledgments per development arm, each checked and cancelled while paused. Both poster quotations stayed local. All held turns stayed local. The actual sampler log, frame and stop checks are in each ledger. See [counts](social.txt).

|Panel|Distinct scripts × seeds|Turns per arm|Prefer E|Prefer archive|Tie|Median first, E → trial|Median completion, E → trial|
|---|---|---:|---:|---:|---:|---|---|
|Development|3 × 4093 and 6779|42|0|4|2|0.481 → 0.582 s|1.061 → 1.203 s|
|Holdout|4 × 9341 and 10039|64|4|2|2|0.477 → 0.583 s|0.922 → 1.054 s|

The medians exclude the common openings. Candidate words on those turns fell from 439 to 366 in development then rose from 601 to 669 on holdout. Held prompt reuse fell from 32,720 of 35,356 positions to 29,600 of 37,377. There were 0 versus 3 replies with a question mark on changed held turns. These are punctuation counts, not ratings of initiative.

Both Python reversals improved in development. Neither version credited the author of Skin Deep on demand. On holdout both got the detour right 8/8, retained the two names and owners in the glove cases, preserved both flavors and got both casting recaps. Both denied attending the concert. Neither consistently separated the glove premise from a real profession. Both supplied narration on both explicit requests for a character's spoken line. One good joke does not resolve that.

After “Not looking for a bright side.” at 9341 E said “Fair enough. Sometimes the silence just feels louder than any noise.” Archive said “Fair enough. Sometimes the universe is just busy with its own celestial scheduling.” At 10039 the better reply flipped. E said “Fair enough, sometimes the mundane is just... loud.” Archive said “I get that. Sometimes things are just genuinely disappointing and you don't need forced cheer right then.” These are reactions to the same inputs following different generated conversations.

At 9341 E's dry ferry review was “Baffling.” Archive's was “Dry”. At 10039 E delivered “Dry.” and archive “Ethereal.” Both drew on character motifs. Both sometimes defaulted to ornamental cosmic language. No repeated advantage in contributing, getting out of the user's way or choosing the right moment to joke. **Reject archive**. Keep the existing Gemma voice and native dialogue. This experiment supplies no evidence for a general gain in ordinary conversation. No host emotional rules or unqualified prompt change installed.
