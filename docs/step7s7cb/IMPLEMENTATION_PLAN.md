# Implementation sequence

1. Reconcile handoffs and reproduce both export failures with default speech. Trace each divergence. Keep corrections independently reviewable. Use an overlay for untracked local test corrections.
2. Audit the actual L1 path, freeze unseen scenarios and thresholds before trials. Verify the recovered app including vocabulary.
3. Test bounded context selection separately from representation. Prove exact source, ownership, correction retention and fit before judging generated text.
4. Use trusted state to compose instructions and measure real prompt differences. Investigate single-pass generation and routing separately. Preserve execution authority.
5. Screen independently on known cases. Freeze only supported mechanisms, evaluate whole held threads and repeats. Check speech, worker, memory, performance and regression gates, then decide adoption and write the handoff.
