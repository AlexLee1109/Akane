"""P1. Production concurrency requested, unqualified. Same B request. No paired override."""
from pathlib import Path

source = Path(__file__).with_name('journey.py').read_text()
assert source.count("('Q1',)") == 1
source = source.replace("('Q1',)", "('P1',)")
i = source.index("exec(compile(observer")
source = source[:i] + """
observer = observer.replace("AKANE_NEXT_L2_CONCURRENT='false'", "AKANE_NEXT_L2_CONCURRENT='true'")
observer = observer.replace("not cfg.next_l2_concurrent", "cfg.next_l2_concurrent")
observer = observer.replace("checkpoint('post_worker')", "emit('policy_status', l2=app.runtime_status()['l2'])\\n        checkpoint('post_worker')")
""" + source[i:]
begin = source.index("    if self.architecture=='qwen35' and self.last_metrics")
end = source.index("def application():", begin)
source = source[:begin] + """
    if self.architecture == 'gemma4' and prompt.max_tokens == 384:
        assert not kw['exact_spoken'] and not prompt.reasoning_tokens
        # Private scratch only. Freeze the synthetic public synthesis input, no worker tokens.
        with (root/'public-synthesis.json').open('x') as f:
            json.dump({k:getattr(prompt,k) for k in ('text','tokens','stops','max_tokens','json_schema','raw_grammar')}, f)
        emit('frozen', digest=sha256(prompt.text.encode()).hexdigest(),
             token_digest=sha256(json.dumps(prompt.tokens).encode()).hexdigest())


""" + source[end:]
exec(compile(source,"protected","exec"))
