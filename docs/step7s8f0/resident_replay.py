"""Apply the cold incremental entry rule offline to the initial resident L1 window."""
from dataclasses import asdict
import json
from pathlib import Path
from app.ai.inference.resources import MemoryReading, UNIFIED_NATIVE_MEMORY as policy, L2ResourceError

docs = Path(__file__).resolve().parents[1]
cases = ("a/application", "b/measurements", "c/GI", "e/EC", "e/EM")


def reading(r):
    if "m" in r:
        *counts, pool = r["m"]
        return MemoryReading(*counts, available_vm_bytes=pool)
    if r.get("memory"):
        return MemoryReading(**r["memory"])


def probe(name):
    rows = list(map(json.loads, (docs / ("step7s8" + name + ".jsonl")).read_text().splitlines()))
    release = next(i for i,r in enumerate(rows) if r["event"] == "release")
    ack = max(i for i,r in enumerate(rows[:release]) if r["event"] == "stop")
    first = next(i for i,r in enumerate(rows) if r["event"] == "owner")
    assert rows[first]["arch"] == "gemma4"
    assert len([r for r in rows[first:release] if r["event"] == "input"]) == 2
    results = []
    for i in range(first, release):
        r = rows[i]
        m = reading(r)
        if not m:
            continue
        try:
            policy.check(m, m, entry=True, allocation_bytes=policy.qwen_allocation_bytes)
            result = "snapshot_only"
        except L2ResourceError as e:
            result = type(e).__name__
        results.append(dict(line=i+1,t=r["t"],kind=r["event"],phase=r.get("phase"),
                            after_ack_stop=i>ack, margin_mib=(m.available_vm_bytes-policy.qwen_entry_bytes)/2**20,
                            observation=asdict(m), outcome=result))
    return dict(case=name, ack_stop_line=ack+1, release_line=release+1,
                snapshot_passes=sum(r["outcome"]=="snapshot_only" for r in results), samples=results)


if __name__ == "__main__":
    assert asdict(policy) == json.loads((docs/"step7s8b/policy-before.json").read_text())
    print(json.dumps([probe(name) for name in cases], indent=2))
