"""Offline D3 verification and reduction. No model access."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from app.ai.inference.resources import MemoryReading, UNIFIED_NATIVE_MEMORY as policy

here = Path(__file__).resolve().parent
M = 2**20


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def arm(case):
    assert case in ("LZ", "ST", "OUT")
    data = rows(here / (case + ".jsonl"))

    def events(label):
        return [x for x in data if x["event"] == label]

    def one(label):
        row, = events(label)
        return row

    assert data[-1]["event"] == "complete" and data[-1]["case"] == case
    assert all(not events(e) for e in ("interrupted","abort","denied","sample_missing"))
    assert one("owner")["arch"] == "gemma4"
    assert one("construct")["file"].startswith("gemma-")
    harness = "output_probe.py" if case == "OUT" else "compare_gemma.py"
    assert one("plan")["harness"] == sha256((here/harness).read_bytes()).hexdigest()
    assert one("no_holders")["python_threads"] == 1
    assert not one("drained")["owners"] and not one("drained")["active"]
    assert len(events("holder")) == 7 and all(x["clear"] for x in events("holder"))
    effective = one("effective")
    assert effective["shape"] == [4096,512,256,6,6] and effective["load"] == 1
    assert effective["lazy"] == (2 if case == "LZ" else 1)
    assert len(effective["selected"]) == int(case == "LZ")
    lines = "\n".join(one("construction_end")["allocations"])
    assert ("enabling prefetch for 'per_layer_token_embd.weight'" in lines) == (case == "LZ")
    assert "offloaded 43/43" in lines
    if case == "OUT":
        assert one("outputs_limit")["rows"] == one("batch_contract")["rows"] == 1
        assert one("batch_contract")["largest"] == 512
        assert "n_outputs_max         = 1" in lines and "n_outputs_max_per_seq = 1" in lines
        assert "102.09 MiB" in lines and "24.53 MiB" in lines
    else:
        assert "284.51 MiB" in lines and "28.52 MiB" in lines
    assert lines.count("MTL0 KV buffer size") == 2
    review = replace(policy, gemma_allocation_bytes=policy.gemma_allocation_bytes+512*M,
                     cold_load_allowance_bytes=policy.cold_load_allowance_bytes+512*M)
    samples = []
    for r in events("guard"):
        *other, pool = r["m"]
        sample = MemoryReading(*other, available_vm_bytes=pool)
        review.check(sample,MemoryReading(**r["baseline"]),**r["options"])
        samples.append(sample)
    assert {"_model","_ctx","check_quiet","inspect"} <= {g["phase"] for g in events("guard")}
    start, end = one("admission"), one("warm_idle")
    first = MemoryReading(**one("first_check")["memory"])
    all_host = samples + [MemoryReading(**r["memory"]) for r in data if "memory" in r
                           and one("first_check")["t"] <= r["t"] <= one("no_holders")["t"]]
    for sample in all_host:
        review.check(sample, first)
    active = [r for r in data if start["t"] <= r["t"] <= one("release")["t"]]
    peak = [max(r[key][i] for r in active for key in ("p","peak") if r.get(key)) for i in (0,1)]
    pages = events("file_pages")
    assert all(r["page_bytes"] == 16384 and r["ple_pages"] == 96769 and
               0 <= r["ple_present"] <= 96769 and r["ple_present"] <= r["present"] <= r["total"] for r in pages)
    prefill = []
    for r in events("stop"):
        assert r["finish_reason"] == "stop"
        count, ms = r["backend_delta"][:2]
        prefill.append(round(1000*count/ms,2) if ms else None)
    assert len(prefill) == len(events("answer")) == len(events("input")) == 5
    assert [r["label"] for r in events("answer")] == ["short","warm","suffix","session","boxes"]
    a = [r["digest"] for r in events("input")]
    assert a == [r["digest"] for r in rows(here.parent/"step7s8c/G0.jsonl") if r["event"]=="input"][:5]
    return dict(guards=len(samples),peak_rss_footprint=peak,constructor=one("construction_end")["seconds"],
                acquire=effective["acquire"],close=one("released")["seconds"],
                cold_to_first=events("answer")[0]["since_acquisition"],
                pool_entry_min_guard_warm=[start["memory"]["available_vm_bytes"]/M,
                   min(s.available_vm_bytes for s in samples)/M,end["memory"]["available_vm_bytes"]/M],
                pressure_max=max(s.pressure for s in all_host),min_pct=min(s.available for s in all_host),
                swap_peak_growth=max(s.swap_mib-first.swap_mib for s in all_host),
                pageouts_growth=max(s.pageout_mib-first.pageout_mib for s in all_host),
                host_vm_delta={k:(end["vm"][k]-v)/64 for k,v in start["vm"].items()},
                pages_mib={r["stage"]:[r["present"]/64,r["ple_present"]/64] for r in pages},
                tokens=[r["tokens"] for r in events("input")],
                evaluated=[r["evaluated"] for r in events("stop")],
                sampled=[r["sampled_tokens"] for r in events("stop")],
                prefill_tps=prefill,decode_tps=[round(r["decode"],2) for r in events("stop")],
                first_delta_s=[round(r["first_delta"],4) for r in events("answer")],
                total_s=[round(r["total_seconds"],4) for r in events("stop")],
                answers=[r["public"] for r in events("answer")])


if __name__ == "__main__":
    import sys
    arms = {c:arm(c) for c in ("LZ","ST")}
    if sys.argv[1:] == ["OUT"]:
        arms["OUT"] = arm("OUT")
    for key in ("answers","tokens","evaluated","sampled"):
        assert all(v[key] == arms["ST"][key] for v in arms.values())
    if "OUT" in arms:
        arms = {"OUT": arms["OUT"]}
    print(json.dumps(arms, indent=2))
