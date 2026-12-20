"""Offline consistency checks at the audited application revision. No native cases."""
import json
from pathlib import Path
import re
import subprocess
import sys

here = Path(__file__).resolve().parent
docs = here.parent
root = docs.parent


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_documents():
    names = "ARCHITECTURE_MAP MEMORY_ACCOUNTING AUDIT_MATRIX UPSTREAM_RESEARCH " \
            "TARGET_ARCHITECTURE PRODUCTION_IMPLEMENTATION_PLAN REVISED_ROADMAP " \
            "NEXT_PHASE_PROMPT VERIFICATION"
    files = [here / f"{name}.md" for name in names.split()]
    files.extend(docs / f"STEP7S8F0_{part}.md" for part in ("RESTART", "PROGRESS", "SYSTEM_AUDIT_HANDOFF"))
    refs = 0
    for file in files:
        body = file.read_text()
        assert body.startswith("# ") and body.count("```") % 2 == 0
        for href in re.findall(r"\]\(([^)]+)\)", body):
            if href.startswith("https://"):
                if href.startswith("https://github.com/") and "/pull/" not in href:
                    assert re.search(r"/[a-f0-9]{40}(/|$)", href), href
                continue
            path, _, fragment = href.partition("#")
            target = (file.parent / path).resolve()
            assert target.is_relative_to(root) and target.is_file(), (file, href)
            if fragment:
                slugs = {re.sub("[^a-z0-9 -]", "", s.lstrip("# ").lower()).replace(" ", "-")
                         for s in target.read_text().splitlines() if s.startswith("#")}
                assert fragment in slugs, (file, href)
            refs += 1
    assert re.findall(r"^(\d+)\. \*\*", files[-1].read_text(), re.M) == [str(i) for i in range(1, 16)]
    roadmap = (here / "REVISED_ROADMAP.md").read_text()
    assert not re.search(r"\b(?:Phase\s+(?:8|9)|7C)\b", roadmap)
    print(f"{len(files)} documents, {refs} local links, pinned GitHub source URL format, 15 handoff answers")


def check_findings():
    report = json.loads((here / "FINDINGS.json").read_text())
    inventory = json.loads((here / "inventory.json").read_text())
    assert report["base"] == inventory["head"] and report["app_tree"] == inventory["app_tree"]
    fields = set(("id classification subsystem source_locations evidence root_cause_or_hypothesis "
                  "physical_memory_impact peak_memory_impact latency_impact concurrency_impact "
                  "reliability_impact user_visible_impact implementation_complexity regression_risk "
                  "confidence recommended_action required_qualification").split())
    findings = report["findings"]
    assert [f["id"] for f in findings] == [f"F{i:02}" for i in range(1, 16)]
    assert {f["classification"] for f in findings} == {
        "Critical blocker", "High-value improvement", "Moderate improvement",
        "Low-value improvement", "Unconfirmed hypothesis", "Not worth pursuing"}
    for finding in findings:
        assert set(finding) == fields and all(finding.values())
        for ref in finding["source_locations"]:
            path, lines = ref.split(":")
            if path.startswith(("app/", "tests/", "docs/")):
                length = len((root / path).read_text().splitlines())
                for block in lines.split(","):
                    ends = list(map(int, block.split("-")))
                    assert 1 <= ends[0] <= ends[-1] <= length, ref
    print("15 complete findings, six classes, local source ranges in bounds")


def check_records():
    for script, args, output in (("resident_replay", [], "resident"),
                                 ("verify_comparison", [], "comparison"),
                                 ("verify_comparison", ["OUT"], "output")):
        actual = subprocess.check_output([sys.executable, "-B", here / (script + ".py"), *args], cwd=root)
        assert actual == (here / (output + ".json")).read_bytes(), output
    snapshots = json.loads((here / "resident.json").read_text())
    decisions = [s for case in snapshots for s in case["samples"]
                 if s["after_ack_stop"] and s["phase"] == "worker_lease"]
    assert [round(s["margin_mib"], 2) for s in decisions] == [246.55, 1010.98, -498.56, -1528.41, 611.02]
    assert sum(s["outcome"] == "snapshot_only" for s in decisions) == 3
    print("Three byte-identical reductions, 3/5 eligible worker snapshots")
    measured = json.loads((here / "comparison.json").read_text())
    measured.update(json.loads((here / "output.json").read_text()))
    assert sum(m["guards"] for m in measured.values()) == 98
    for key in measured:
        data = rows(here / (key + ".jsonl"))
        assert [r["event"] for r in data if r["event"] in
                {"release", "released", "drained", "no_holders", "complete"}] == [
                    "release", "released", "drained", "no_holders", "complete"]
        allocations, = [r["allocations"] for r in data if r["event"] == "construction_end"]
        mapped = [float(re.search(r"([\d.]+) MiB", s)[1]) for s in allocations if "MTL0_Mapped" in s]
        assert len(mapped) == 44 and round(sum(mapped), 2) == 2493.34
        if key == "OUT":
            contract, = [r for r in data if r["event"] == "batch_contract"]
            assert contract["calls"] == 43
    print("98 guards, three ordered releases and terminal markers, 44 Gemma Metal ranges per case")
    stock, lazy = measured["ST"], measured["LZ"]
    assert stock["pages_mib"]["boxes"][1] - lazy["pages_mib"]["boxes"][1] == 1477.46875
    for case, expected in (("step7s8b/measurements", 71.763), ("step7s8e/EM", 62.138)):
        data = rows(docs / (case + ".jsonl"))
        release = next(r["t"] for r in data if r["event"] == "release" and r["arch"] == "gemma4")
        rebuilt = [r["t"] for r in data if r["event"] == "construction_end"][-1]
        assert round(rebuilt - release, 3) == expected
    print("Range delta 1477.46875 MiB, protected service gap bounds 71.763 and 62.138 s")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    check_documents()
    check_findings()
    check_records()
