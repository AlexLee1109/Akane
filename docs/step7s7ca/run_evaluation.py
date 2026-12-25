"""Sequential native L1 evaluation in a disposable application export.

The driver reuses the established 7S7C Application.reserve/run_turn capture,
authorization checks, cancellation behavior, and sanitized telemetry. It never
opens the personal profile and refuses to replace an evidence ledger.
"""
import argparse
from contextlib import closing
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
OLD_DRIVER = HERE.parent / "step7s7c" / "run.py"
SPEC = importlib.util.spec_from_file_location("step7s7c_native_driver", OLD_DRIVER)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("The established 7S7C native driver is unavailable.")
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def scenarios(suite):
    if suite == "development":
        # 7S7C development cases are historical known regression inputs, not
        # fresh holdout. Use only the primary seed for this screen.
        for key, category, seed, texts in DRIVER.cases("dev"):
            if seed == 320:
                yield key, category, seed, texts, "historical-development"
        return

    source = json.loads((HERE / "fresh-heldout.json").read_text(encoding="utf-8"))
    repeat = set(source["repeat_keys"])
    for row in source["single_turn"]:
        yield row["key"], row["category"], source["primary_seed"], (row["text"],), "fresh-heldout"
    for row in source["multi_turn"]:
        yield row["key"], row["category"], source["primary_seed"], tuple(row["turns"]), "fresh-heldout"
    for row in source["single_turn"]:
        if row["key"] in repeat:
            yield row["key"], row["category"], source["repeat_seed"], (row["text"],), "fresh-repeat"
    for row in source["multi_turn"]:
        if row["key"] in repeat:
            yield row["key"], row["category"], source["repeat_seed"], tuple(row["turns"]), "fresh-repeat"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("baseline", "candidate"))
    parser.add_argument("suite", choices=("development", "heldout"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--start-after", help="Resume at the scenario after a completed key-seed.")
    parser.add_argument("--omit", action="append", default=[], help="Exclude an attempted key-seed without replay.")
    args = parser.parse_args()

    root = Path.cwd()
    assert __debug__ and root.name == "live" and not (root / ".git").exists()
    assert (root / "models").is_symlink() and root != HERE.parents[1]
    guide_path = root / "app/ai/conversation/conversation.md"
    if args.variant == "baseline":
        # This hash is the actual committed phase-start guide at ffca01d.
        current = guide_path.read_bytes()
        assert digest(current) == "3228f76a6d380e993b2df21ac2d3945bb6e2fd7cc9f74f33b4763df37b96cc88"
    else:
        candidate_path = HERE / "candidate-conversation.md"
        current = guide_path.read_bytes()
        assert current == candidate_path.read_bytes(), "Candidate guide differs from its frozen source."

    os.umask(0o077)
    plan = list(scenarios(args.suite))
    all_keys = [f"{key}-{seed}" for key, _, seed, _, _ in plan]
    if args.start_after:
        if args.start_after not in all_keys:
            raise ValueError("The requested restart key is not in this frozen suite.")
        plan = plan[all_keys.index(args.start_after) + 1:]
    if set(args.omit) - set(all_keys):
        raise ValueError("An omitted key is not in this frozen suite.")
    plan = [row for row in plan if f"{row[0]}-{row[2]}" not in set(args.omit)]
    assert plan and len({(key, seed) for key, _, seed, _, _ in plan}) == len(plan)
    data_hash = digest(json.dumps([(k, c, s, t, split) for k, c, s, t, split in plan],
                                  ensure_ascii=False, separators=(",", ":")).encode())
    with TemporaryDirectory() as temp, args.output.open("x", encoding="utf-8") as output:
        DRIVER.out = output
        data = Path(temp).resolve() / "synthetic-profile"
        os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(data.parent / "legacy"))
        DRIVER.emit("plan", variant=args.variant, suite=args.suite,
                    runner_sha256=digest(Path(__file__).read_bytes()),
                    candidate_sha256=digest(current), scenarios_sha256=data_hash,
                    start_after=args.start_after, omitted=sorted(set(args.omit)),
                    scenario_count=len(plan), seed_counts={str(seed): sum(s == seed for _, _, s, _, _ in plan)
                                                           for seed in sorted({s for _, _, s, _, _ in plan})})
        with DRIVER.opened(data) as app:
            for key, category, seed, texts, cohort in plan:
                if app.messages(key):
                    app.reset(key)
                for index, text in enumerate(texts):
                    _, outcome = DRIVER.turn(app, key, f"{cohort}:{category}", seed, index, text, None)
                    if outcome != "completed":
                        DRIVER.emit("unasked", key=key, seed=seed,
                                    indices=list(range(index + 1, len(texts))))
                        break
        DRIVER.emit("complete", scenarios=len(plan))


if __name__ == "__main__":
    main()