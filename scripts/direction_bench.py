#!/usr/bin/env python3
"""Direction bench: does a schema with swapped relation ends leave evidence in `held`?

For each of the five `datasets/domains` domains, the two relation types with the most
gold facts (and two different ends) get their `source` and `target` swapped. Every test
document is extracted in strict mode under that schema by `examples/plugins/claude_cli.py`
(Claude CLI), twice: as before (no direction check) and with `--check-direction`. A
swapped relation counts as caught when at least two `schema_violation` facts of its type
are in `held` across the domain's documents. The bench reports the share caught for both
arms, and checks that the check leaves `entities` and `relations` unchanged.

    python3 scripts/direction_bench.py --replay --check   # offline, from the cassettes
    python3 scripts/direction_bench.py --record --write   # asks the model for misses

Replies are kept in `datasets/direction/cassettes`, so `--replay` needs no network.
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOMAINS = os.path.join(ROOT, "datasets", "domains")
CASSETTES = os.path.join(ROOT, "datasets", "direction", "cassettes")
PLUGIN = os.path.join(ROOT, "examples", "plugins", "claude_cli.py")
RESULTS = os.path.join(ROOT, "docs", "direction-bench.json")
README = os.path.join(ROOT, "docs", "benchmarks.md")
SWAPS_PER_DOMAIN = 2
MIN_HELD = 2
MODEL = "haiku"


def swapped_schema(domain):
    schema = json.load(open(os.path.join(DOMAINS, domain, "schema.json")))
    gold = json.load(open(os.path.join(DOMAINS, domain, "test", "gold.json")))["docs"]
    count = collections.Counter(r["type"] for d in gold for r in d["relations"])
    rels = [r for r in schema["relation_types"] if r["source"] != r["target"]]
    rels.sort(key=lambda r: (-count[r["name"]], r["name"]))
    swaps = []
    for r in rels[:SWAPS_PER_DOMAIN]:
        r["source"], r["target"] = r["target"], r["source"]
        swaps.append({"relation": r["name"], "schema": [r["source"], r["target"]], "gold_facts": count[r["name"]]})
    return schema, swaps, gold


def extract(binary, doc, schema_path, check, mode):
    env = dict(os.environ, OA_CASSETTE_DIR=CASSETTES, OA_CASSETTE_MODE=mode, OA_CLAUDE_MODEL=MODEL)
    for k in ("OPENROUTER_API_KEY", "ONTOLOGY_CONFIG", "ONTOLOGY_DEFAULT_STRATEGY", "RUST_LOG"):
        env.pop(k, None)
    cmd = [binary, "extract", doc, "-s", schema_path, "-m", "strict", "--strategy", PLUGIN, "-f", "property_graph"]
    if check:
        cmd.append("--check-direction")
    last = ""
    for _ in range(3 if mode == "record" else 1):
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if p.returncode == 0:
            return json.loads(p.stdout)
        last = p.stderr[-600:]
    raise SystemExit(f"extract failed for {doc}: {last}")


def run(binary, mode):
    tmp = tempfile.mkdtemp(prefix="oa-direction-")
    jobs, meta = [], {}
    for domain in sorted(os.listdir(DOMAINS)):
        if not os.path.isfile(os.path.join(DOMAINS, domain, "schema.json")):
            continue
        schema, swaps, gold = swapped_schema(domain)
        path = os.path.join(tmp, f"{domain}.schema.json")
        json.dump(schema, open(path, "w"))
        meta[domain] = swaps
        for d in gold:
            doc = os.path.join(DOMAINS, domain, "test", d["file"])
            for check in (False, True):
                jobs.append((domain, d["id"], check, doc, path))
    workers = 6 if mode == "record" else 8
    by = {}
    # Before first, so the checked run's first read replays the same recorded replies.
    for check in (False, True):
        arm = [j for j in jobs if j[2] == check]
        with ThreadPoolExecutor(workers) as pool:
            outs = list(pool.map(lambda j: extract(binary, j[3], j[4], j[2], mode), arm))
        by.update({(j[0], j[1], j[2]): o for j, o in zip(arm, outs)})

    report = {"model": f"claude-cli/{MODEL}", "swaps_per_domain": SWAPS_PER_DOMAIN,
              "min_held": MIN_HELD, "domains": [], "arms": {}}
    totals = {"before": [0, 0, 0], "after": [0, 0, 0]}  # caught, swapped, ai_calls
    for domain, swaps in meta.items():
        docs = sorted({k[1] for k in by if k[0] == domain})
        rows = []
        for s in swaps:
            row = dict(s)
            for arm, check in (("before", False), ("after", True)):
                n = sum(1 for doc in docs for h in by[(domain, doc, check)].get("held", [])
                        if h.get("kind") == "relation" and h.get("reason") == "schema_violation"
                        and h.get("type") == s["relation"])
                row[f"held_{arm}"] = n
                totals[arm][0] += n >= MIN_HELD
                totals[arm][1] += 1
            rows.append(row)
        for doc in docs:
            a, b = by[(domain, doc, False)], by[(domain, doc, True)]
            if a["entities"] != b["entities"] or a["relations"] != b["relations"]:
                raise SystemExit(f"{domain}/{doc}: the direction check changed the extracted facts")
            totals["before"][2] += a["meta"].get("ai_calls") or 0
            totals["after"][2] += b["meta"].get("ai_calls") or 0
        report["domains"].append({"id": domain, "docs": len(docs), "swapped": rows})
    for arm, (caught, n, calls) in totals.items():
        report["arms"][arm] = {"caught": caught, "swapped": n, "share": round(caught / n, 3), "ai_calls": calls}
    return report


def readme_line(r):
    b, a = r["arms"]["before"], r["arms"]["after"]
    return (f"Swapped relation ends caught in `held`: {b['caught']}/{b['swapped']} before, "
            f"{a['caught']}/{a['swapped']} with `--check-direction`")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--replay", action="store_true", help="recorded replies only (default)")
    g.add_argument("--record", action="store_true", help="ask the model for replies not recorded yet")
    ap.add_argument("--check", action="store_true", help="fail unless the run matches docs/direction-bench.json and docs/benchmarks.md")
    ap.add_argument("--write", action="store_true", help="write docs/direction-bench.json")
    ap.add_argument("--bin", default=os.path.join(ROOT, "target", "release", "ontology-anything"))
    args = ap.parse_args()
    report = run(args.bin, "record" if args.record else "replay")
    for d in report["domains"]:
        for s in d["swapped"]:
            print(f"{d['id']:<10} {s['relation']:<16} gold {s['gold_facts']:>3}  held before {s['held_before']:>3}  after {s['held_after']:>3}")
    print(readme_line(report))
    print(f"ai_calls: before {report['arms']['before']['ai_calls']}, after {report['arms']['after']['ai_calls']}")
    if args.write:
        with open(RESULTS, "w") as f:
            json.dump(report, f, indent=1)
            f.write("\n")
    if args.check:
        pinned = json.load(open(RESULTS))
        if pinned != report:
            sys.exit(f"{RESULTS} drifts from this run; refresh it with --write")
        if readme_line(report) not in open(README).read():
            sys.exit(f"docs/benchmarks.md does not say: {readme_line(report)}")
        a = report["arms"]
        if a["after"]["share"] <= a["before"]["share"]:
            sys.exit("the direction check catches no more swapped relations than before")
        print("check: ok")


if __name__ == "__main__":
    main()
