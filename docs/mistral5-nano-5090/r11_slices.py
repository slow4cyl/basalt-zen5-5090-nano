"""Recompute two exploratory R11 comparisons from the published request records.

Run python3 r11_slices.py [directory] with Python 3.10 or later. The default
directory is beside this file. Only r11-comparison.json and r11-requests.csv
are needed. Neither the exported aggregates nor the separate diagnostic runs
enter these calculations. All rates divide totals, including reasoning tokens.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import median

ORDERS = ("AB", "BA")
BUILDS = ("r10", "r11")
OMIT = {"short-prose1", "short-prose2"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(directory):
    """Check the CSV digest and reconcile every field against the individual JSON rows."""
    report = json.loads((directory / "r11-comparison.json").read_bytes())
    table = (directory / "r11-requests.csv").read_bytes()
    require(sha256(table).hexdigest() == report["requests_sha256"], "CSV digest mismatch")
    records = {}
    for suite, size in (("http", 42), ("sampled", 9)):
        for order in ORDERS:
            for build in BUILDS:
                rows = report["runs"][suite][order][build]["results"]
                require(len(rows) == size, "Incomplete request panel")
                for row in rows:
                    key = suite, order, build, row["name"]
                    require(key not in records, "Duplicate JSON record")
                    records[key] = row
    reader = csv.DictReader(io.StringIO(table.decode("utf-8"), newline=""))
    require(len(reader.fieldnames) == len(set(reader.fieldnames)), "Duplicate CSV column")
    seen = set()
    for item in reader:
        key = (item.pop("suite"), item.pop("order"), item.pop("arm"), item["name"])
        require(key in records and key not in seen, "Unknown or duplicate CSV record")
        seen.add(key)
        row = records[key]
        require(item == {k: "" if v is None else str(v) for k, v in row.items()}, "CSV and JSON differ")
    require(seen == records.keys(), "Missing CSV rows")
    return records


def pairs(records, suite):
    """Match each fixture across both orders, always returning R10 before R11."""
    names = [name for s, order, build, name in records if (s, order, build) == (suite, "AB", "r10")]
    for name in names:
        four = [records[suite, order, build, name] for order in ORDERS for build in BUILDS]
        require(len({(r["request"], r["bytes"], r["streaming"], r["status"]) for r in four}) == 1,
                "Different request or status for " + name)
        if name == "warmup" or not four[0]["streaming"] or four[0]["status"] != 200:
            continue
        for r in four:
            require(r["answer"] and r["finish"] in ("length", "stop"), "Incomplete stream")
            require(bool(r["visible_sha256"]) == (r["first_visible_ms"] is not None), "Visibility mismatch")
            for field in ("predicted_n", "predicted_ms", "wall_ms", "decode_windows"):
                require(isfinite(r[field]) and r[field] > 0, "Invalid " + field)
        for order in ORDERS:
            a, b = (records[suite, order, build, name] for build in BUILDS)
            if suite == "http" and max(a["predicted_n"], b["predicted_n"]) <= 48:
                yield order, a, b
            if suite == "sampled" and name.startswith(("short-chat", "short-prose")):
                yield order, a, b


def totals(rows):
    tokens = sum(r["predicted_n"] for r in rows)
    ms = fsum(r["predicted_ms"] for r in rows)
    windows = sum(r["decode_windows"] for r in rows)
    drafts = sum(r["draft_n"] for r in rows)
    accepted = sum(r["draft_n_accepted"] for r in rows)
    return dict(tokens=tokens, windows=windows, decode_ms=ms, wall_ms=fsum(r["wall_ms"] for r in rows),
                tok_s=tokens * 1000 / ms, tok_window=tokens / windows, ms_window=ms / windows,
                drafts=drafts, accepted=accepted, drafts_window=drafts / windows,
                accepted_pct=100 * accepted / drafts)


def change(a, b):
    return 100 * (b / a - 1)


def show(title, cases, detail=False):
    print("\n" + title)
    for order in (*ORDERS, "pooled"):
        part = [(a, b) for o, a, b in cases if order == "pooled" or order == o]
        a, b = map(totals, zip(*part))
        rate = change(a["tok_s"], b["tok_s"])
        delta = b["wall_ms"] - a["wall_ms"]
        print(f"  {order:6} {len(part):2} pairs   {a['tok_s']:.2f} -> {b['tok_s']:.2f} tok/s ({rate:+.2f}%)"
              f"   wall {a['wall_ms']:.2f} -> {b['wall_ms']:.2f} ms ({delta:+.2f} ms,"
              f" {change(a['wall_ms'], b['wall_ms']):+.2f}%)")
    if detail:
        for key in a:
            if key in ("tok_s", "wall_ms"):
                continue
            digits = 0 if isinstance(a[key], int) else 3
            diff = f"{change(a[key], b[key]):+.2f}%"
            if key == "accepted_pct":
                diff = f"{b[key] - a[key]:+.2f} percentage points"
            print(f"  {key:16} {a[key]:10.{digits}f} -> {b[key]:10.{digits}f} ({diff})")
        for field in ("predicted_ms", "wall_ms"):
            diff = median(y[field] - x[field] for x, y in part)
            print(f"  Median paired change in {field}  {diff:+.2f} ms")
        for build, rows in zip(BUILDS, zip(*part)):
            visible = sum(bool(r["visible_sha256"]) for r in rows)
            capped = sum(r["finish"] == "length" for r in rows)
            print(f"  {build}  {visible} visible, {len(rows)-visible} empty, {capped} capped")


def slower(a, b):
    return b["predicted_n"] * a["predicted_ms"] < a["predicted_n"] * b["predicted_ms"]


def fixtures(cases):
    by_name = {}
    for order, a, b in cases:
        by_name.setdefault(a["name"], []).append((a, b))
    require(all(len(v) == 2 for v in by_name.values()), "Slice membership varies by order")
    return by_name


def main(directory):
    records = load(directory)
    tiny = list(pairs(records, "http"))
    sampled = list(pairs(records, "sampled"))
    require(len(sampled) == 12 and len(tiny) == 62, "Unexpected pair counts")
    print("Exploratory comparisons. R10 (A) -> R11 (B). Order labels give execution order.")
    show("HTTP successes, streamed, excluding warmup, at most 48 generated tokens on both sides", tiny, True)
    group = fixtures(tiny)
    matched = [p for p in tiny if p[1]["answer"] == p[2]["answer"]]
    stable = {name for name, runs in group.items() if len({r["answer"] for pair in runs for r in pair}) == 1}
    visible = sum(bool(a["visible_sha256"]) and a["visible_sha256"] == b["visible_sha256"] for _, a, b in tiny)
    empty = [a["name"] for _, a, b in tiny if not a["visible_sha256"] and not b["visible_sha256"]]
    print(f"  {visible} pairs with matching nonempty visible content, {len(empty)} empty on both sides"
          f" ({', '.join(sorted(set(empty)))})")
    print(f"  {len(matched)} pairs with matching full answers including reasoning")
    print(f"  {len(stable)}/{len(group)} fixtures with one full answer across all four runs")
    print(f"  {sum(slower(a, b) for _, a, b in tiny)} pairs slower,"
          f" {sum(all(slower(*p) for p in runs) for runs in group.values())}/{len(group)} slower in both orders")
    show("HTTP subset with matching full answers within each pair", matched)
    show("HTTP subset with one full answer across all four runs", [p for p in tiny if p[1]["name"] in stable])

    show("Sampled chat and prose, excluding warmup and JSON checks", sampled, True)
    replies = fixtures(sampled)
    distinct = sum(len({r["visible_sha256"] for p in runs for r in p} - {None}) == 4 for runs in replies.values())
    print(f"  {distinct}/{len(replies)} prompts with four distinct visible replies")
    print(f"  {sum(slower(b, a) for _, a, b in sampled)}/{len(sampled)} pairs faster by generation rate")
    show("Sampled chat only", [p for p in sampled if p[1]["name"].startswith("short-chat")])
    show("Sampled prose only", [p for p in sampled if p[1]["name"].startswith("short-prose")])
    show("Sensitivity excluding short-prose1 and short-prose2 in both orders",
         [p for p in sampled if p[1]["name"] not in OMIT])
    print("\nContribution of short-prose1 and short-prose2 in BA to the original pooled change")
    for field in ("predicted_ms", "decode_windows", "draft_n_accepted"):
        all_change = fsum(b[field] - a[field] for _, a, b in sampled)
        subset = fsum(b[field] - a[field] for o, a, b in sampled if o == "BA" and a["name"] in OMIT)
        print(f"  {field:18} {subset:+.1f} of {all_change:+.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().directory)
