#!/usr/bin/env python3
"""Fails when the open-benchmark table of docs/benchmarks.md (the page the README links for
its benchmarks) drifts from docs/open-benchmark.json or violates SOTA-only bold formatting.

Checks:
1. Each strategy row in `## Public Benchmarks` shows, in order, the seven 3-decimal
   F1 scores recorded in `docs/open-benchmark.json`: Re-DocRED entity F1, Re-DocRED
   relation F1, KLUE-NER entity F1, CrossRE entity F1, CrossRE relation F1, RED-FM
   entity F1, and RED-FM relation F1.
2. Bold (`**...**`) is applied exclusively to the SOTA value(s) (including ties) in
   every metric column:
   - Higher is better: the 7 F1 columns and each of the 4 `Relaxed Ent F1` positions
     (`Re-DocRED`, `KLUE`, `CrossRE`, `RED-FM`).
   - Lower is better: the primary percentage in `Unsupported facts` and `AI cost / doc`.
"""

from __future__ import annotations

from decimal import Decimal
import json
import re
import sys

F1_COLUMNS = [
    "Re-DocRED Ent F1",
    "Re-DocRED Rel F1",
    "KLUE-NER Ent F1",
    "CrossRE Ent F1",
    "CrossRE Rel F1",
    "RED-FM Ent F1",
    "RED-FM Rel F1",
]
RELAXED_SUBCOLUMNS = ["Re-DocRED", "KLUE", "CrossRE", "RED-FM"]
PAGE = "docs/benchmarks.md"


def split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def parse_f1_cell(cell: str) -> tuple[Decimal, bool] | None:
    m = re.fullmatch(r"(?P<open>\*\*)?(?P<val>[01]\.\d{3})(?P<close>\*\*)?", cell)
    if not m or bool(m.group("open")) != bool(m.group("close")):
        return None
    return Decimal(m.group("val")), bool(m.group("open"))


def parse_relaxed_cell(cell: str) -> list[tuple[Decimal, bool]] | None:
    parts = cell.split("**")
    if len(parts) % 2 == 0:
        return None
    items: list[tuple[Decimal, bool]] = []
    for idx, part in enumerate(parts):
        in_bold = idx % 2 == 1
        for num in re.findall(r"\b[01]\.\d{3}\b", part):
            items.append((Decimal(num), in_bold))
    if len(items) != 4:
        return None
    return items


def parse_ufr_cell(cell: str) -> tuple[Decimal, bool] | None:
    m = re.fullmatch(
        r"(?P<open>\*\*)?(?P<val>\d+\.\d+)%(?P<close>\*\*)?(?:\s+\*\([^)]+\)\*)?",
        cell,
    )
    if not m or bool(m.group("open")) != bool(m.group("close")):
        return None
    return Decimal(m.group("val")), bool(m.group("open"))


def parse_cost_cell(cell: str) -> tuple[Decimal, bool] | None:
    m = re.fullmatch(
        r"(?P<open>\*\*)?\$(?P<val>\d+(?:\.\d+)?)(?P<close>\*\*)?",
        cell,
    )
    if not m or bool(m.group("open")) != bool(m.group("close")):
        return None
    return Decimal(m.group("val")), bool(m.group("open"))


def check_sota_bold(
    rows: list[tuple[str, Decimal, bool]],
    col_name: str,
    *,
    higher_is_better: bool,
    fmt: str = "",
) -> list[str]:
    if not rows:
        return []
    best = max(v for _, v, _ in rows) if higher_is_better else min(v for _, v, _ in rows)
    errs: list[str] = []
    for strategy, val, is_bold in rows:
        is_sota = val == best
        val_s = f"{val}{fmt}" if fmt != "$" else f"${val}"
        best_s = f"{best}{fmt}" if fmt != "$" else f"${best}"
        if is_sota and not is_bold:
            errs.append(
                f"{strategy}: column '{col_name}' has SOTA value {val_s} (best={best_s}) but is not bold"
            )
        elif not is_sota and is_bold:
            errs.append(
                f"{strategy}: column '{col_name}' is bold ({val_s}) but is not SOTA (best={best_s})"
            )
    return errs


def validate(readme: str, report: dict) -> list[str]:
    section = readme.split("\n## Public Benchmarks", 1)
    if len(section) < 2:
        return [f"{PAGE} has no '## Public Benchmarks' section"]
    section = section[1].split("\n## ", 1)[0]

    problems: list[str] = []

    # 1. Verify the 7 F1 scores match docs/open-benchmark.json for every recorded strategy.
    for row in report["rows"]:
        s = row["strategy"]
        line = next(
            (l for l in section.splitlines() if l.startswith("|") and f"`{s}`" in l),
            None,
        )
        if line is None:
            problems.append(f"no {PAGE} row for {s}")
            continue
        doc = row["by_category"]["redocred"]
        ko = row["by_category"]["klue_ner"]
        cross = row["by_category"]["crossre"]
        redfm = row["by_category"]["redfm"]
        want = [
            doc["entities"]["f1"],
            doc["relations"]["f1"],
            ko["entities"]["f1"],
            cross["entities"]["f1"],
            cross["relations"]["f1"],
            redfm["entities"]["f1"],
            redfm["relations"]["f1"],
        ]
        got = [float(x) for x in re.findall(r"\b[01]\.\d{3}\b", line)][:7]
        want = [float(f"{w:.3f}") for w in want]
        if got != want:
            problems.append(f"{s}: {PAGE} shows {got}, docs/open-benchmark.json has {want}")

    # 2. Parse all strategy rows from the Public Benchmarks markdown table and verify SOTA bold.
    table_lines = [l for l in section.splitlines() if l.lstrip().startswith("|")]
    data_rows: list[tuple[str, list[str]]] = []
    for idx, line in enumerate(table_lines):
        cells = split_row(line)
        if idx == 0 or is_separator_row(cells):
            continue
        if len(cells) != 11:
            problems.append(
                f"unexpected Public Benchmarks table column count ({len(cells)} != 11): {line}"
            )
            continue
        m_strat = re.search(r"`([^`]+)`", cells[0])
        strategy = m_strat.group(1) if m_strat else cells[0]
        data_rows.append((strategy, cells))

    if not data_rows:
        problems.append(f"no strategy rows found in {PAGE} '## Public Benchmarks' table")
        return problems

    # 2a. Seven F1 columns (higher is better).
    for col_offset, col_name in enumerate(F1_COLUMNS):
        parsed: list[tuple[str, Decimal, bool]] = []
        col_ok = True
        for strategy, cells in data_rows:
            cell = cells[1 + col_offset]
            res = parse_f1_cell(cell)
            if res is None:
                problems.append(f"{strategy}: column '{col_name}' has unparseable cell {cell!r}")
                col_ok = False
                continue
            parsed.append((strategy, res[0], res[1]))
        if col_ok:
            problems.extend(check_sota_bold(parsed, col_name, higher_is_better=True))

    # 2b. Relaxed Ent F1 column: 4 sub-positions (higher is better).
    relaxed_by_pos: list[list[tuple[str, Decimal, bool]]] = [[] for _ in range(4)]
    relaxed_ok = True
    for strategy, cells in data_rows:
        cell = cells[8]
        res = parse_relaxed_cell(cell)
        if res is None:
            problems.append(f"{strategy}: column 'Relaxed Ent F1' has unparseable cell {cell!r}")
            relaxed_ok = False
            continue
        for pos in range(4):
            relaxed_by_pos[pos].append((strategy, res[pos][0], res[pos][1]))
    if relaxed_ok:
        for pos, sub_name in enumerate(RELAXED_SUBCOLUMNS):
            problems.extend(
                check_sota_bold(
                    relaxed_by_pos[pos],
                    f"Relaxed Ent F1 ({sub_name})",
                    higher_is_better=True,
                )
            )

    # 2c. Unsupported facts column (lower is better).
    ufr_rows: list[tuple[str, Decimal, bool]] = []
    ufr_ok = True
    for strategy, cells in data_rows:
        cell = cells[9]
        res = parse_ufr_cell(cell)
        if res is None:
            problems.append(f"{strategy}: column 'Unsupported facts' has unparseable cell {cell!r}")
            ufr_ok = False
            continue
        ufr_rows.append((strategy, res[0], res[1]))
    if ufr_ok:
        problems.extend(
            check_sota_bold(ufr_rows, "Unsupported facts", higher_is_better=False, fmt="%")
        )

    # 2d. AI cost / doc column (lower is better).
    cost_rows: list[tuple[str, Decimal, bool]] = []
    cost_ok = True
    for strategy, cells in data_rows:
        cell = cells[10]
        res = parse_cost_cell(cell)
        if res is None:
            problems.append(f"{strategy}: column 'AI cost / doc' has unparseable cell {cell!r}")
            cost_ok = False
            continue
        cost_rows.append((strategy, res[0], res[1]))
    if cost_ok:
        problems.extend(
            check_sota_bold(cost_rows, "AI cost / doc", higher_is_better=False, fmt="$")
        )

    return problems


def main() -> None:
    report = json.load(open("docs/open-benchmark.json", encoding="utf-8"))
    readme = open(PAGE, encoding="utf-8").read()
    problems = validate(readme, report)
    if problems:
        sys.exit("\n".join(problems))
    print(f"{PAGE} public benchmark table matches docs/open-benchmark.json and SOTA bold rules")


if __name__ == "__main__":
    main()
