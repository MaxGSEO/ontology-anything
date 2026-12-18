#!/usr/bin/env python3
"""Check the README: trilogy first, then what sells the project, within a line budget, every link resolving.

Usage: check_readme_order.py {order|hero|trilogy|first_screen|appeal|numbers|short|nav|nav_width|nav_unbroken|anchors|links}
Exits 0 only when the named checks hold (all of them when none is named).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
text = README.read_text(encoding="utf-8")
lines = text.splitlines()

ORDER = [
    "The Ontology Trilogy",
    "Highlights",
    "Install",
    "Quick start",
    "Use it from your agent",
    "Swap anything",
    "Inputs",
    "Schemas",
    "Outputs",
    "How It Works",
    "Works with the trilogy",
    "Benchmarks",
    "Documentation",
    "Citation",
    "License",
]

# The README may not grow back past this many lines: 1,200 (before OA-252) was too long to read
# and 263 left out what sells the project (OA-265). `appeal` guards the other end.
MAX_LINES = 480

# The guides the README links to; each of them is checked for broken links too.
GUIDES = [
    "docs/inputs.md",
    "docs/schemas.md",
    "docs/output-formats.md",
    "docs/how-it-works.md",
    "docs/extending.md",
    "docs/api.md",
    "docs/agents.md",
    "docs/integrations.md",
    "docs/benchmarks.md",
    "docs/development.md",
]


def slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def h2() -> list[str]:
    return [l[3:].strip() for l in lines if l.startswith("## ")]


def check_order() -> bool:
    got = h2()
    if got != ORDER:
        print(f"[readme-order] sections: {got}\n[readme-order] expected: {ORDER}")
        return False
    return True


def check_hero() -> bool:
    first = next(i for i, l in enumerate(lines) if l.startswith("## "))
    hero = "\n".join(lines[:first])
    if "auto-ontology-mcp" in hero or "auto--ontology--mcp" in hero:
        print("[readme-order] hero (before first section) still promotes auto-ontology-mcp")
        return False
    # The swap table, then the benchmark numbers, both above the badges (OA-267, OA-272).
    marks = ["| 1 · Input | 2 · Algorithm | 3 · Output format |", "| **0** of ", "](#benchmarks)</sub>", "img.shields.io"]
    at = [hero.find(m) for m in marks]
    if -1 in at or at != sorted(at):
        print(f"[readme-order] hero must show, in order: {marks}; found at {at}")
        return False
    return True


def section(title: str) -> str:
    out, inside = [], False
    for l in lines:
        if l.startswith("## "):
            inside = l[3:].strip() == title
            continue
        if inside:
            out.append(l)
    return "\n".join(out)


def check_first_screen() -> bool:
    """Install, quick start and the schema and output formats show how to use it."""
    ok = True
    for title, must in [
        ("Install", ["cargo install"]),
        ("Quick start", ["ontology-anything extract"]),
        ("Schemas", ["LinkML", "Neo4j OGS", "--schema"]),
        ("Outputs", ["Neo4j OGS", "schema.ogs.json", "| `property_graph` |", "| `neo4j_csv` |"]),
    ]:
        body = section(title)
        for m in must:
            if m not in body:
                print(f"[readme-order] section {title!r} does not show {m!r}")
                ok = False
    return ok


def check_short() -> bool:
    if len(lines) > MAX_LINES:
        print(f"[readme-order] README has {len(lines)} lines, the budget is {MAX_LINES}")
        return False
    print(f"[readme-order] README has {len(lines)} lines of {MAX_LINES}")
    return True


def check_nav() -> bool:
    nav = []
    for l in lines:
        if l.startswith("## "):
            break
        nav += re.findall(r"^\[([^\]]+)\]\(#([^)]+)\) ?(?:&nbsp;)?", l)
    anchors = [a for _, a in nav]
    positions = {slug(t): i for i, t in enumerate(ORDER)}
    idx = [positions.get(a, -1) for a in anchors]
    if len(anchors) < 6 or -1 in idx or idx != sorted(idx):
        print(f"[readme-order] nav anchors out of order or unknown: {anchors}")
        return False
    return True


def headings(md: str) -> set[str]:
    out, fence = set(), False
    for l in md.splitlines():
        if l.startswith("```"):
            fence = not fence
        elif not fence and l.startswith("#"):
            out.add(slug(l.lstrip("#").strip()))
    return out


def check_anchors() -> bool:
    known = headings(text)
    bad = [a for a in re.findall(r"\]\(#([^)]+)\)", text) if a not in known]
    if bad:
        print(f"[readme-order] broken in-page links: {bad}")
        return False
    return True


LINK = re.compile(r"\]\(([^)\s]+)\)|(?:src|srcset|href)=\"([^\"]+)\"")


def check_links() -> bool:
    """Every relative link and #anchor in the README and its guides points at something real."""
    bad = []
    for page in [README] + [ROOT / g for g in GUIDES]:
        if not page.exists():
            bad.append(f"{page.relative_to(ROOT)} is missing")
            continue
        body = re.sub(r"`[^`\n]*`", "", page.read_text(encoding="utf-8"))
        for m in LINK.finditer(body):
            target = m.group(1) or m.group(2)
            if re.match(r"^[a-z]+:", target):
                continue
            path, _, anchor = target.partition("#")
            dest = (page.parent / path).resolve() if path else page
            where = f"{page.relative_to(ROOT)} -> {target}"
            if not dest.exists():
                bad.append(f"{where} (no such file)")
            elif anchor and dest.suffix == ".md" and anchor not in headings(dest.read_text(encoding="utf-8")):
                bad.append(f"{where} (no such heading)")
    for b in bad:
        print(f"[readme-order] broken link: {b}")
    return not bad


def check_trilogy() -> bool:
    """The Ontology Trilogy opens the page on purpose: figure and all three projects, before any other section."""
    ok = True
    if h2()[:1] != ["The Ontology Trilogy"] or nav_items()[:1] != ["Trilogy"]:
        print("[readme-order] The Ontology Trilogy must be the first section and the first link of the nav")
        ok = False
    body = section("The Ontology Trilogy")
    for m in ["trilogy-dark.svg", "trilogy-light.svg", "| I | **Ontology Anything**", "| II | [Meta Ontology Lean]", "| III | [Auto Ontology MCP]"]:
        if m not in body:
            print(f"[readme-order] the trilogy section does not show {m!r}")
            ok = False
    return ok


# What each section must still show, so a later trim cannot empty the page again (OA-265).
APPEAL = {
    "Highlights": ["Zero model calls", "Proof before output", "Grounded provenance", "Runs on your machine"],
    "Quick start": ["```mermaid", "--offline", "--base-url", "### Run it as a service"],
    "Use it from your agent": ["Claude Code", "Codex", "Antigravity", "Grok", "Muse"],
    "Inputs": ["Merged cells", "legacy encodings", "Files cut short"],
    "Schemas": ["An Order is placed by one Customer.", "schema_violation"],
    "Outputs": ["--loss-report", "lineage"],
    "How It Works": ["how-dark.svg", "zero model calls", "Evidence check"],
    "Swap anything": ["| **Input** |", "| **Algorithm** |", "| **Output format** |", "--strategy", "--verifier", "--model", "-f turtle"],
    "Works with the trilogy": ["trilogy ingest", "--known-entities", "property_graph"],
    "Benchmarks": ["benchmark-light.svg", "--compare", "Contracts", "rows/s", "Known limits", "held-out"],
}
MIN_HIGHLIGHTS = 8


def check_appeal() -> bool:
    ok = True
    for title, must in APPEAL.items():
        body = section(title)
        for m in must:
            if m not in body:
                print(f"[readme-order] section {title!r} no longer shows {m!r}")
                ok = False
    rows = [l for l in section("Highlights").splitlines() if l.startswith("| **")]
    if len(rows) < MIN_HIGHLIGHTS:
        print(f"[readme-order] Highlights has {len(rows)} rows, fewer than {MIN_HIGHLIGHTS}")
        ok = False
    return ok


def check_numbers() -> bool:
    """Every score, price and speed in the hero, Highlights and Benchmarks is one docs/benchmarks.md reports."""
    source = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    number = r"(?<![\d.,])\d[\d,]*\.?\d*"
    known = set(re.findall(number, source))
    used = re.findall(number, "\n".join(lines[: lines.index("## " + ORDER[0])]).split("img.shields.io")[0] + section("Highlights") + section("Benchmarks"))
    bad = sorted({n for n in used if ("." in n.rstrip(".") or "," in n.rstrip(",")) and n.rstrip(".,") not in {k.rstrip(".,") for k in known}})
    if bad:
        print(f"[readme-order] numbers docs/benchmarks.md does not report: {bad}")
    return not bad


NAV_BUDGET_PX = 720  # 16px Arial; GitHub's README column wraps near 830px


def nav_items() -> list[str]:
    head = lines[: next(i for i, l in enumerate(lines) if l.startswith("## "))]
    return [m for l in head for m in re.findall(r"^\[([^\]]+)\]\(#[^)]+\)", l)]


def check_nav_width() -> bool:
    try:
        from PIL import ImageFont

        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
        measure = font.getlength
    except Exception:  # no Pillow or no Arial: ~8.2px per character at 16px
        measure = lambda s: len(s) * 8.2
    shown = " \u00a0\u00b7\u00a0 ".join(i.replace("&nbsp;", "\u00a0") for i in nav_items())
    width = measure(shown)
    if width > NAV_BUDGET_PX:
        print(f"[readme-order] nav is {width:.0f}px wide, budget {NAV_BUDGET_PX}px; it will wrap on GitHub")
        return False
    print(f"[readme-order] nav width {width:.0f}px of {NAV_BUDGET_PX}px")
    return True


def check_nav_unbroken() -> bool:
    split = [i for i in nav_items() if " " in i]
    if split:
        print(f"[readme-order] nav labels can break mid-label, join words with &nbsp;: {split}")
        return False
    return True


CHECKS = {
    "order": check_order,
    "hero": check_hero,
    "trilogy": check_trilogy,
    "first_screen": check_first_screen,
    "appeal": check_appeal,
    "numbers": check_numbers,
    "short": check_short,
    "nav": check_nav,
    "nav_width": check_nav_width,
    "nav_unbroken": check_nav_unbroken,
    "anchors": check_anchors,
    "links": check_links,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CHECKS)
    ok = all([CHECKS[n]() for n in names])
    print(f"[readme-order] {' '.join(names)}: {'ok' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
