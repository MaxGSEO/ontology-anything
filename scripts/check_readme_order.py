#!/usr/bin/env python3
"""Check the README: short, core usage first, every link resolves, and nothing lost to docs/.

Usage: check_readme_order.py {order|hero|first_screen|short|nav|nav_width|nav_unbroken|anchors|links|content}
Exits 0 only when the named checks hold (all of them when none is named).
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
text = README.read_text(encoding="utf-8")
lines = text.splitlines()

ORDER = [
    "Install",
    "Quick start",
    "Inputs",
    "Schemas",
    "Outputs",
    "How it works",
    "Use it from your agent",
    "Benchmarks",
    "Documentation",
    "The Ontology Trilogy",
    "Citation",
    "License",
]

# The README may not grow back past this many lines; it was 1,200 before OA-252.
MAX_LINES = 300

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
    """What it is, install, quick start and the input and output formats come first."""
    ok = True
    if h2()[:5] != ORDER[:5]:
        print(f"[readme-order] the first sections must be {ORDER[:5]}, got {h2()[:5]}")
        ok = False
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


# The README before OA-252 moved its details into docs/. Every line of it must still be in the
# README or a page under docs/, except the ones below, each with the reason it went.
BASE = "2d96c96a"
REMOVED = {
    "|   |   |": "header of the Highlights table, which repeated the sections below it",
    "| **One endpoint for documents and media** |": "repeats the input table (docs/inputs.md); its magic-byte sentence opens docs/inputs.md",
    "| **Schema-first** |": "moved as the 'Schema modes' paragraph of docs/schemas.md",
    "| **Grounded provenance** |": "repeats the provenance paragraph of docs/inputs.md",
    "| **Proof before output** |": "repeats docs/inputs.md and docs/how-it-works.md",
    "| **Accurate on public data, cold** |": "repeats docs/benchmarks.md; the README Benchmarks section sums it up",
    "| **Built for bursts** |": "moved as the 'Built for bursts' section of docs/api.md",
    "| **Swap the algorithm** |": "repeats 'Swap Anything' in docs/extending.md",
    "| **Swap the evidence check** |": "repeats 'Swap Anything' in docs/extending.md",
    "| **Swap the output format** |": "repeats 'Swap Anything' in docs/extending.md and the README Outputs table",
    "| **No model lock-in** |": "moved as the 'Models' section of docs/api.md",
    "<sub>If this saves you a pipeline, a star helps others find it.</sub>": "promotional",
    "## Highlights": "heading of the removed Highlights table",
    "## Supported inputs": "renamed: README 'Inputs', docs/inputs.md",
    "## API": "renamed: docs/api.md 'Server, API and configuration'",
    "## Extend It": "renamed: docs/extending.md 'Swap and extend'",
    "The tuned regimes below were calibrated": "reworded in docs/schemas.md: the regimes are now on docs/how-it-works.md, not below",
    "Calls go to the model you ask for": "reworded in docs/schemas.md: the fixed backbone is now on docs/how-it-works.md, not below",
}


def norm(line: str) -> str:
    """A line as read: no link targets, HTML tags, heading marks, bold or extra spaces."""
    s = re.sub(r"\]\([^)]*\)", "]", line)
    s = re.sub(r"</?code>", "`", s)
    s = re.sub(r"<a [^>]*>([^<]*)</a>", r"[\1]", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"^#+ ", "", s.strip())
    s = s.replace("**", "")
    return " ".join(s.split()).casefold()


def check_content() -> bool:
    old = subprocess.run(
        ["git", "show", f"{BASE}:README.md"], capture_output=True, text=True, cwd=ROOT, check=True
    ).stdout.splitlines()
    start = next(i for i, l in enumerate(old) if l.startswith("## "))
    have = {norm(l) for l in lines}
    for page in sorted((ROOT / "docs").rglob("*.md")):
        have |= {norm(l) for l in page.read_text(encoding="utf-8").splitlines()}
    missing = [
        l
        for l in old[start:]
        if norm(l) and norm(l) not in have and not any(l.startswith(k) for k in REMOVED)
    ]
    if missing:
        for l in missing[:20]:
            print(f"[readme-order] lost in the move: {l[:120]}")
        return False
    return True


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
    "first_screen": check_first_screen,
    "short": check_short,
    "nav": check_nav,
    "nav_width": check_nav_width,
    "nav_unbroken": check_nav_unbroken,
    "anchors": check_anchors,
    "links": check_links,
    "content": check_content,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CHECKS)
    ok = all([CHECKS[n]() for n in names])
    print(f"[readme-order] {' '.join(names)}: {'ok' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
