#!/usr/bin/env python3
"""Draw docs/assets/benchmark-{light,dark}.svg, the chart in the README's Benchmarks section.

Every number comes from docs/open-benchmark.json: the default strategy against the plain
chunk-and-merge baseline (map_reduce_v1). Run it after `ontology_bench --compare --write`.

Usage: render_benchmark_chart.py [--check]   (--check exits 1 when a committed chart is stale)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = "map_reduce_v1"
NAMES = {"redocred": "Re-DocRED", "klue_ner": "KLUE-NER", "crossre": "CrossRE", "redfm": "RED-FM"}
NOTES = {"redocred": "English", "klue_ner": "Korean", "crossre": "English", "redfm": "5 languages"}
THEMES = {
    "light": dict(bg="#FFFFFF", line="#D0D7DE", ink="#1F2328", soft="#59636E", ours="#C2410C", base="#8C959F"),
    "dark": dict(bg="#0D1117", line="#3D444D", ink="#F0F6FC", soft="#9198A1", ours="#E8762D", base="#6E7681"),
}
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
W, H, TOP, STEP, BAR = 1200, 420, 168, 56, 18


def load() -> tuple[dict, dict, str]:
    rows = {r["strategy"]: r for r in json.loads((ROOT / "docs/open-benchmark.json").read_text())["rows"]}
    source = (ROOT / "src/pipeline/mod.rs").read_text(encoding="utf-8")
    default = re.search(r'DEFAULT_STRATEGY: &str = "([^"]+)"', source).group(1)
    return rows[default], rows[BASELINE], default


def unsupported(row: dict) -> tuple[int, int]:
    cats = row["by_category"].values()
    return sum(c["unsupported"] for c in cats), sum(c["output_facts"] for c in cats)


def draw(theme: str) -> str:
    c = THEMES[theme]
    ours, base, default = load()
    out: list[str] = []

    def text(x, y, s, size=15, fill="ink", weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-family="{SANS}" font-size="{size}" fill="{c[fill]}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    def bar(x, y, width, fill):
        # Square at the baseline, rounded at the data end.
        out.append(
            f'<path d="M{x} {y}h{width - 4:.1f}a4 4 0 0 1 4 4v{BAR - 8}a4 4 0 0 1 -4 4h-{width - 4:.1f}z" fill="{c[fill]}"/>'
        )

    def panel(x, title, metric, width):
        text(x, 138, title, 17, "ink", 700)
        cats = [k for k in NAMES if ours["by_category"][k][metric]]
        for i, k in enumerate(cats):
            y = TOP + i * STEP
            text(x, y + 14, NAMES[k], 15, "ink", 600)
            text(x, y + 33, NOTES[k], 13, "soft")
            for j, (row, fill) in enumerate([(ours, "ours"), (base, "base")]):
                f1 = row["by_category"][k][metric]["f1"]
                bar(x + 98, y + j * (BAR + 2), f1 * width, fill)
                text(
                    round(x + 98 + f1 * width + 8, 1), y + j * (BAR + 2) + 14, f"{f1:.3f}", 14,
                    "soft" if j else "ink", 400 if j else 700,
                )
        out.append(
            f'<line x1="{x + 98}" y1="{TOP - 6}" x2="{x + 98}" y2="{TOP + len(cats) * STEP - 10}" stroke="{c["line"]}"/>'
        )

    bad, facts = unsupported(ours)
    bad0, facts0 = unsupported(base)
    docs = sum(v["docs"] for v in ours["by_category"].values())
    text(32, 52, f"{docs} human-annotated public documents, 7 languages", 24, "ink", 700)
    out.append(f'<rect x="32" y="76" width="12" height="12" rx="3" fill="{c["ours"]}"/>')
    text(52, 87, f"Ontology Anything ({default})", 15)
    out.append(f'<rect x="340" y="76" width="12" height="12" rx="3" fill="{c["base"]}"/>')
    text(360, 87, f"Plain chunk-and-merge ({BASELINE})", 15)
    panel(32, "Entity F1", "entities", 280)
    panel(492, "Relation F1", "relations", 280)
    text(924, 138, "Unsupported facts", 17, "ink", 700)
    text(924, 218, f"{bad}", 64, "ink", 700)
    text(924 + 40 * len(str(bad)) + 8, 218, f"of {facts:,}", 20)
    text(924, 246, "Ontology Anything", 15, "soft")
    text(924, 318, f"{bad0}", 40, "soft", 700)
    text(924 + 24 * len(str(bad0)) + 8, 318, f"of {facts0:,} ({100 * bad0 / facts0:.2f}%)", 20, "soft")
    text(924, 346, "Plain chunk-and-merge", 15, "soft")
    text(32, H - 14, "Exact name match, higher is better. Cache off, recorded model answers.", 13, "soft")
    desc = "; ".join(
        f"{NAMES[k]} {label} F1 {ours['by_category'][k][m]['f1']:.3f} against {base['by_category'][k][m]['f1']:.3f}"
        for m, label in (("entities", "entity"), ("relations", "relation"))
        for k in NAMES
        if ours["by_category"][k][m]
    )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{default} against {BASELINE} on public benchmarks</title>',
            f'<desc id="desc">{desc}. Unsupported facts: {bad} of {facts:,} against {bad0} of {facts0:,}.</desc>',
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="20" fill="{c["bg"]}" stroke="{c["line"]}"/>',
            *out,
            "</svg>",
            "",
        ]
    )


def main() -> None:
    stale = []
    for theme in THEMES:
        path = ROOT / f"docs/assets/benchmark-{theme}.svg"
        svg = draw(theme)
        if "--check" not in sys.argv:
            path.write_text(svg, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != svg:
            stale.append(path.name)
    if stale:
        sys.exit(f"stale: {', '.join(stale)}; run scripts/render_benchmark_chart.py")
    print("docs/assets/benchmark-{light,dark}.svg match docs/open-benchmark.json")


if __name__ == "__main__":
    main()
