#!/usr/bin/env python3
"""Check that the README's Citation BibTeX says what CITATION.cff says.

Usage: uvx cffconvert -f bibtex -i CITATION.cff | python3 scripts/check_citation.py
       python3 scripts/check_citation.py
The BibTeX on stdin comes from cffconvert, an independent reader of CITATION.cff. With nothing
on stdin, the script reads the same four fields from CITATION.cff itself.
"""
import re
import sys
from pathlib import Path

FIELDS = ("author", "title", "year", "url")
FIELD = re.compile(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", re.M)


def fields(bibtex):
    return dict(FIELD.findall(bibtex))


def cff_fields(cff):
    """author, title, year and url of CITATION.cff, written the way cffconvert writes BibTeX."""

    def top(key):
        m = re.search(rf'^{key}:\s*"?([^"\n]*?)"?\s*$', cff, re.M)
        return m.group(1) if m else None

    family = re.search(r"^\s*-\s*family-names:\s*(.+?)\s*$", cff, re.M)
    given = re.search(r"^\s*given-names:\s*(.+?)\s*$", cff, re.M)
    out = {"title": top("title"), "url": top("url")}
    if family and given:
        out["author"] = f"{family.group(1)}, {given.group(1)}"
    date = top("date-released")
    if date:
        out["year"] = date[:4]
    return {k: v for k, v in out.items() if v}


def piped_bibtex(wait_secs=20):
    """cffconvert's BibTeX when one is piped in; "" for a terminal, /dev/null, or an open stdin
    nothing writes to (a CI runner or an agent shell), so the script never hangs."""
    if sys.stdin is None or sys.stdin.isatty():
        return ""
    import select

    try:
        ready, _, _ = select.select([sys.stdin], [], [], wait_secs)
    except (OSError, ValueError):
        return sys.stdin.read()
    return sys.stdin.read() if ready else ""


def readme_bibtex(readme):
    parts = readme.split("\n## Citation\n", 1)
    if len(parts) < 2:
        sys.exit("README.md has no '## Citation' section")
    section = parts[1].split("\n## ", 1)[0]
    block = re.search(r"```bibtex\n(.*?)```", section, re.S)
    if not block:
        sys.exit("README.md Citation section has no bibtex block")
    return block.group(1)


def main():
    root = Path(__file__).resolve().parent.parent
    readme = fields(readme_bibtex((root / "README.md").read_text(encoding="utf-8")))
    piped = piped_bibtex()
    if piped.strip():
        cff = fields(piped)
    else:
        cff = cff_fields((root / "CITATION.cff").read_text(encoding="utf-8"))
    bad = [k for k in FIELDS if not readme.get(k) or readme.get(k) != cff.get(k)]
    for k in FIELDS:
        print(f"{k}: README={readme.get(k)!r} CITATION.cff={cff.get(k)!r}")
    if bad:
        sys.exit("mismatch: " + ", ".join(bad))
    print("citation: README BibTeX matches CITATION.cff")


if __name__ == "__main__":
    main()
