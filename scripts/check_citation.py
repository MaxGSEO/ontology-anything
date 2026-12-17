#!/usr/bin/env python3
"""Check that the README's Citation BibTeX says what CITATION.cff says.

Usage: uvx cffconvert -f bibtex -i CITATION.cff | python3 scripts/check_citation.py
The BibTeX on stdin comes from cffconvert, an independent reader of CITATION.cff.
"""
import re
import sys
from pathlib import Path

FIELDS = ("author", "title", "year", "url")
FIELD = re.compile(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", re.M)


def fields(bibtex):
    return dict(FIELD.findall(bibtex))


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
    cff = fields(sys.stdin.read())
    bad = [k for k in FIELDS if not readme.get(k) or readme.get(k) != cff.get(k)]
    for k in FIELDS:
        print(f"{k}: README={readme.get(k)!r} CITATION.cff={cff.get(k)!r}")
    if bad:
        sys.exit("mismatch: " + ", ".join(bad))
    print("citation: README BibTeX matches CITATION.cff")


if __name__ == "__main__":
    main()
