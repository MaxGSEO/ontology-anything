#!/usr/bin/env python3
"""Check that every code example in the README matches the real CLI and repository.

* each `ontology-anything` command names a real subcommand and only flags its `--help` lists,
  every file it reads exists, and every command that needs no model (`--offline`, `schema`,
  `--strategy` with a script of this repository) runs and exits 0;
* `cargo`, `docker`, `curl` and `python3` commands point at a crate, Dockerfile, file or
  script that exists;
* each YAML block is a schema `ontology-anything schema` reads without an error;
* the sample output under the first command names entities that command really extracts;
* the Mermaid graph, its CSV rows and the `held` fact are what the commands print.

Usage: check_readme_examples.py [path/to/ontology-anything]   (default: target/debug, built if missing)
Exits 0 only when every example holds.
"""
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
REPO = re.search(r'^repository = "([^"]+)"', (ROOT / "Cargo.toml").read_text(encoding="utf-8"), re.M).group(1)
problems: list[str] = []


def fail(msg: str) -> None:
    problems.append(msg)
    print(f"[readme-examples] FAIL {msg}")


def blocks(lang: str) -> list[str]:
    return re.findall(rf"^```{lang}\n(.*?)^```", README, flags=re.S | re.M)


def commands(block: str) -> list[list[str]]:
    out = []
    for cmd in block.replace("\\\n", " ").splitlines():
        words = shlex.split(cmd, comments=True)
        if words:
            out.append(words)
    return out


def binary() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    exe = ROOT / "target" / "debug" / "ontology-anything"
    if not exe.exists():
        subprocess.run(["cargo", "build", "--quiet", "--bin", "ontology-anything"], cwd=ROOT, check=True)
    return exe


BIN = binary()


def run(args: list[str], **kw) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": tempfile.gettempdir()}
    return subprocess.run([str(BIN), *args], cwd=ROOT, capture_output=True, text=True, env=env, **kw)


HELP: dict[str, str] = {}


def help_of(sub: list[str]) -> str:
    key = " ".join(sub)
    if key not in HELP:
        HELP[key] = run([*sub, "--help"]).stdout
    return HELP[key]


SUBCOMMANDS = set(re.findall(r"^  (\w+)\s", help_of([]), flags=re.M))
OUTPUT_FLAGS = {"-o", "--output", "--warnings"}


def looks_like_path(word: str) -> bool:
    return not re.match(r"^[a-z]+://", word) and ("/" in word or re.search(r"\.[a-z0-9]{2,5}$", word) is not None)


def check_ontology_anything(words: list[str]) -> None:
    line = " ".join(words)
    sub = words[1:2]
    if not sub or sub[0] not in SUBCOMMANDS:
        return fail(f"unknown subcommand: {line}")
    if sub[0] == "skill" and len(words) > 2:
        sub = words[1:3]
    help_text = help_of(sub)
    args, out_paths = [], []
    skip = False
    for i, w in enumerate(words[1 + len(sub):], start=1 + len(sub)):
        if skip:
            skip = False
            continue
        if w.startswith("-") and w != "-":
            flag = w.split("=")[0]
            if not re.search(rf"(^|[\s,]){re.escape(flag)}([\s,=<\[]|$)", help_text, flags=re.M):
                fail(f"`{flag}` is not a flag of `ontology-anything {' '.join(sub)}`: {line}")
            if flag in OUTPUT_FLAGS:
                out_paths += words[i + 1 : i + 2]
                skip = True
            continue
        args.append(w)
        if looks_like_path(w) and not (ROOT / w).exists():
            if words[i - 1] not in OUTPUT_FLAGS | {"--model"} and not w.startswith("http"):
                fail(f"{w} does not exist: {line}")
    own_script = "--strategy" in words and (ROOT / words[words.index("--strategy") + 1]).is_file()
    if "--offline" in words or own_script or sub[0] == "schema":
        with tempfile.TemporaryDirectory() as tmp:
            argv = [w if w not in out_paths else str(Path(tmp) / Path(w).name) for w in words[1:]]
            r = run(argv, timeout=300)
            if r.returncode != 0:
                fail(f"exit {r.returncode}: {line}\n{r.stderr[-400:]}")
            else:
                print(f"[readme-examples] ran: {line}")


def check_other(words: list[str]) -> None:
    line = " ".join(words)
    tool = words[0]
    if tool == "export":
        return
    if tool == "cargo" and words[1] == "install":
        if words[words.index("--git") + 1] != REPO:
            fail(f"cargo install points at another repository: {line}")
        crate = [w for w in words[2:] if not w.startswith("-") and w != REPO]
        for c in crate:
            if not (ROOT / "crates" / c / "Cargo.toml").exists():
                fail(f"no crate {c}: {line}")
        return
    if tool == "cargo" and words[1] == "run":
        # The gate runs this one (scripts/check_ci.sh), so it only has to be the same command.
        gate = (ROOT / "scripts" / "check_ci.sh").read_text(encoding="utf-8").replace(" --locked", "")
        if f"run {line}\n" not in gate:
            fail(f"scripts/check_ci.sh does not run this command, so it can break unnoticed: {line}")
        return
    if tool == "docker":
        if words[1] == "build" and not (ROOT / words[-1] / "Dockerfile").exists():
            fail(f"no Dockerfile: {line}")
        if words[1] == "run" and words[-1] not in README:
            fail(f"docker run names an image no build makes: {line}")
        return
    if tool == "curl":
        for w in words:
            m = re.match(r"file=@([^;]+)", w)
            if m and not (ROOT / m.group(1)).exists():
                fail(f"{m.group(1)} does not exist: {line}")
            if w.startswith("options="):
                try:
                    json.loads(w[len("options="):])
                except ValueError as e:
                    fail(f"options is not JSON ({e}): {line}")
        if not re.search(r"localhost:8080/v1/ontology/extract", line):
            fail(f"curl calls an endpoint the server does not serve: {line}")
        return
    if tool == "auto-ontology-mcp":
        # The sibling project's CLI: `trilogy ingest` loads a file an earlier command here wrote.
        if words[1:3] != ["trilogy", "ingest"] or not re.search(rf"-f auto_ontology_mcp .*-o {re.escape(words[-1])}\b", README):
            fail(f"no README command writes the file this loads: {line}")
        return
    if tool == "python3" and not (ROOT / words[1]).exists():
        return fail(f"no script {words[1]}: {line}")
    if tool == "python3":
        return
    fail(f"unchecked command, teach check_readme_examples.py about it: {line}")


def check_commands() -> None:
    for block in blocks("bash"):
        for words in commands(block):
            if words[0] == "ontology-anything":
                check_ontology_anything(words)
            else:
                check_other(words)


def check_yaml() -> None:
    for i, block in enumerate(blocks("yaml")):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(block)
        r = run(["schema", f.name])
        Path(f.name).unlink()
        if r.returncode != 0:
            fail(f"YAML example {i + 1} is not a schema the engine reads:\n{r.stderr[-400:]}")
        else:
            print(f"[readme-examples] YAML example {i + 1} reads as a schema")


def check_sample_output() -> None:
    sample = blocks("text")[0]
    r = run(["extract", "examples/mixed/", "--offline"])
    seen = set()
    for l in r.stdout.splitlines():
        for e in json.loads(l)["ontology"]["entities"]:
            seen.add((e["properties"].get("name"), e["type"]))
    for name, kind in re.findall(r"\(([^()]+):(\w+)\)", sample):
        if (name, kind) not in seen:
            fail(f"sample output shows ({name}:{kind}), which `extract examples/mixed/ --offline` does not give")
    for rel in re.findall(r"──(\w+)──▶", sample):
        if f'"type":"{rel}"' not in r.stdout.replace(" ", ""):
            fail(f"sample output shows relation {rel}, which the command does not give")


def check_mermaid() -> None:
    """The drawn graph and the rows above it are examples/team.csv and what the command prints for it."""
    if blocks("csv") != [(ROOT / "examples" / "team.csv").read_text(encoding="utf-8")]:
        fail("the CSV block is not examples/team.csv")
    out = run(["extract", "examples/team.csv", "--offline", "-f", "mermaid"]).stdout
    want = [l for l in out.splitlines() if l.strip() and not l.startswith("%%")]
    if [b.splitlines() for b in blocks("mermaid")] != [want]:
        fail("the Mermaid graph is not what `extract examples/team.csv --offline -f mermaid` prints")


def check_held() -> None:
    """The held fact under Schemas is one the strict inventory run really holds."""
    shown = [json.loads(b) for b in blocks("json")]
    r = run(["extract", "examples/inventory.csv", "--schema", "examples/inventory.schema.yaml", "-m", "strict", "--offline"])
    held = json.loads(r.stdout)["held"]

    def within(a, b) -> bool:
        return all(k in b and within(v, b[k]) for k, v in a.items()) if isinstance(a, dict) else a == b

    for s in shown:
        if not any(within(s, h) for h in held):
            fail(f"the strict inventory run does not hold {s}")


if __name__ == "__main__":
    check_commands()
    check_mermaid()
    check_held()
    check_yaml()
    check_sample_output()
    print(f"[readme-examples] {'ok' if not problems else f'FAIL ({len(problems)})'}")
    sys.exit(1 if problems else 0)
