#!/usr/bin/env python3
"""Offline stand-in for a model (protocol 1) that returns the facts of `loss.txt`.

Cleo's WORKS_FOR edge to Acme is superseded, Eve is retracted, Ada's WORKS_FOR edge
carries `valid_from`, and `Acme KNOWS Ada` breaks the schema (KNOWS joins two
people), so a strict run holds it back.
"""
import json
import sys

req = json.load(sys.stdin)
text = req["chunks"][0]["text"]


def ent(i, ty, name, **extra):
    return {"id": i, "type": ty, "properties": {"name": name}, "chunk_id": 0, "evidence": name, **extra}


def rel(ty, s, t, quote, **extra):
    return {"type": ty, "source_id": s, "target_id": t, "chunk_id": 0, "evidence": quote, **extra}


out = {
    "entities": [
        ent("ada", "Person", "Ada"),
        ent("ben", "Person", "Ben"),
        ent("cleo", "Person", "Cleo"),
        ent("dan", "Person", "Dan"),
        ent("eve", "Person", "Eve", status="retracted", retracted_reason="listed by mistake"),
        ent("acme", "Organization", "Acme"),
        ent("initech", "Organization", "Initech"),
    ],
    "relations": [
        rel("HAS_PARENT", "ada", "ben", "Ada is a child of Ben"),
        rel("ANCESTOR_OF", "ben", "ada", "Ben is an ancestor of Ada"),
        rel("HAS_BROTHER", "ben", "dan", "Ben has a brother, Dan"),
        rel("KNOWS", "ada", "cleo", "Ada knows Cleo"),
        rel("WORKS_FOR", "ada", "acme", "Ada has worked for Acme since 2020-01-01",
            properties={"valid_from": "2020-01-01"}),
        rel("WORKS_FOR", "cleo", "acme", "Cleo worked for Acme", status="superseded"),
        rel("WORKS_FOR", "cleo", "initech", "Cleo works for Initech"),
        rel("KNOWS", "acme", "ada", "Acme knows Ada"),
    ],
    "meta": {"model_used": "fixture", "ai_calls": 1},
}
assert all(x["evidence"] in text for x in out["entities"] + out["relations"])
json.dump(out, sys.stdout)
