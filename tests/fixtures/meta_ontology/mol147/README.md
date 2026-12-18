# MOL-147 schema export

`concepts.json` is the output of meta-ontology-lean at `41dbd52a8bf430cea812d2c69b0f0fc4ef4898df`. The social property graph declares KNOWS reflexive, both directions of the Person hasSelf restriction, and MENTORS as a subproperty of KNOWS. The editorial Turtle file declares two parents for CRITIQUES. Lean omits both links and counts exactly two `subProp` losses.

To regenerate, set `FIXTURE` to the absolute path of this directory and run these commands in a meta-ontology-lean checkout at the commit above. The export records the relative path and SHA-256 of each input in `derived_from.sources`.

```sh
lake build meta-ontology
.lake/build/bin/meta-ontology export --to ontology-anything --folder "$FIXTURE" -o "$FIXTURE/concepts.json"
```

From the Ontology Anything checkout, run the public CLI round-trip test using the committed export. It requires neither Lean nor network access.

```sh
cargo test --locked --test schema_formats mol147_export_round_trip -- --exact
```
