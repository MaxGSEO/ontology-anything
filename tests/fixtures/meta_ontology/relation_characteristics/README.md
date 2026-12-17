# Meta Ontology Lean relation-characteristics export

`concepts.json` is the unedited output of [gogoymh/meta-ontology-lean](https://github.com/gogoymh/meta-ontology-lean/tree/d78686c6) at commit `d78686c6` (MOL-116), built with `lake build meta-ontology`:

```sh
mkdir -p kin/ontologies/kin
cp contracts/ontology-anything/relation_characteristics.example.json kin/ontologies/kin/property_graph.json
meta-ontology check --folder kin --out kin-report      # 0 conflicts, 0 constraint violations
meta-ontology export --to ontology-anything --folder kin -o concepts.json
```

The input is MOL's pinned copy of this engine's `property_graph` output for `kin.yaml` (SHA-256 `dc030a20…`, recorded in `derived_from`). Its `ontology_anything_schema` carries every relation characteristic MOL writes back: `symmetric` KNOWS, `transitive` ANCESTOR_OF, `inverse_of` HAS_CHILD/HAS_PARENT, `asymmetric` and `irreflexive` HAS_PARENT, `property_chain` HAS_UNCLE (2 links) and HAS_GREAT_UNCLE (3 links), HAS_PARENT `disjoint_with` HAS_SPOUSE, and the `unique` key Person.name.

`tests/relation_characteristics.rs` loads it through `--schema` with no warning, checks each rule, and extracts with it to `property_graph` to read the same rules back.
