# Meta Ontology Lean `not_exported` block

Since MOL-121 ([gogoymh/meta-ontology-lean](https://github.com/gogoymh/meta-ontology-lean/tree/0a611ff7) commit `0a611ff7`, merged in `58d19c73`), `meta-ontology concepts` and `export --to ontology-anything` write a `not_exported` block next to `ontology_anything_schema`. It comes from `oaNotExported` in `MetaOntology/Engine/Concepts.lean` and lists what the export leaves out:

- `carries`: the rule kinds the export writes (`dom`, `rng`, `key`, `irrefl`, `symm`, `trans`, `inv`, `disjProp`, `chain`, `diffInd`).
- `not_carried`: every other rule kind, with how many rules of that kind were left out.
- `written_as_any`: relation types written with a `*` end.
- `without_relation_type`: properties that have rules but no relation type.
- `domain_or_range_only`: `<ontology>:<property>` entries that have a domain or a range, but not both.

MOL's `roundtrip` command reads the OA schema export back through the `property_graph` reader. A loss that this block does not list fails the round trip as a silent loss.

## `concepts.json`

This file is the unedited MOL output for MOL's `bench/patches/workspace` (7 ontologies and one decision file), built with `lake build meta-ontology` at a commit that contains `0a611ff7`:

```sh
meta-ontology concepts bench/patches/workspace -o out   # out/concepts.json
```

Its `not_exported` block lists `not_carried` `{"disj": 2, "maxCard": 2, "sub": 5}`, `without_relation_type` `Team.title` and `Worker.name`, `domain_or_range_only` `api:Team.title` and `api:Worker.name`, and an empty `written_as_any`. `tests/schema_formats.rs` (`not_exported_*`) loads the file through `--schema` and expects one warning for each kind and for each non-empty list. `sub`, `disj` and `maxCard` are kinds an OA schema can hold, so their warnings name the OA key. `tests/property_graph_contract.rs` checks that the block reaches `meta.schema_not_exported` as written and that `contract_version` stays `1.4`.

## `carriable.json`

This file is written by hand in the shape of MOL's export: `attributes` with `is_key`, and `derived_from` left out. MOL's exporter does not write these rules yet, so no MOL build can produce the file. It holds the rule kinds that MOL lists under `not_carried` even though an OA schema has a key for each one:

| MOL kind | OA key in this file |
|---|---|
| `sub` | `Person.subclass_of: Agent` |
| `disj` | `Person.disjoint_with: [Organization]` |
| `subProp` | `HAS_MOTHER` and `HAS_FATHER` `subclass_of: HAS_PARENT` |
| `func` / `maxCard` 1 | `HAS_PARENT.cardinality: many_to_one` |
| `minCard` | `relation_count` on `Person`, `MEMBER_OF`, `min: 1` |
| `enum` | `Person.status.enum_values` |

Its `not_exported` block states no loss: zero counts and empty lists. `tests/schema_formats.rs` (`mol_carriable_*`) loads the file with no warning and runs the validator to show that each rule is enforced: `DISJOINT_TYPE_CONFLICT`, `CARDINALITY_VIOLATION` through the sub-relations, `CONSTRAINT_RELATION_COUNT` and `ENUM_VIOLATION`.
