# Neo4j OGS fixtures

- `schema-3.0.0.json`: the JSON Schema of the Neo4j Ontology Graph Specification 3.0.0,
  copied unchanged from <https://neo4j.com/docs/ontology-graph-spec/3.0.0/schema.json>
  ([neo4j/ontology-graph-spec](https://github.com/neo4j/ontology-graph-spec), Apache-2.0).
  `tests/neo4j_ogs.rs` checks every model this engine writes against it.
- `prov-o.neo4j.yaml`: W3C PROV-O as ohi LinkML writes it in OGS 1.1.0, copied unchanged
  from [NeverBlink-OSS/ohi](https://github.com/NeverBlink-OSS/ohi) (Apache-2.0),
  `model/converter/examples/prov-o.neo4j.yaml`.
