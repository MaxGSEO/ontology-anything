# Meta Ontology Lean `oa-loss` input (MOL-122)

These three files are unedited copies of `bench/oa-loss/input/` from [gogoymh/meta-ontology-lean](https://github.com/gogoymh/meta-ontology-lean/tree/bb1b0c3f/bench/oa-loss/input) at commit `bb1b0c3f` (MOL-122):

- `loss.schema.yaml`: one schema with every feature the loss report counts. It has entity and relation inheritance, disjoint classes and relations, the five relation characteristics, a temporal qualifier, fact status and a held fact.
- `loss.txt`: the source text.
- `loss_plugin.py`: an offline stand-in for a model that uses the plugin protocol. It returns the facts of `loss.txt`, with `Cleo WORKS_FOR Acme` superseded, Eve retracted and `Acme KNOWS Ada` held back by the strict run.

`meta-ontology oa-loss` (`MetaOntology/Engine/OaLoss.lean`) reads one run of these inputs back in four formats (`property_graph`, `turtle`, `json_ld`, `neo4j_csv`) with its own readers. It then compares what it finds with each format's `--loss-report`. Against Ontology Anything `54bdeea6` it found 27 claims that agreed and 10 that did not:

- Turtle and JSON-LD asserted the superseded `Cleo WORKS_FOR Acme` as a plain triple (edge), yet claimed `fact_status` 2 of 2.
- `neo4j_csv` claimed inheritance 3 of 3 and listed `disjoint_with`, `property_disjoint_with`, `symmetric`, `transitive`, `inverse_of`, `asymmetric` and `property_chain` as preserved. These were held only in `extensions.custom.ontology_anything`, which Neo4j does not read.

`tests/mol_oa_loss.rs` runs the same CLI command as MOL's `bench/oa_loss.py make` on these files, offline with `python3`, and checks that the loss report now agrees.

## License

Copied under the MIT License of meta-ontology-lean:

```
MIT License

Copyright (c) 2026 gogoymh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
