# Benchmarks

[← README](../README.md)

> [!NOTE]
> We're still improving the extraction algorithms, and we update the scores below whenever a release moves them, so expect them to keep going up. Full results and methodology are in [docs/benchmark-results.md](benchmark-results.md).

## Public Benchmarks (Re-DocRED · KLUE-NER · CrossRE · RED-FM)

To test generalization on real-world prose nobody here authored, we score every strategy on **200 human-annotated documents from four established public benchmarks across seven languages**: the first 60 English Wikipedia documents of the [Re-DocRED](https://github.com/tonytan48/Re-DocRED) test set (666 entities, 641 relations), 200 Korean sentences from [KLUE-NER](https://github.com/KLUE-benchmark/KLUE) dev, five per document (331 entities), 250 English Wikipedia sentences from [CrossRE](https://github.com/mainlp/CrossRE) test across politics, natural science, music, literature and AI, five per document (790 entities, 145 relations), and 50 multilingual Wikipedia paragraphs from [RED-FM](https://huggingface.co/datasets/Babelscape/REDFM) test across German, Spanish, French, Italian and Chinese (155 entities, 36 relations). Documents are taken in file order, never cherry-picked. Real OpenRouter responses are recorded once into `datasets/open/cassettes` and replayed offline.

| Strategy | Re-DocRED Ent F1 | Re-DocRED Rel F1 | KLUE-NER Ent F1 | CrossRE Ent F1 | CrossRE Rel F1 | RED-FM Ent F1 | RED-FM Rel F1 | Relaxed Ent F1 (Re-DocRED / KLUE / CrossRE / RED-FM) | Unsupported facts | AI cost / doc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `map_reduce_v1` (v1) | 0.711 | 0.256 | 0.696 | 0.748 | 0.303 | 0.676 | 0.198 | 0.756 / 0.814 / 0.769 / 0.702 | 10.09% | $0.005990 |
| `grounded_v2` (v2) | 0.695 | 0.241 | 0.553 | 0.685 | 0.214 | 0.550 | 0.143 | 0.752 / 0.691 / 0.735 / 0.572 | **0.00%** | **$0.000177** |
| `grounded_v3` (v3) | 0.697 | 0.240 | 0.553 | 0.685 | 0.214 | 0.550 | 0.143 | 0.754 / 0.691 / 0.735 / 0.572 | **0.00%** | **$0.000177** |
| `grounded_v4` (v4) | 0.865 | 0.507 | 0.771 | 0.780 | 0.329 | 0.670 | 0.250 | 0.877 / 0.847 / 0.810 / 0.705 | 1.15% *(0.00% KO)* | $0.001423 |
| `grounded_v5` (v5) | 0.866 | 0.512 | 0.783 | 0.777 | 0.338 | 0.682 | 0.192 | 0.880 / 0.848 / 0.804 / 0.723 | 0.03% *(0.00% KO)* | $0.002387 |
| `grounded_v6` (v6) | 0.867 | 0.515 | 0.793 | 0.776 | 0.337 | 0.682 | 0.193 | 0.882 / 0.848 / 0.803 / 0.723 | 0.03% *(0.00% KO)* | $0.002387 |
| `grounded_v7` (v7) | 0.867 | 0.544 | 0.811 | 0.776 | 0.303 | 0.682 | 0.174 | 0.882 / 0.848 / 0.803 / 0.723 | 0.03% *(0.00% KO)* | $0.002836 |
| `grounded_v8` (v8) | 0.867 | 0.549 | 0.817 | 0.776 | 0.312 | 0.682 | 0.178 | 0.882 / 0.848 / 0.803 / 0.723 | 0.03% *(0.00% KO)* | $0.002836 |
| `grounded_v9` (v9) | 0.872 | 0.558 | 0.829 | 0.782 | 0.323 | 0.681 | 0.180 | 0.885 / 0.851 / 0.809 / 0.722 | 0.03% *(0.00% KO)* | $0.002836 |
| `grounded_v10` (v10) | 0.874 | 0.559 | 0.829 | 0.782 | 0.326 | 0.681 | 0.182 | 0.885 / 0.851 / 0.809 / 0.722 | 0.03% *(0.00% KO)* | $0.002836 |
| `grounded_v11` (v11) | 0.874 | 0.560 | 0.829 | 0.782 | 0.326 | 0.681 | 0.182 | 0.885 / 0.851 / 0.809 / 0.722 | **0.00%** *(0.00% KO)* | $0.002836 |
| `grounded_v12` (v12) | 0.876 | 0.563 | 0.829 | 0.802 | 0.336 | 0.691 | 0.216 | 0.887 / 0.852 / 0.830 / 0.734 | **0.00%** *(0.00% KO)* | $0.003621 |
| `grounded_v13` (v13) | 0.876 | 0.564 | 0.830 | 0.804 | 0.338 | 0.693 | 0.218 | 0.887 / 0.853 / 0.833 / 0.735 | **0.00%** *(0.00% KO)* | $0.004208 |
| `grounded_v14` (v14) | 0.888 | 0.599 | 0.835 | 0.871 | 0.455 | 0.710 | 0.360 | **0.899** / 0.889 / 0.905 / 0.748 | **0.00%** *(0.00% KO)* | $0.002490 |
| `grounded_v15` (v15) | **0.889** | 0.618 | 0.854 | 0.886 | 0.488 | 0.726 | **0.386** | 0.898 / 0.884 / 0.920 / 0.765 | **0.00%** *(0.00% KO)* | $0.003326 |
| `grounded_v16` (v16) | **0.889** | 0.618 | 0.854 | 0.894 | 0.549 | 0.726 | **0.386** | 0.898 / 0.884 / 0.917 / 0.765 | **0.00%** *(0.00% KO)* | $0.004456 |
| **`grounded_v17` (default)** | **0.889** | **0.620** | **0.880** | **0.895** | **0.586** | **0.736** | **0.386** | 0.898 / **0.910** / **0.923** / **0.775** | **0.00%** *(0.00% KO)* | $0.007389 |

Entity and relation F1 use exact name matching, as the benchmarks do. The relaxed column also accepts a name that contains the gold one or sits inside it (`박씨` for gold `박`). CrossRE and RED-FM labels are mapped onto the same nine-relation schema, and every other label is dropped, so a correct unmapped relation still counts against precision. **`grounded_v17`** keeps the exact same fixed model backbone as `grounded_v14`, `grounded_v15`, and `grounded_v16` (**`google/gemini-3-flash-preview`** + **TypeSafe `Jev` `typesafe/jev-1.14`** via OpenRouter's Decisions API `Choice`, `Noul`, and ordinal `Score`) and upgrades all four prose regimes: (1) **CrossRE (`Independent` EN)** adds Entity-First 2-Stage Contrastive relation extraction + Sentence-Local Jev `Choice`/`Noul`/`Score` fusion (**Rel F1 `0.549` → `0.586`, +3.7pp**; **Ent F1 `0.894` → `0.895`**); (2) **KLUE-NER (`Independent` KO)** adds Korean title/case-particle/parenthetical normalization + Native Korean Few-Shot CoT + Sentence-Local Jev `Choice` Country→Organization reclassification (**Ent F1 `0.854` → `0.880`, +2.7pp**); (3) **RED-FM (`Snippet`)** adds Translate-and-Align (English Gloss) + zero-call multilingual hygiene + English-glossed Jev `Score` fusion (**Ent F1 `0.726` → `0.736`, +1.0pp**; Rel F1 `0.386`); and (4) **Re-DocRED (`Coherent`)** adds 3-View Coherent Consensus + deterministic 3-sentence geographic/nationality closure & pair verification (**Rel F1 `0.618` → `0.620`, +0.3pp**; Ent F1 `0.889`). Against `grounded_v16`, **`grounded_v17` lifts mean F1 from `0.7020` to `0.7131` (+1.10pp) with zero regressions across all 7 metrics and 0 / 2,757 = 0.00% UFR**.

```bash
cargo run --release --bin ontology_bench -- --compare --gold datasets/open/manifest.json --cassettes datasets/open/cassettes --check
```

**What the columns mean.** An *unsupported fact* is an output relation that is not in the gold and whose two names do not appear within three sentences of each other in the source, so nothing in the text could back it. Relation precision is the share of output relations that are in the gold: `0.615` for `grounded_v17` on this test split.

## Held-out check

Every version above was developed while its test scores were visible, so those scores flatter it. `datasets/open-holdout` holds the next 200 documents from the same four source files (Re-DocRED test 60–119, KLUE-NER 70–109, CrossRE and RED-FM test 10–19 per domain or language), built by `scripts/build_open_holdout.py` with the same mapping. No version was tuned or chosen on them. Promotion now uses the 150-document dev split (`datasets/open/dev`), the test split is only reported, and the held-out split checks that the reported numbers generalize.

| Strategy | Re-DocRED Ent / Rel F1 | KLUE-NER Ent F1 | CrossRE Ent / Rel F1 | RED-FM Ent / Rel F1 | Mean F1, held-out | Mean F1, test | Unsupported facts |
|---|---:|---:|---:|---:|---:|---:|---:|
| `grounded_v4` | 0.841 / 0.500 | 0.792 | 0.817 / 0.399 | 0.704 / 0.211 | 0.609 | 0.596 | 1.02% |
| `grounded_v14` | 0.852 / 0.497 | 0.840 | 0.846 / 0.541 | 0.718 / 0.175 | 0.638 | 0.674 | 0.00% |
| `grounded_v16` | 0.852 / 0.523 | 0.864 | 0.865 / 0.543 | 0.718 / 0.156 | 0.646 | 0.702 | 0.00% |
| **`grounded_v17` (default)** | 0.852 / 0.523 | 0.884 | 0.869 / 0.565 | 0.708 / 0.110 | 0.644 | 0.713 | 0.00% (0 / 2,653) |

`grounded_v17`'s relation precision is `0.553` held out against `0.615` on test. Its responses are committed in `datasets/open-holdout/cassettes`, and `cargo test --test field_regressions holdout` replays them and fails on any cassette miss or any count that differs from `datasets/open-holdout/results.json`. The other rows were recorded once with the same fixed models.

**Known limits.**

- The gains from v14 to v17 shrink from 3.9 points of mean F1 on test to 0.6 held out, and `grounded_v17` is not better than `grounded_v16` held out (`0.644` vs `0.646`). On the dev split it would not have passed today's gate either: CrossRE entity F1 `0.889` → `0.888`, every other metric up.
- RED-FM relations stay weak: F1 `0.110` held out (`0.386` on test).
- With a schema of your own (the schema-driven path below), relation F1 is `0.27`–`0.31` against `0.602` on the tuned benchmark schema, and `0.6`–`1.8%` of output facts are unsupported. The `inverted` schema is the weakest and keeps 90.2% of the canonical relation F1, just above the 90% gate. Relations whose two ends sit in different sentences are mostly held rather than guessed.

## Your Schema, Five Domains (self-authored gold)

The public benchmark asks for people, organizations and places. Most users ask for something else, so `datasets/domains` holds five schemas a user in each domain might write, each with six documents (one of them in Korean) and hand-written gold: contracts (`Contract`, `Party`, `Clause`, `PARTY_TO`, `HAS_CLAUSE`, `GOVERNED_BY`, ...), orders and products (`Order`, `Product`, `Supplier`, `Warehouse`, `CONTAINS`, `STOCKED_AT`, ...), research papers (`Paper`, `Author`, `Method`, `Dataset`, `PROPOSES`, `EVALUATED_ON`, ...), medical records (`Patient`, `Clinician`, `Condition`, `Medication`, `DIAGNOSED_WITH`, `PRESCRIBED`, ...) and meeting notes (`Meeting`, `Decision`, `ActionItem`, `ASSIGNED_TO`, `CONCERNS`, ...). The documents and gold are written for this project (Apache-2.0), and `scripts/build_domain_bench.py` rebuilds them. Every run takes the schema-driven path on `google/gemini-3-flash-preview` with the TypeSafe `Jev` check, in `strict` mode. *Before* is the same path as it was before this benchmark existed, frozen in `datasets/domains/baseline.json`.

| Domain | Docs | Gold relations | Ent F1 | Rel F1, before | Rel F1, now | Unsupported facts | Model calls / doc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Contracts | 6 | 86 | 0.904 | 0.533 | **0.835** | 0.00% | 3.3 |
| Orders and products | 6 | 88 | 0.986 | 0.732 | **0.889** | 0.00% | 3.5 |
| Research papers | 6 | 88 | 0.887 | 0.354 | **0.671** | 0.00% | 3.3 |
| Medical records | 6 | 83 | 0.894 | 0.257 | **0.645** | 1.94% | 3.0 |
| Meeting notes | 6 | 89 | 0.881 | 0.667 | **0.759** | 0.00% | 3.3 |
| **Mean** | 30 | 434 | 0.911 | 0.509 | **0.760** | 0.31% (before 2.87%) | |

What moved relation F1: a relation whose quote calls one end by a short form ("the Agreement", "Mr. Marsh", "TideNet" for the paper titled "TideNet: ..."), or names it only in a nearby header or list, is no longer dropped outright; Jev's `Noul` check decides it. Quotes the model ends with a period the source does not have are still found, courtesy titles leave names (`Dr. Naomi Castell` is `Naomi Castell`), and a second look per chunk lists the relations the first reply missed between the entities it found. Relation precision stays between `0.86` and `0.97` per domain. Most of the remaining misses are relations the model never proposes, such as a drug that `TREATS` a condition named two sentences away.

```bash
cargo test --release --test domain_bench   # replays datasets/domains/cassettes, no network
```

### When the schema has a relation backwards

A schema can be wrong in a way the model hides. Given `TAKES (Medication -> Patient)`, a model writes `ticagrelor TAKES Elliot Marsh`: the fact now fits, passes the strict check, and nothing reaches `held`, even when the prompt tells it not to flip anything. `--check-direction` reads the document once more with every relation type's ends hidden, so the model sees only its name and description, and holds each relation that read states against the schema as `schema_violation` (`detail.check: "direction"`, both ends named and typed). The first read's facts are written out unchanged.

On the five domains above, with the two most frequent relation types of each domain swapped (10 relations, 30 documents, `strict`, [`examples/plugins/claude_cli.py`](../examples/plugins/claude_cli.py) on Claude Haiku), a swapped relation counts as caught when at least two `schema_violation` facts of its type are held:

Swapped relation ends caught in `held`: 3/10 before, 10/10 with `--check-direction`

The check doubles the model calls (30 → 60 here), so it is off unless asked for; plain runs make the same calls and write the same output as before. Per-relation counts are in [`docs/direction-bench.json`](direction-bench.json).

```bash
python3 scripts/direction_bench.py --replay --check   # replays datasets/direction/cassettes, no network
```

## Charts on Text Pages and Swapping the Verifier

`datasets/figures` holds four synthetic PDFs, each a page of text with an org chart, a bar chart or a partner map drawn on it, plus a company logo on every page. 9 of the 16 gold entities and 7 of the 10 gold relations appear only in a picture, so reading the text alone caps recall at 7/16 and 3/10. `python3 scripts/build_figure_bench.py` rebuilds the PDFs, the gold and the schema with the Python standard library alone.

One command scores every verifier on both sets, offline when `OPENROUTER_API_KEY` is not set:

```bash
ontology_bench --verifiers        # exact, fuzzy and off on datasets/domains and datasets/figures
ontology_bench --figures          # the figure set alone
```

| Set | Verifier | Ent F1 | Rel F1 | Unsupported facts |
|---|---|---:|---:|---:|
| Five domains (recorded model replies) | `exact` (default) | 0.911 | 0.760 | 0.31% |
| Five domains (recorded model replies) | `fuzzy` | 0.909 | 0.771 | 2.74% |
| Five domains (recorded model replies) | `off` | 0.909 | 0.770 | 2.84% |
| Charts on text pages (recorded model replies) | `exact` (default) | 0.941 | 0.857 | 0.00% |
| Charts on text pages (recorded model replies) | `fuzzy` | 0.941 | 0.909 | 0.00% |
| Charts on text pages (recorded model replies) | `off` | 0.941 | 0.909 | 0.00% |

The `exact` row on the five domains is the published table above, number for number. `fuzzy` and `off` bring back relations whose quote the model reworded; on the five domains they pay for that recall in unsupported facts, while on the four PDFs with charts they recover a reworded quote with 0.00% unsupported facts. Real OpenRouter responses (`google/gemini-3-flash-preview` with the TypeSafe `Jev` check) are recorded in `datasets/figures/cassettes` (re-record with `ontology_bench --figures --live`). [`tests/figure_bench.rs`](../tests/figure_bench.rs) replays both sets offline, checks chart-only fact recall, and verifies the table above against `docs/verifier-bench.json`.

## Seven Ways to Write the Schema (same documents, same gold)

Nobody will hand the engine the benchmark's schema word for word. So we take the same 200 public benchmark documents and extract them under seven schemas that ask for the same three entity types and nine relations, each written differently. Every output is mapped back to the benchmark labels and scored against the same human gold, so the only thing that changes between rows is how the schema is written. All seven take the schema-driven path, the one every non-benchmark schema takes. The first row is the benchmark-tuned regime on the benchmark's own schema, for reference. Scores are pooled over all 200 documents (1,942 gold entities, 822 gold relations).

| Schema | How it is written | Ent F1 | Rel F1 | Unsupported facts | Off-schema facts |
|---|---|---:|---:|---:|---:|
| *reference:* `grounded_v17` tuned | Benchmark schema on the benchmark-tuned regime (reference) | 0.876 | 0.602 | 0.00% | 0 |
| `canonical` | The benchmark schema as is | 0.756 | 0.294 | 0.91% | 0 |
| `renamed` | Every name changed: `Human`, `Institution`, `Place`; `MEMBER_OF`, `BIRTHPLACE`, ... | 0.766 | 0.308 | 0.86% | 0 |
| `korean` | Names, descriptions and synonyms in Korean: `인물`, `조직`, `장소`; `소속`, `출생지`, ... | 0.763 | 0.308 | 1.81% | 0 |
| `snake_case_yaml` | YAML with lowercase snake_case names: `person`, `works_for`, ... | 0.760 | 0.290 | 0.64% | 0 |
| `minimal` | Names only, every description and synonym removed | 0.752 | 0.297 | 1.73% | 0 |
| `extended` | Three distractor types (`CreativeWork`, `Event`, `Product`), four extra relations, an optional `Person.occupation` | 0.786 | 0.285 | 0.98% | 0 |
| `inverted` | Four relations asked the other way round: `CONTAINS`, `EMPLOYS`, `PARENT_OF`, `FOUNDED` | 0.751 | 0.266 | 0.79% | 0 |

Across the seven schemas, entity F1 stays between 0.751 and 0.786 (a 3.5-point spread) and relation F1 between 0.266 and 0.308 (4.3 points). The worst schema keeps 99.3% of the canonical entity F1 and 90.2% of its relation F1 (`inverted`), passing both the 90% relative floor and the absolute quality floors with 0 cassette misses across two consecutive offline replays; not one output fact uses a type or relation endpoint its own schema doesn't define. The gap to the 0.60 relation F1 target (and to the 0.602 tuned reference row) is tracked explicitly: single-pass `v1` recordings miss multi-sentence gold relations that the tuned 4,046-call path captures, so canonical relation F1 is currently 0.294 (precision 0.460, recall 0.217) with UFR reported separately at 0.91%.

```bash
cargo run --release --bin ontology_bench -- --schema-robustness --check --repro-check   # offline replay x2, 0 misses
```

## OntologyBench T1 (data lake → Apache Ossie ontology)

`ontology-anything ossie` turns a masked enterprise data lake (CSV, TSV, JSON, JSONL, Parquet) into the three-layer [Apache Ossie](https://github.com/apache/ossie) + EOB ontology that [OntologyBench](https://arxiv.org/abs/2612.10226v1) T1 asks for, with zero model calls. Every output passes the official Ossie validator and `check_eob.py`, and two runs are byte-identical. Scored by the official 11-metric scorer on 12 units (10 BI-Bench, RelBench `rel-f1`, KramaBench `legal`):

| Objective | S (semantic) | M (mapping) | O (ontology) | BI-Bench | RelBench | KramaBench |
|---:|---:|---:|---:|---:|---:|---:|
| **0.400** | 0.407 | 0.481 | 0.313 | 0.469 | 0.679 | 0.052 |

The comparison with the paper's 12 released builders on the same units, per-metric scores and known limits are in [docs/ontologybench-results.md](ontologybench-results.md).

```bash
ontology-anything ossie eob-lake/relbench/rel-f1 --dataset relbench -o out/   # one unit
scripts/ontologybench/run_t1.sh                                              # rebuild the lake and score every unit
```

## Runtime, Scale & Stress Microbenchmarks (10 Suites)

`cargo run --release --bin ontology_bench -- --check` on Apple M5 Max (offline deterministic provider, `simulated_ai_ms=5ms`), best of 20 runs on 2026-12-18:

| Suite | Result |
|---|---|
| **1 · Multimodal E2E & BLAKE3 Cache** | **100%** warm hit rate (70/70), **0** warm AI calls, **657×** faster on video (`42.70 ms` → `0.065 ms`) |
| **2 · Preprocessing (CPU-only)** | text `0.034 ms` (156 MB/s) · 1080p PNG `33.71 ms` · 3 s WAV `0.013 ms` · 3 s MP4 `37.21 ms` |
| **3 · Entity Resolution & Validation (50 → 5,000)** | 500 entities in **`7.76 ms`** · **5,000 entities** in **`27.74 ms`** (**99.0%** dedup, `0.033 ms` validate, **0** violations) |
| **4 · Concurrency & Backpressure** | 24 concurrent vs. limit 8: **8** OK, **16** `429`, **0** errors · **682.9 req/s** · p95 `34.94 ms` |
| **5 · Deterministic Parsers & Verifier** | CSV **2.57M rows/s** · Markdown **1.40M rows/s** · JSONL **544K rows/s** · YAML **296K rows/s** · Evidence Verifier **2.18M checks/s** |
| **6 · Incremental Chunk Cache & SimHash** | 10-chunk doc (1 chunk edited): 10 → **1** AI call (median **10.3×** faster) · SimHash **231K ops/s** |
| **7 · Multi-Format Serialization (500 ents)** | `property_graph` `0.230 ms` (4,351 ops/s) · `json_ld` `1.079 ms` (927 ops/s) · `auto_ontology_mcp` `0.473 ms` (2,114 ops/s) |
| **8 · Symbolic Fast Path & Injection Filter** | 2,000 EN/KO sentences in `27.38 ms` (**73.1K sents/s**) · **100%** covered · **400** injections blocked |
| **9 · Extended Structured Parsers** | XML **1.40M rows/s** · HTML tables **2.27M rows/s** · TOML **1.61M rows/s** · streaming CSV **7.48M rows/s** |
| **10 · 10,000-Entity Graph & Streaming Heap** | 10,000 entities → 52 merged in `50.73 ms` · 1,000-row CSV peak heap `3,866 KiB` (v2) → **`2,214 KiB`** (v3, **1.75×** smaller) |

Per-modality breakdown, scale tables and methodology, with the numbers of 2026-12-06: [docs/benchmark-results.md](benchmark-results.md) · Sample guide: [docs/benchmark.md](benchmark.md)
