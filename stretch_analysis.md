# Stretch 6A-S1: Custom NER Rules Analysis

## Overview

This stretch task extends the base Lab 6A NER pipeline by adding a custom spaCy `EntityRuler` for climate-related terminology. The goal was to improve recognition of domain-specific climate entities that the base spaCy NER model may miss or classify using generic labels.

The custom patterns were stored separately in `climate_patterns.json` and loaded into `stretch_custom_ner.py`. The script compares three pipelines:

1. Base spaCy NER
2. Custom EntityRuler inserted **before** the built-in NER
3. Custom EntityRuler inserted **after** the built-in NER

The script also saves the extracted entities and evaluation results into CSV files.

---

## Custom EntityRuler Patterns

The custom EntityRuler includes domain-specific climate patterns across multiple custom labels, including:

- `CLIMATE_EVENT`
- `AGREEMENT`
- `REPORT`
- `POLICY`
- `THRESHOLD`

Examples of custom climate entities captured include:

| Entity Text | Custom Label |
|---|---|
| COP28 | CLIMATE_EVENT |
| COP27 | CLIMATE_EVENT |
| Paris Agreement | AGREEMENT |
| Sixth Assessment Report | REPORT |
| climate adaptation strategy | POLICY |
| National Adaptation Plan | POLICY |

These rules were designed to capture specific climate-related terms instead of relying only on the general-purpose spaCy NER model.

---

## Before / After Comparison

### Base spaCy NER

The base spaCy model extracted **1,202 entities**.

Top entity labels included:

| Label | Count |
|---|---:|
| DATE | 256 |
| ORG | 184 |
| GPE | 165 |
| CARDINAL | 138 |
| PERCENT | 103 |
| LOC | 93 |
| QUANTITY | 92 |
| MONEY | 63 |
| PERSON | 36 |
| EVENT | 8 |
| LAW | 5 |

The base model did not produce custom climate-specific labels such as `CLIMATE_EVENT`, `AGREEMENT`, `REPORT`, or `POLICY`.

---

### EntityRuler BEFORE NER

When the EntityRuler was inserted **before** the built-in NER, the pipeline extracted **1,207 entities**.

The custom rules added the following domain-specific labels:

| Custom Label | Count |
|---|---:|
| AGREEMENT | 6 |
| CLIMATE_EVENT | 5 |
| POLICY | 2 |
| REPORT | 1 |

Examples found by the BEFORE pipeline:

| Text ID | Entity Text | Entity Label |
|---:|---|---|
| 1 | Sixth Assessment Report | REPORT |
| 2 | COP28 | CLIMATE_EVENT |
| 5 | Paris Agreement | AGREEMENT |
| 7 | Paris Agreement | AGREEMENT |
| 10 | Paris Agreement | AGREEMENT |
| 10 | COP28 | CLIMATE_EVENT |
| 48 | COP27 | CLIMATE_EVENT |
| 48 | COP28 | CLIMATE_EVENT |
| 68 | climate adaptation strategy | POLICY |
| 69 | National Adaptation Plan | POLICY |
| 71 | Paris Agreement | AGREEMENT |
| 170 | COP28 | CLIMATE_EVENT |
| 170 | Paris Agreement | AGREEMENT |
| 189 | Paris Agreement | AGREEMENT |

This shows that placing the EntityRuler before the built-in NER gave the custom rules priority and allowed climate-specific terms to be labeled more accurately.

---

### EntityRuler AFTER NER

When the EntityRuler was inserted **after** the built-in NER, the pipeline extracted **1,206 entities**.

The custom labels found were fewer:

| Custom Label | Count |
|---|---:|
| CLIMATE_EVENT | 3 |
| POLICY | 1 |

Examples found by the AFTER pipeline:

| Text ID | Entity Text | Entity Label |
|---:|---|---|
| 2 | COP28 | CLIMATE_EVENT |
| 10 | COP28 | CLIMATE_EVENT |
| 48 | COP28 | CLIMATE_EVENT |
| 68 | climate adaptation strategy | POLICY |

The AFTER pipeline captured fewer custom entities because the built-in spaCy NER had already assigned some spans to standard labels before the EntityRuler ran.

---

## Evaluation Delta

Evaluation was conducted only on overlapping standard-label entities from the gold-standard subset:

`ORG`, `GPE`, `DATE`, `LAW`, `MONEY`, `PERSON`, `QUANTITY`, `LOC`, `EVENT`, `WORK_OF_ART`

Custom labels such as `CLIMATE_EVENT`, `AGREEMENT`, `REPORT`, `POLICY`, and `THRESHOLD` were excluded from the quantitative evaluation because they do not appear in the gold-standard labels. These custom labels were assessed qualitatively using the extracted examples.

| Pipeline | Precision | Recall | F1 | Precision Delta vs Base | Recall Delta vs Base | F1 Delta vs Base |
|---|---:|---:|---:|---:|---:|---:|
| Base spaCy NER | 0.049162 | 0.647059 | 0.091381 | 0.000000 | 0.000000 | 0.000000 |
| EntityRuler BEFORE NER | 0.049605 | 0.647059 | 0.092147 | 0.000443 | 0.000000 | 0.000765 |
| EntityRuler AFTER NER | 0.049162 | 0.647059 | 0.091381 | 0.000000 | 0.000000 | 0.000000 |

The BEFORE configuration produced a small improvement in precision and F1, while recall stayed the same. The AFTER configuration produced no measurable change compared with the base spaCy model.

---

## Analysis

The custom EntityRuler changed the entity landscape by adding climate-specific labels that the base spaCy model did not produce. The strongest improvement appeared when the EntityRuler was placed before the built-in NER. In that configuration, the pipeline captured `COP28` and `COP27` as `CLIMATE_EVENT`, `Paris Agreement` as `AGREEMENT`, `Sixth Assessment Report` as `REPORT`, and terms such as `climate adaptation strategy` and `National Adaptation Plan` as `POLICY`. This helped correct cases where climate-specific terms would otherwise be missed or labeled using more generic spaCy labels. For example, the base model treated climate-related terms such as reports and conferences as standard entity types, while the custom rules gave them more meaningful domain-specific labels. However, the quantitative evaluation improved only slightly because the gold-standard file contains only standard labels and does not include the custom climate labels. This means the main benefit of the rules is qualitative and domain-specific rather than fully reflected in the precision, recall, and F1 scores. The AFTER configuration introduced less change because spaCy’s built-in NER had already labeled many spans before the rules were applied, so the custom rules had fewer opportunities to override or improve the output.

---

## Generated Output Files

The stretch script generated the following output files:

- `base_spacy_entities.csv`
- `custom_before_entities.csv`
- `custom_after_entities.csv`
- `custom_climate_entities_before.csv`
- `custom_climate_entities_after.csv`
- `evaluation_delta.csv`

These files provide the extracted entities, before/after comparisons, custom climate entity examples, and evaluation delta results.
