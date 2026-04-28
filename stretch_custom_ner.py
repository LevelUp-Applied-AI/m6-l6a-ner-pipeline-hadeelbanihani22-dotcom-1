import json
import pandas as pd
import spacy

from ner_pipeline import load_data, extract_spacy_entities, evaluate_ner


STANDARD_LABELS = {
    "ORG",
    "GPE",
    "DATE",
    "LAW",
    "MONEY",
    "PERSON",
    "QUANTITY",
    "LOC",
    "EVENT",
    "WORK_OF_ART"
}


def load_patterns(filepath="climate_patterns.json"):
    """Load EntityRuler patterns from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as file:
        patterns = json.load(file)

    return patterns


def build_custom_nlp(position="before", patterns_path="climate_patterns.json"):
    """Build spaCy pipeline with EntityRuler before or after the default NER."""

    nlp = spacy.load("en_core_web_sm")

    if position == "before":
        ruler = nlp.add_pipe("entity_ruler", before="ner")
    elif position == "after":
        ruler = nlp.add_pipe("entity_ruler", after="ner")
    else:
        raise ValueError("position must be either 'before' or 'after'")

    patterns = load_patterns(patterns_path)
    ruler.add_patterns(patterns)

    return nlp


def summarize_entities(entities_df, title):
    """Print entity totals and counts by label."""
    print(f"\n{title}")
    print("-" * len(title))
    print(f"Total entities: {len(entities_df)}")

    print("\nEntity counts by label:")
    print(entities_df["entity_label"].value_counts())


def filter_standard_labels(entities_df):
    """Keep only labels that overlap with the gold-standard labels."""
    return entities_df[
        entities_df["entity_label"].isin(STANDARD_LABELS)
    ].copy()


def evaluate_delta(base_entities, before_entities, after_entities, gold_df):
    """Evaluate Base, EntityRuler BEFORE NER, and EntityRuler AFTER NER."""

    base_standard = filter_standard_labels(base_entities)
    before_standard = filter_standard_labels(before_entities)
    after_standard = filter_standard_labels(after_entities)
    gold_standard = filter_standard_labels(gold_df)

    base_metrics = evaluate_ner(base_standard, gold_standard)
    before_metrics = evaluate_ner(before_standard, gold_standard)
    after_metrics = evaluate_ner(after_standard, gold_standard)

    results = pd.DataFrame([
        {
            "pipeline": "Base spaCy NER",
            "precision": base_metrics["precision"],
            "recall": base_metrics["recall"],
            "f1": base_metrics["f1"]
        },
        {
            "pipeline": "EntityRuler BEFORE NER",
            "precision": before_metrics["precision"],
            "recall": before_metrics["recall"],
            "f1": before_metrics["f1"]
        },
        {
            "pipeline": "EntityRuler AFTER NER",
            "precision": after_metrics["precision"],
            "recall": after_metrics["recall"],
            "f1": after_metrics["f1"]
        }
    ])

    results["precision_delta_vs_base"] = results["precision"] - base_metrics["precision"]
    results["recall_delta_vs_base"] = results["recall"] - base_metrics["recall"]
    results["f1_delta_vs_base"] = results["f1"] - base_metrics["f1"]

    return results


if __name__ == "__main__":

    print("Loading data...")
    df = load_data("data/climate_articles.csv")

    print("Loading base spaCy model...")
    base_nlp = spacy.load("en_core_web_sm")

    print("Extracting base spaCy entities...")
    base_entities = extract_spacy_entities(df, base_nlp)
    summarize_entities(base_entities, "Base spaCy NER")

    base_entities.to_csv("base_spacy_entities.csv", index=False)
    print("Saved: base_spacy_entities.csv")

    print("\nBuilding custom EntityRuler BEFORE NER...")
    custom_before_nlp = build_custom_nlp(position="before")

    print("Extracting entities with EntityRuler BEFORE NER...")
    before_entities = extract_spacy_entities(df, custom_before_nlp)
    summarize_entities(before_entities, "Custom EntityRuler BEFORE NER")

    before_entities.to_csv("custom_before_entities.csv", index=False)
    print("Saved: custom_before_entities.csv")

    print("\nBuilding custom EntityRuler AFTER NER...")
    custom_after_nlp = build_custom_nlp(position="after")

    print("Extracting entities with EntityRuler AFTER NER...")
    after_entities = extract_spacy_entities(df, custom_after_nlp)
    summarize_entities(after_entities, "Custom EntityRuler AFTER NER")

    after_entities.to_csv("custom_after_entities.csv", index=False)
    print("Saved: custom_after_entities.csv")

    custom_labels = [
        "CLIMATE_EVENT",
        "AGREEMENT",
        "REPORT",
        "POLICY",
        "THRESHOLD"
    ]

    custom_climate_entities_before = before_entities[
        before_entities["entity_label"].isin(custom_labels)
    ]

    custom_climate_entities_after = after_entities[
        after_entities["entity_label"].isin(custom_labels)
    ]

    print("\nCustom climate entities found BEFORE NER:")
    print(custom_climate_entities_before.head(20))

    custom_climate_entities_before.to_csv(
        "custom_climate_entities_before.csv",
        index=False
    )
    print("Saved: custom_climate_entities_before.csv")

    print("\nCustom climate entities found AFTER NER:")
    print(custom_climate_entities_after.head(20))

    custom_climate_entities_after.to_csv(
        "custom_climate_entities_after.csv",
        index=False
    )
    print("Saved: custom_climate_entities_after.csv")

    print("\nLoading gold standard...")
    gold_df = pd.read_csv("data/gold_entities.csv")

    print("\nEvaluating standard-label entities only...")
    evaluation_results = evaluate_delta(
        base_entities,
        before_entities,
        after_entities,
        gold_df
    )

    print("\nEvaluation delta:")
    print(evaluation_results)

    evaluation_results.to_csv("evaluation_delta.csv", index=False)
    print("Saved: evaluation_delta.csv")

    print("\nStretch custom NER run complete.")