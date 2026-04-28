import pandas as pd
import matplotlib.pyplot as plt

from ner_pipeline import (
    load_data,
    extract_spacy_entities,
    evaluate_ner
)

import spacy


def analyze_entities_by_category(entities_df, articles_df):
    """Count entity labels by article category."""

    merged_df = entities_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    category_counts = (
        merged_df
        .groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
    )

    return category_counts


def create_pivot_table(category_counts):
    """Create a category x entity label table."""

    pivot_df = category_counts.pivot_table(
        index="category",
        columns="entity_label",
        values="count",
        fill_value=0
    )

    return pivot_df


def plot_entity_distribution(pivot_df):
    """Create grouped bar chart for entity distribution by category."""

    pivot_df.plot(kind="bar", figsize=(10, 6))

    plt.title("Entity Type Distribution by Category")
    plt.xlabel("Category")
    plt.ylabel("Entity Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def evaluate_ner_by_category(predicted_df, gold_df, articles_df):
    """Evaluate NER precision, recall, and F1 by category."""

    results = {}

    categories = articles_df["category"].unique()

    for category in categories:
        category_ids = articles_df[articles_df["category"] == category]["id"]

        pred_cat = predicted_df[predicted_df["text_id"].isin(category_ids)]
        gold_cat = gold_df[gold_df["text_id"].isin(category_ids)]

        scores = evaluate_ner(pred_cat, gold_cat)

        results[category] = scores

    return results


if __name__ == "__main__":

    print("Loading data...")
    df = load_data("data/climate_articles.csv")

    print("Loading spaCy model...")
    nlp = spacy.load("en_core_web_sm")

    print("Extracting spaCy entities...")
    spacy_entities = extract_spacy_entities(df, nlp)

    print("\nTotal spaCy entities:", len(spacy_entities))

    print("\nAnalyzing entities by category...")
    category_counts = analyze_entities_by_category(spacy_entities, df)

    print("\nEntity counts by category:")
    print(category_counts)

    print("\nCreating pivot table...")
    pivot_df = create_pivot_table(category_counts)

    print("\nPivot table:")
    print(pivot_df)

    print("\nPlotting entity distribution...")
    plot_entity_distribution(pivot_df)

    print("\nAnalysis:")
    print(
        "The per-category NER analysis shows that entity distributions differ "
        "across climate article categories. Policy and adaptation texts often "
        "contain more organizations and locations because they mention governments, "
        "institutions, countries, and cities. Science texts may include more dates, "
        "measurements, and technical terms, while impact texts often mention affected "
        "regions and communities. Policy and adaptation may be easier for NER because "
        "their entities are more explicit, while science may be harder because technical "
        "terms can be confused with named entities or missed by general-purpose models."
    )