import itertools
import math
from collections import Counter, defaultdict

import pandas as pd
import matplotlib.pyplot as plt

from ner_pipeline import load_data, extract_spacy_entities
import spacy


# --------------------------------------------------
# 1. Entity Normalization
# --------------------------------------------------

ENTITY_NORMALIZATION_MAP = {
    "UN": "United Nations",
    "U.N.": "United Nations",
    "United Nations": "United Nations",

    "IPCC": "IPCC",
    "Intergovernmental Panel on Climate Change": "IPCC",

    "UAE": "United Arab Emirates",
    "United Arab Emirates": "United Arab Emirates",

    "US": "United States",
    "U.S.": "United States",
    "USA": "United States",
    "United States": "United States",

    "UK": "United Kingdom",
    "U.K.": "United Kingdom",
    "United Kingdom": "United Kingdom",

    "COP28": "COP28",
    "COP 28": "COP28",
}


def normalize_entity(entity_text):
    """Normalize entity names using a mapping dictionary."""

    entity_text = entity_text.strip()

    if entity_text in ENTITY_NORMALIZATION_MAP:
        return ENTITY_NORMALIZATION_MAP[entity_text]

    return entity_text


def add_normalized_entities(entities_df):
    """Add a normalized_entity column to the entity DataFrame."""

    entities_df = entities_df.copy()

    entities_df["normalized_entity"] = entities_df["entity_text"].apply(
        normalize_entity
    )

    return entities_df


# --------------------------------------------------
# 2. Entity Co-occurrence
# --------------------------------------------------

def compute_entity_cooccurrence(entities_df):
    """Compute entity co-occurrence pairs within the same text.

    Returns:
        DataFrame with columns: entity_1, entity_2, cooccurrence_count
    """

    pair_counts = Counter()

    for text_id, group in entities_df.groupby("text_id"):
        entities = sorted(set(group["normalized_entity"]))

        for entity_1, entity_2 in itertools.combinations(entities, 2):
            pair_counts[(entity_1, entity_2)] += 1

    rows = []

    for (entity_1, entity_2), count in pair_counts.items():
        rows.append({
            "entity_1": entity_1,
            "entity_2": entity_2,
            "cooccurrence_count": count
        })

    edge_df = pd.DataFrame(rows)

    if not edge_df.empty:
        edge_df = edge_df.sort_values(
            "cooccurrence_count",
            ascending=False
        )

    return edge_df


def create_adjacency_matrix(edge_df):
    """Create an adjacency matrix from the co-occurrence edge list."""

    entities = sorted(set(edge_df["entity_1"]) | set(edge_df["entity_2"]))

    matrix = pd.DataFrame(0, index=entities, columns=entities)

    for _, row in edge_df.iterrows():
        entity_1 = row["entity_1"]
        entity_2 = row["entity_2"]
        count = row["cooccurrence_count"]

        matrix.loc[entity_1, entity_2] = count
        matrix.loc[entity_2, entity_1] = count

    return matrix


# --------------------------------------------------
# 3. TF-IDF Style Entity Importance by Category
# --------------------------------------------------

def compute_entity_tfidf_by_category(entities_df, articles_df):
    """Compute TF-IDF-style entity importance by category.

    TF = entity frequency within a category
    IDF = log(total_categories / number of categories containing entity)
    """

    merged_df = entities_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    category_entity_counts = (
        merged_df
        .groupby(["category", "normalized_entity"])
        .size()
        .reset_index(name="tf")
    )

    total_categories = articles_df["category"].nunique()

    entity_category_counts = (
        category_entity_counts
        .groupby("normalized_entity")["category"]
        .nunique()
        .to_dict()
    )

    tfidf_rows = []

    for _, row in category_entity_counts.iterrows():
        category = row["category"]
        entity = row["normalized_entity"]
        tf = row["tf"]

        categories_with_entity = entity_category_counts[entity]

        idf = math.log(total_categories / categories_with_entity)

        tfidf = tf * idf

        tfidf_rows.append({
            "category": category,
            "entity": entity,
            "tf": tf,
            "idf": idf,
            "tfidf": tfidf
        })

    tfidf_df = pd.DataFrame(tfidf_rows)

    tfidf_df = tfidf_df.sort_values(
        ["category", "tfidf"],
        ascending=[True, False]
    )

    return tfidf_df


# --------------------------------------------------
# 4. Network Visualization
# --------------------------------------------------

def plot_top_entity_network(edge_df, top_n=20):
    """Plot a simple network of top entity co-occurrences using matplotlib."""

    top_edges = edge_df.head(top_n)

    if top_edges.empty:
        print("No edges to plot.")
        return

    entities = sorted(set(top_edges["entity_1"]) | set(top_edges["entity_2"]))

    # Put nodes around a circle
    positions = {}
    total_nodes = len(entities)

    for i, entity in enumerate(entities):
        angle = 2 * math.pi * i / total_nodes
        x = math.cos(angle)
        y = math.sin(angle)
        positions[entity] = (x, y)

    plt.figure(figsize=(12, 10))

    # Draw edges
    for _, row in top_edges.iterrows():
        entity_1 = row["entity_1"]
        entity_2 = row["entity_2"]
        weight = row["cooccurrence_count"]

        x1, y1 = positions[entity_1]
        x2, y2 = positions[entity_2]

        plt.plot(
            [x1, x2],
            [y1, y2],
            linewidth=max(1, weight / 2),
            alpha=0.5
        )

    # Draw nodes
    for entity, (x, y) in positions.items():
        plt.scatter(x, y, s=500)
        plt.text(
            x,
            y,
            entity,
            ha="center",
            va="center",
            fontsize=8
        )

    plt.title("Top 20 Entity Co-occurrences Network")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 5. Main Script
# --------------------------------------------------

if __name__ == "__main__":

    print("Loading data...")
    df = load_data("data/climate_articles.csv")

    print("Loading spaCy model...")
    nlp = spacy.load("en_core_web_sm")

    print("Extracting spaCy entities...")
    entities_df = extract_spacy_entities(df, nlp)

    print("Normalizing entities...")
    entities_df = add_normalized_entities(entities_df)

    print("\nSample normalized entities:")
    print(entities_df[["entity_text", "normalized_entity", "entity_label"]].head(10))

    print("\nComputing entity co-occurrence...")
    edge_df = compute_entity_cooccurrence(entities_df)

    print("\nTop entity co-occurrences:")
    print(edge_df.head(20))

    print("\nCreating adjacency matrix...")
    adjacency_matrix = create_adjacency_matrix(edge_df)

    print("\nAdjacency matrix sample:")
    print(adjacency_matrix.head())

    print("\nComputing TF-IDF-style entity importance by category...")
    tfidf_df = compute_entity_tfidf_by_category(entities_df, df)

    print("\nTop distinctive entities by category:")
    for category in tfidf_df["category"].unique():
        print(f"\nCategory: {category}")
        print(
            tfidf_df[tfidf_df["category"] == category]
            .head(10)
            [["entity", "tf", "idf", "tfidf"]]
        )

    print("\nPlotting top 20 entity co-occurrence network...")
    plot_top_entity_network(edge_df, top_n=20)

    print("\nTier 2 entity aggregation analysis complete.")