"""
Module 6 Week B — Stretch: Cross-Lingual Embedding Comparison

Simple script to compare English and Arabic climate text embeddings
using bert-base-multilingual-cased.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity


DATA_PATH = "data/climate_articles.csv"
OUTPUT_DIR = "m6_b_stretch2/output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load climate articles and select 10 English + 10 Arabic texts."""
    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["text", "language"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["language"] = df["language"].astype(str).str.lower().str.strip()

    english_texts = df[df["language"] == "en"].head(10).copy()
    arabic_texts = df[df["language"] == "ar"].head(10).copy()

    if len(english_texts) < 10:
        raise ValueError("Not enough English texts found.")

    if len(arabic_texts) < 10:
        raise ValueError("Not enough Arabic texts found.")

    selected_df = pd.concat([english_texts, arabic_texts], ignore_index=True)

    selected_df["label"] = selected_df.apply(
        lambda row: f"{row['language'].upper()} {row.name + 1}: {row['text'][:40]}",
        axis=1
    )

    return selected_df


def mean_pooling(last_hidden_state, attention_mask):#
    """Mean pooling over last hidden states."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()

    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)

    return summed / counts


def compute_embeddings(texts, tokenizer, model):
    """Compute multilingual BERT embeddings."""
    embeddings = []

    model.eval()

    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = model(**inputs)

        pooled = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        embeddings.append(pooled.squeeze().numpy())

    return np.array(embeddings)


def create_heatmap(labels, similarity_matrix):
    """Create and save 20x20 similarity heatmap."""
    plt.figure(figsize=(16, 12))

    plt.imshow(similarity_matrix, aspect="auto")
    plt.colorbar(label="Cosine Similarity")

    plt.xticks(
        ticks=np.arange(len(labels)),
        labels=labels,
        rotation=90,
        fontsize=8
    )

    plt.yticks(
        ticks=np.arange(len(labels)),
        labels=labels,
        fontsize=8
    )

    plt.title("20x20 Cross-Lingual Similarity Heatmap")
    plt.xlabel("English and Arabic Climate Texts")
    plt.ylabel("English and Arabic Climate Texts")

    plt.tight_layout()

    output_path = os.path.join(OUTPUT_DIR, "cross_lingual_similarity_heatmap.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved heatmap to: {output_path}")


def print_similarity_examples(selected_df, similarity_matrix):
    """Print cross-lingual and within-language similarity examples."""
    labels = selected_df["label"].tolist()
    languages = selected_df["language"].tolist()

    cross_lingual_pairs = []
    english_pairs = []
    arabic_pairs = []

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            score = similarity_matrix[i, j]

            pair = (score, labels[i], labels[j])

            if languages[i] != languages[j]:
                cross_lingual_pairs.append(pair)
            elif languages[i] == "en" and languages[j] == "en":
                english_pairs.append(pair)
            elif languages[i] == "ar" and languages[j] == "ar":
                arabic_pairs.append(pair)

    cross_lingual_pairs.sort(reverse=True)
    english_pairs.sort(reverse=True)
    arabic_pairs.sort(reverse=True)

    print("\nTop 5 English-Arabic Cross-Lingual Similarities:")
    for score, text_1, text_2 in cross_lingual_pairs[:5]:
        print(f"{score:.4f} | {text_1} <--> {text_2}")

    print("\nTop 3 English-English Similarities:")
    for score, text_1, text_2 in english_pairs[:3]:
        print(f"{score:.4f} | {text_1} <--> {text_2}")

    print("\nTop 3 Arabic-Arabic Similarities:")
    for score, text_1, text_2 in arabic_pairs[:3]:
        print(f"{score:.4f} | {text_1} <--> {text_2}")


def main():
    print("Starting Cross-Lingual Embedding Comparison...")

    selected_df = load_data()
    print(f"Selected {len(selected_df)} texts.")
    print(selected_df[["language", "text"]])

    model_name = "bert-base-multilingual-cased"

    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    texts = selected_df["text"].tolist()
    labels = selected_df["label"].tolist()

    print("\nComputing multilingual BERT embeddings...")
    embeddings = compute_embeddings(texts, tokenizer, model)

    print(f"Embedding matrix shape: {embeddings.shape}")

    similarity_matrix = cosine_similarity(embeddings)
    print(f"Similarity matrix shape: {similarity_matrix.shape}")

    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=labels,
        columns=labels
    )

    csv_path = os.path.join(OUTPUT_DIR, "cross_lingual_similarity_scores.csv")
    similarity_df.to_csv(csv_path, encoding="utf-8-sig")
    print(f"Saved similarity scores to: {csv_path}")

    create_heatmap(labels, similarity_matrix)

    print_similarity_examples(selected_df, similarity_matrix)

    print("\nDone.")


if __name__ == "__main__":
    main()