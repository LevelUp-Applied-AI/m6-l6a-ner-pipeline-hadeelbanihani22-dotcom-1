import pandas as pd


# --------------------------------------------------
# Helper Functions
# --------------------------------------------------

def make_entity_set(df):
    """Convert entity DataFrame rows into a set of tuples."""
    return set(
        zip(
            df["text_id"],
            df["entity_text"],
            df["entity_label"],
            df["start_char"],
            df["end_char"]
        )
    )


def spans_overlap(pred_start, pred_end, gold_start, gold_end):
    """Check if two spans overlap."""
    return pred_start < gold_end and gold_start < pred_end


def safe_divide(numerator, denominator):
    """Avoid division by zero."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_f1(precision, recall):
    """Compute F1 score."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# --------------------------------------------------
# 1. Exact Match Evaluation
# --------------------------------------------------

def evaluate_exact_match(predicted_df, gold_df):
    """Exact match: text_id, entity_text, label, start, and end must match."""

    predicted_set = make_entity_set(predicted_df)
    gold_set = make_entity_set(gold_df)

    true_positives = predicted_set & gold_set

    precision = safe_divide(len(true_positives), len(predicted_set))
    recall = safe_divide(len(true_positives), len(gold_set))
    f1 = compute_f1(precision, recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# --------------------------------------------------
# 2. Type-Agnostic Match Evaluation
# --------------------------------------------------

def evaluate_type_agnostic_match(predicted_df, gold_df):
    """Type-agnostic match: span must match, label can be different."""

    predicted_set = set(
        zip(
            predicted_df["text_id"],
            predicted_df["start_char"],
            predicted_df["end_char"]
        )
    )

    gold_set = set(
        zip(
            gold_df["text_id"],
            gold_df["start_char"],
            gold_df["end_char"]
        )
    )

    true_positives = predicted_set & gold_set

    precision = safe_divide(len(true_positives), len(predicted_set))
    recall = safe_divide(len(true_positives), len(gold_set))
    f1 = compute_f1(precision, recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# --------------------------------------------------
# 3. Partial Match Evaluation
# --------------------------------------------------

def evaluate_partial_match(predicted_df, gold_df):
    """Partial match: overlapping spans get partial credit.

    Score rule:
    - Same text_id
    - Same entity_label
    - Spans overlap
    - Credit = overlap length / union span length
    """

    total_credit = 0.0
    matched_gold_indexes = set()

    for pred_index, pred in predicted_df.iterrows():
        best_credit = 0.0
        best_gold_index = None

        for gold_index, gold in gold_df.iterrows():
            if gold_index in matched_gold_indexes:
                continue

            if pred["text_id"] != gold["text_id"]:
                continue

            if pred["entity_label"] != gold["entity_label"]:
                continue

            if not spans_overlap(
                pred["start_char"],
                pred["end_char"],
                gold["start_char"],
                gold["end_char"]
            ):
                continue

            overlap_start = max(pred["start_char"], gold["start_char"])
            overlap_end = min(pred["end_char"], gold["end_char"])
            overlap_length = overlap_end - overlap_start

            union_start = min(pred["start_char"], gold["start_char"])
            union_end = max(pred["end_char"], gold["end_char"])
            union_length = union_end - union_start

            credit = overlap_length / union_length

            if credit > best_credit:
                best_credit = credit
                best_gold_index = gold_index

        if best_gold_index is not None:
            total_credit += best_credit
            matched_gold_indexes.add(best_gold_index)

    precision = safe_divide(total_credit, len(predicted_df))
    recall = safe_divide(total_credit, len(gold_df))
    f1 = compute_f1(precision, recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# --------------------------------------------------
# 4. Micro Evaluation
# --------------------------------------------------

def evaluate_micro(predicted_df, gold_df):
    """Compute micro-averaged scores across all texts."""

    return {
        "exact": evaluate_exact_match(predicted_df, gold_df),
        "partial": evaluate_partial_match(predicted_df, gold_df),
        "type_agnostic": evaluate_type_agnostic_match(predicted_df, gold_df)
    }


# --------------------------------------------------
# 5. Macro Evaluation
# --------------------------------------------------

def evaluate_macro(predicted_df, gold_df):
    """Compute macro-averaged scores by averaging per-text scores."""

    text_ids = set(predicted_df["text_id"]) | set(gold_df["text_id"])

    exact_scores = []
    partial_scores = []
    type_agnostic_scores = []

    for text_id in text_ids:
        pred_text = predicted_df[predicted_df["text_id"] == text_id]
        gold_text = gold_df[gold_df["text_id"] == text_id]

        exact_scores.append(evaluate_exact_match(pred_text, gold_text))
        partial_scores.append(evaluate_partial_match(pred_text, gold_text))
        type_agnostic_scores.append(evaluate_type_agnostic_match(pred_text, gold_text))

    return {
        "exact": average_scores(exact_scores),
        "partial": average_scores(partial_scores),
        "type_agnostic": average_scores(type_agnostic_scores)
    }


def average_scores(scores):
    """Average precision, recall, and F1 across texts."""

    if len(scores) == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0
        }

    return {
        "precision": sum(score["precision"] for score in scores) / len(scores),
        "recall": sum(score["recall"] for score in scores) / len(scores),
        "f1": sum(score["f1"] for score in scores) / len(scores)
    }


# --------------------------------------------------
# 6. Error Analysis
# --------------------------------------------------

def analyze_ner_errors(predicted_df, gold_df):
    """Categorize NER errors.

    Error categories:
    - boundary_error: same text and label, but span overlaps without exact match
    - type_error: same text and span, but label differs
    - missing_entity: gold entity not found
    - spurious_entity: predicted entity not in gold
    """

    errors = {
        "boundary_error": [],
        "type_error": [],
        "missing_entity": [],
        "spurious_entity": []
    }

    matched_predictions = set()
    matched_gold = set()

    for gold_index, gold in gold_df.iterrows():
        found_exact = False

        for pred_index, pred in predicted_df.iterrows():

            same_text = pred["text_id"] == gold["text_id"]
            same_span = (
                pred["start_char"] == gold["start_char"]
                and pred["end_char"] == gold["end_char"]
            )
            same_label = pred["entity_label"] == gold["entity_label"]

            if same_text and same_span and same_label:
                found_exact = True
                matched_predictions.add(pred_index)
                matched_gold.add(gold_index)
                break

        if found_exact:
            continue

        found_type_error = False

        for pred_index, pred in predicted_df.iterrows():
            if pred_index in matched_predictions:
                continue

            same_text = pred["text_id"] == gold["text_id"]
            same_span = (
                pred["start_char"] == gold["start_char"]
                and pred["end_char"] == gold["end_char"]
            )
            different_label = pred["entity_label"] != gold["entity_label"]

            if same_text and same_span and different_label:
                errors["type_error"].append({
                    "text_id": gold["text_id"],
                    "gold_entity": gold["entity_text"],
                    "gold_label": gold["entity_label"],
                    "predicted_entity": pred["entity_text"],
                    "predicted_label": pred["entity_label"]
                })

                matched_predictions.add(pred_index)
                matched_gold.add(gold_index)
                found_type_error = True
                break

        if found_type_error:
            continue

        found_boundary_error = False

        for pred_index, pred in predicted_df.iterrows():
            if pred_index in matched_predictions:
                continue

            same_text = pred["text_id"] == gold["text_id"]
            same_label = pred["entity_label"] == gold["entity_label"]
            overlap = spans_overlap(
                pred["start_char"],
                pred["end_char"],
                gold["start_char"],
                gold["end_char"]
            )

            if same_text and same_label and overlap:
                errors["boundary_error"].append({
                    "text_id": gold["text_id"],
                    "gold_entity": gold["entity_text"],
                    "gold_span": (gold["start_char"], gold["end_char"]),
                    "predicted_entity": pred["entity_text"],
                    "predicted_span": (pred["start_char"], pred["end_char"]),
                    "label": gold["entity_label"]
                })

                matched_predictions.add(pred_index)
                matched_gold.add(gold_index)
                found_boundary_error = True
                break

        if found_boundary_error:
            continue

        errors["missing_entity"].append({
            "text_id": gold["text_id"],
            "gold_entity": gold["entity_text"],
            "gold_label": gold["entity_label"],
            "gold_span": (gold["start_char"], gold["end_char"])
        })

        matched_gold.add(gold_index)

    for pred_index, pred in predicted_df.iterrows():
        if pred_index not in matched_predictions:
            errors["spurious_entity"].append({
                "text_id": pred["text_id"],
                "predicted_entity": pred["entity_text"],
                "predicted_label": pred["entity_label"],
                "predicted_span": (pred["start_char"], pred["end_char"])
            })

    return errors


def error_distribution_report(errors):
    """Return a count report for each error type."""

    return {
        "boundary_error": len(errors["boundary_error"]),
        "type_error": len(errors["type_error"]),
        "missing_entity": len(errors["missing_entity"]),
        "spurious_entity": len(errors["spurious_entity"])
    }


# --------------------------------------------------
# 7. Complete Evaluation Framework
# --------------------------------------------------

def evaluate_ner_comprehensive(predicted_df, gold_df):
    """Run full NER evaluation framework."""

    micro_scores = evaluate_micro(predicted_df, gold_df)
    macro_scores = evaluate_macro(predicted_df, gold_df)

    errors = analyze_ner_errors(predicted_df, gold_df)
    error_report = error_distribution_report(errors)

    return {
        "micro": micro_scores,
        "macro": macro_scores,
        "error_report": error_report,
        "errors": errors
    }


# --------------------------------------------------
# 8. Example Run
# --------------------------------------------------

if __name__ == "__main__":

    predicted_df = pd.DataFrame([
        {
            "text_id": 1,
            "entity_text": "Jordan",
            "entity_label": "GPE",
            "start_char": 0,
            "end_char": 6
        },
        {
            "text_id": 1,
            "entity_text": "United Nations",
            "entity_label": "ORG",
            "start_char": 20,
            "end_char": 34
        },
        {
            "text_id": 2,
            "entity_text": "Dubai",
            "entity_label": "GPE",
            "start_char": 10,
            "end_char": 15
        }
    ])

    gold_df = pd.DataFrame([
        {
            "text_id": 1,
            "entity_text": "Jordan",
            "entity_label": "GPE",
            "start_char": 0,
            "end_char": 6
        },
        {
            "text_id": 1,
            "entity_text": "United Nations",
            "entity_label": "ORG",
            "start_char": 20,
            "end_char": 34
        },
        {
            "text_id": 2,
            "entity_text": "UAE",
            "entity_label": "GPE",
            "start_char": 10,
            "end_char": 13
        }
    ])

    results = evaluate_ner_comprehensive(predicted_df, gold_df)

    print("Micro scores:")
    print(results["micro"])

    print("\nMacro scores:")
    print(results["macro"])

    print("\nError distribution:")
    print(results["error_report"])