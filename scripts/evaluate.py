"""Evaluation script for QueryBridge FAQ matching accuracy, category accuracy, and latency."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot import DEFAULT_SIMILARITY_THRESHOLD, FAQChatbot  # noqa: E402

EVAL_DATASET_PATH = PROJECT_ROOT / "data" / "evaluation.csv"


def evaluate_split(bot: FAQChatbot, rows: pd.DataFrame) -> Dict[str, object]:
    """Evaluate chatbot accuracy, category accuracy, and latency on a dataset split."""
    in_domain_total = 0
    in_domain_correct = 0
    category_correct = 0
    unrelated_total = 0
    unrelated_rejected = 0
    errors: List[Dict[str, object]] = []

    start_time = time.perf_counter()
    for _, row in rows.iterrows():
        query = str(row["query"])
        expected_id = str(row["expected_faq_id"]).strip()
        res = bot.get_response(query)

        if expected_id:
            in_domain_total += 1
            expected_category = bot.faq_by_id[expected_id].category
            if res["matched"] and res["category"] == expected_category:
                category_correct += 1
            if res["matched"] and res["faq_id"] == expected_id:
                in_domain_correct += 1
            else:
                errors.append(
                    {
                        "query": query,
                        "expected": expected_id,
                        "expected_cat": expected_category,
                        "predicted": res["faq_id"],
                        "predicted_cat": res["category"],
                        "similarity": res["similarity"],
                    }
                )
        else:
            unrelated_total += 1
            if not res["matched"]:
                unrelated_rejected += 1
            else:
                errors.append(
                    {
                        "query": query,
                        "expected": "FALLBACK",
                        "expected_cat": "FALLBACK",
                        "predicted": res["faq_id"],
                        "predicted_cat": res["category"],
                        "similarity": res["similarity"],
                    }
                )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    avg_ms = elapsed_ms / len(rows) if len(rows) else 0.0

    in_domain_acc = (
        (in_domain_correct / in_domain_total) * 100.0 if in_domain_total else 0.0
    )
    cat_acc = (
        (category_correct / in_domain_total) * 100.0 if in_domain_total else 0.0
    )
    unrelated_acc = (
        (unrelated_rejected / unrelated_total) * 100.0 if unrelated_total else 0.0
    )

    return {
        "in_domain_correct": in_domain_correct,
        "in_domain_total": in_domain_total,
        "in_domain_accuracy": round(in_domain_acc, 2),
        "category_correct": category_correct,
        "category_accuracy": round(cat_acc, 2),
        "unrelated_rejected": unrelated_rejected,
        "unrelated_total": unrelated_total,
        "unrelated_rejection_rate": round(unrelated_acc, 2),
        "avg_response_ms": round(avg_ms, 2),
        "errors": errors,
    }


def main() -> None:
    df = pd.read_csv(EVAL_DATASET_PATH, dtype=str, keep_default_na=False)
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    print("=== Threshold Tuning on Validation Split ===")
    for threshold in (0.30, 0.35, 0.38, 0.40, 0.41, 0.43):
        bot = FAQChatbot(threshold=threshold)
        metrics = evaluate_split(bot, val_df)
        print(
            f"threshold={threshold:.2f} | "
            f"top1={metrics['in_domain_correct']}/{metrics['in_domain_total']} "
            f"({metrics['in_domain_accuracy']}%) | "
            f"cat={metrics['category_correct']}/{metrics['in_domain_total']} "
            f"({metrics['category_accuracy']}%) | "
            f"unrelated={metrics['unrelated_rejected']}/{metrics['unrelated_total']} "
            f"({metrics['unrelated_rejection_rate']}%)"
        )

    print(f"\n=== Final Evaluation (threshold={DEFAULT_SIMILARITY_THRESHOLD:.2f}) ===")
    final_bot = FAQChatbot(threshold=DEFAULT_SIMILARITY_THRESHOLD)

    for split_name, split_df in (("validation", val_df), ("test", test_df)):
        metrics = evaluate_split(final_bot, split_df)
        print(f"\n[{split_name.upper()} SPLIT]")
        print(
            f"In-domain Top-1 Accuracy : {metrics['in_domain_correct']}/"
            f"{metrics['in_domain_total']} ({metrics['in_domain_accuracy']}%)"
        )
        print(
            f"Category Match Accuracy  : {metrics['category_correct']}/"
            f"{metrics['in_domain_total']} ({metrics['category_accuracy']}%)"
        )
        print(
            f"Unrelated Rejection Rate : {metrics['unrelated_rejected']}/"
            f"{metrics['unrelated_total']} ({metrics['unrelated_rejection_rate']}%)"
        )
        print(f"Average Response Time    : {metrics['avg_response_ms']} ms/query")
        if metrics["errors"]:
            print("Misclassified / Missed examples (up to 10):")
            for err in metrics["errors"][:10]:
                print(
                    f"  - Query: {err['query']!r} | Expected: {err['expected']} ({err['expected_cat']}) | "
                    f"Got: {err['predicted']} ({err['predicted_cat']}, sim={err['similarity']})"
                )


if __name__ == "__main__":
    main()
