"""Evaluation script for QueryBridge FAQ matching accuracy and threshold tuning."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot import DEFAULT_SIMILARITY_THRESHOLD, FAQChatbot  # noqa: E402

EVAL_DATASET_PATH = PROJECT_ROOT / "data" / "evaluation.csv"


def evaluate_split(
    bot: FAQChatbot, rows: pd.DataFrame
) -> Dict[str, object]:
    """Evaluate chatbot accuracy on a single split of evaluation.csv."""
    in_domain_total = 0
    in_domain_correct = 0
    unrelated_total = 0
    unrelated_rejected = 0
    errors: List[Dict[str, object]] = []

    for _, row in rows.iterrows():
        query = str(row["query"])
        expected_id = str(row["expected_faq_id"]).strip()
        res = bot.get_response(query)

        if expected_id:
            in_domain_total += 1
            if res["matched"] and res["faq_id"] == expected_id:
                in_domain_correct += 1
            else:
                errors.append(
                    {
                        "query": query,
                        "expected": expected_id,
                        "predicted": res["faq_id"],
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
                        "predicted": res["faq_id"],
                        "similarity": res["similarity"],
                    }
                )

    in_domain_acc = (
        (in_domain_correct / in_domain_total) * 100.0 if in_domain_total else 0.0
    )
    unrelated_acc = (
        (unrelated_rejected / unrelated_total) * 100.0 if unrelated_total else 0.0
    )

    return {
        "in_domain_correct": in_domain_correct,
        "in_domain_total": in_domain_total,
        "in_domain_accuracy": round(in_domain_acc, 2),
        "unrelated_rejected": unrelated_rejected,
        "unrelated_total": unrelated_total,
        "unrelated_rejection_rate": round(unrelated_acc, 2),
        "errors": errors,
    }


def main() -> None:
    df = pd.read_csv(EVAL_DATASET_PATH, dtype=str, keep_default_na=False)
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    print("=== Threshold Tuning on Validation Split ===")
    for threshold in (0.20, 0.25, 0.30, 0.35, 0.40):
        bot = FAQChatbot(threshold=threshold)
        metrics = evaluate_split(bot, val_df)
        print(
            f"threshold={threshold:.2f} | "
            f"in-domain={metrics['in_domain_correct']}/{metrics['in_domain_total']} "
            f"({metrics['in_domain_accuracy']}%) | "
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
            f"Unrelated Rejection Rate : {metrics['unrelated_rejected']}/"
            f"{metrics['unrelated_total']} ({metrics['unrelated_rejection_rate']}%)"
        )
        if metrics["errors"]:
            print("Misclassified / Missed examples:")
            for err in metrics["errors"][:10]:
                print(
                    f"  - Query: {err['query']!r} | Expected: {err['expected']} | "
                    f"Got: {err['predicted']} (sim={err['similarity']})"
                )


if __name__ == "__main__":
    main()
