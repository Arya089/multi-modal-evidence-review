"""
Evaluation script: compares sample_output.csv against sample_claims.csv ground truth.
Run after: python main.py sample
"""

import csv
from pathlib import Path

SAMPLE_CLAIMS = Path(__file__).parent.parent.parent / "dataset" / "sample_claims.csv"
SAMPLE_OUTPUT = Path(__file__).parent / "sample_output.csv"

SCORED_FIELDS = [
    "evidence_standard_met",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "valid_image",
    "severity",
]


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize(val):
    return str(val).strip().lower()


def score_risk_flags(pred, gold):
    """Partial credit for risk_flags: Jaccard similarity."""
    pred_set = set(f.strip() for f in pred.split(";") if f.strip() and f.strip() != "none")
    gold_set = set(f.strip() for f in gold.split(";") if f.strip() and f.strip() != "none")
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    return len(pred_set & gold_set) / len(pred_set | gold_set)


def evaluate():
    truth = load_csv(SAMPLE_CLAIMS)
    preds_raw = load_csv(SAMPLE_OUTPUT)

    # Index predictions by user_id + image_paths
    preds = {}
    for p in preds_raw:
        key = (p["user_id"], p["image_paths"])
        preds[key] = p

    total = len(truth)
    field_correct = {f: 0 for f in SCORED_FIELDS}
    field_scores = {f: [] for f in SCORED_FIELDS}
    matched = 0

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS (vs sample_claims.csv ground truth)")
    print("=" * 70)

    for row in truth:
        key = (row["user_id"], row["image_paths"])
        pred = preds.get(key)
        if not pred:
            print(f"  MISSING prediction for {row['user_id']}")
            continue
        matched += 1

        for field in SCORED_FIELDS:
            gold_val = normalize(row.get(field, ""))
            pred_val = normalize(pred.get(field, ""))

            if field == "risk_flags":
                score = score_risk_flags(pred_val, gold_val)
                field_scores[field].append(score)
                if score == 1.0:
                    field_correct[field] += 1
            else:
                match = gold_val == pred_val
                field_scores[field].append(1.0 if match else 0.0)
                if match:
                    field_correct[field] += 1

    print(f"\nMatched {matched}/{total} rows\n")
    print(f"{'Field':<35} {'Exact/Avg Score':>15} {'Accuracy':>10}")
    print("-" * 62)

    total_score = 0
    for field in SCORED_FIELDS:
        scores = field_scores[field]
        if not scores:
            continue
        avg = sum(scores) / len(scores)
        exact = field_correct[field]
        total_score += avg
        print(f"  {field:<33} {avg:>15.2f} {exact:>5}/{matched}")

    overall = total_score / len(SCORED_FIELDS)
    print("-" * 62)
    print(f"  {'OVERALL SCORE':<33} {overall:>15.2f}")
    print("=" * 70)

    # Per-row breakdown
    print("\nPER-ROW CLAIM STATUS COMPARISON:")
    print(f"  {'User':<12} {'Gold':^22} {'Predicted':^22} {'Match'}")
    print("-" * 65)
    for row in truth:
        key = (row["user_id"], row["image_paths"])
        pred = preds.get(key)
        if not pred:
            continue
        gold_status = normalize(row.get("claim_status", ""))
        pred_status = normalize(pred.get("claim_status", ""))
        match_str = "✓" if gold_status == pred_status else "✗"
        print(f"  {row['user_id']:<12} {gold_status:^22} {pred_status:^22} {match_str}")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    if not SAMPLE_OUTPUT.exists():
        print(f"ERROR: {SAMPLE_OUTPUT} not found.")
        print("Run first: python main.py sample")
    else:
        evaluate()
