import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx


def query_gateway(gateway_url: str, question: str, top_k: int = 5) -> Dict[str, Any]:
    start = time.perf_counter()
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(
            f"{gateway_url.rstrip('/')}/query",
            json={"query": question, "top_k": top_k},
        )
        resp.raise_for_status()
        data = resp.json()
    data["measured_latency_s"] = round(time.perf_counter() - start, 3)
    return data


def run_evaluation(
    dataset_path: Path,
    gateway_url: str,
    output_csv: Path,
    top_k: int = 5,
) -> Dict[str, Any]:
    questions: List[Dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []

    unanswerable_total = 0
    unanswerable_abstained = 0
    irrelevant_total = 0
    irrelevant_abstained = 0

    for item in questions:
        res = query_gateway(gateway_url, item["question"], top_k=top_k)
        abstained = bool(res.get("abstained", False))
        cat = item["category"]
        if cat == "unanswerable":
            unanswerable_total += 1
            if abstained:
                unanswerable_abstained += 1
        elif cat == "irrelevant":
            irrelevant_total += 1
            if abstained:
                irrelevant_abstained += 1

        rows.append(
            {
                "id": item["id"],
                "category": cat,
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "generated_answer": res.get("answer", ""),
                "abstained": abstained,
                "expected_abstain": item["expected_abstain"],
                "latency_s": res["measured_latency_s"],
                "contexts_count": len(res.get("retrieved_chunks", [])),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Optional Ragas scoring when ragas + LLM key are configured
    ragas_scores: Dict[str, float] = {}
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_correctness,
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        # Ragas requires non-abstained samples with contexts
        valid = [r for r in rows if not r["expected_abstain"]]
        if valid:
            ds = Dataset.from_dict(
                {
                    "question": [r["question"] for r in valid],
                    "answer": [r["generated_answer"] for r in valid],
                    "ground_truth": [r["reference_answer"] for r in valid],
                    "contexts": [[r["generated_answer"]] for r in valid],
                }
            )
            result = evaluate(
                ds,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                    answer_correctness,
                ],
            )
            ragas_scores = {k: round(float(v), 4) for k, v in result.items()}
    except Exception as exc:
        ragas_scores = {"ragas_skipped_reason": str(exc)}

    summary = {
        "total_questions": len(rows),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / max(len(rows), 1), 3),
        "unanswerable_abstention_rate": round(
            unanswerable_abstained / max(unanswerable_total, 1), 4
        ),
        "irrelevant_abstention_rate": round(
            irrelevant_abstained / max(irrelevant_total, 1), 4
        ),
        "ragas_scores": ragas_scores,
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run automated RAG evaluation")
    parser.add_argument(
        "--dataset",
        default="datasets/evaluation/questions_50.json",
        help="Path to 50-question JSON dataset",
    )
    parser.add_argument(
        "--gateway-url",
        default=os.getenv("GATEWAY_URL", "http://localhost:8000"),
    )
    parser.add_argument(
        "--output",
        default="datasets/evaluation/results.csv",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    summary = run_evaluation(
        Path(args.dataset), args.gateway_url, Path(args.output), top_k=args.top_k
    )
    print(json.dumps(summary, indent=2))
