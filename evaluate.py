"""
Evaluation harness for the pruning pipeline.
Computes recall, token counts, compression ratios, and token-centric metrics
across alpha sweeps. Generates Tables 1, 2, and Figures 2-4 data.
Corresponds to Section 5 of the paper.
"""

import json
import os
import time
import numpy as np
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from config import ALPHA_VALUES, NUM_EVAL_QUERIES
from data_loader import (
    DatabaseSchema, EvalQuery, load_eval_queries, get_all_schemas
)
from pruner import PruningPipeline, PruningResult, build_pipeline
from serializer import serialize_full_schema, count_tokens
from metrics import compute_all_metrics, aggregate_metrics, TokenCentricMetrics


def compute_recall(
    pruning_result: PruningResult,
    query: EvalQuery,
) -> Tuple[float, float]:
    """
    Compute schema recall: fraction of gold tables and columns retained.

    Returns:
        (table_recall, column_recall)
    """
    # Table recall
    if query.gold_tables:
        table_hits = query.gold_tables & pruning_result.retained_table_names
        table_recall = len(table_hits) / len(query.gold_tables)
    else:
        table_recall = 1.0  # No tables needed

    # Column recall
    if query.gold_columns:
        col_hits = query.gold_columns & pruning_result.retained_columns
        col_recall = len(col_hits) / len(query.gold_columns)
    else:
        col_recall = 1.0  # No specific columns needed

    return table_recall, col_recall


def evaluate_single_alpha(
    pipeline: PruningPipeline,
    queries: List[EvalQuery],
    schemas: Dict[str, DatabaseSchema],
    alpha: float,
    include_evidence: bool = False,
) -> Dict:
    """
    Evaluate the pipeline at a single alpha value across all queries.

    Returns dict with per-query results and aggregated metrics.
    """
    results = []
    all_metrics = []
    timings = {"stage1": [], "stage2": [], "total": []}

    for i, query in enumerate(queries):
        if query.db_id not in schemas:
            continue

        db_schema = schemas[query.db_id]

        # Run pruning
        pruning_result = pipeline.prune(
            query=query,
            db_schema=db_schema,
            alpha=alpha,
            include_evidence=include_evidence,
        )

        # Compute recall
        table_recall, col_recall = compute_recall(pruning_result, query)
        # Combined recall: both tables and columns must be present
        combined_recall = 1.0 if (table_recall == 1.0 and col_recall == 1.0) else 0.0
        # Softer recall: weighted average
        soft_recall = 0.5 * table_recall + 0.5 * col_recall

        # Full schema token count for compression ratio
        full_tokens = count_tokens(serialize_full_schema(db_schema))
        compression_ratio = full_tokens / max(pruning_result.token_count, 1)

        # Compute token-centric metrics
        step_metrics = compute_all_metrics(
            recall=soft_recall,
            tokens_schema=pruning_result.token_count,
        )

        # Collect timings
        timings["stage1"].append(pruning_result.stage1_time_ms)
        timings["stage2"].append(pruning_result.stage2_time_ms)
        timings["total"].append(pruning_result.total_time_ms)

        results.append({
            "query_id": query.question_id,
            "db_id": query.db_id,
            "alpha": alpha,
            "table_recall": table_recall,
            "column_recall": col_recall,
            "combined_recall": combined_recall,
            "soft_recall": soft_recall,
            "tokens": pruning_result.token_count,
            "full_tokens": full_tokens,
            "compression_ratio": compression_ratio,
            "num_tables": len(pruning_result.retained_table_names),
            "num_bridge_tables": len(pruning_result.bridge_tables),
            "stage1_ms": pruning_result.stage1_time_ms,
            "stage2_ms": pruning_result.stage2_time_ms,
            "total_ms": pruning_result.total_time_ms,
            "eta": step_metrics.eta,
            "B_N": step_metrics.B_N,
            "kappa": step_metrics.kappa,
        })
        all_metrics.append(step_metrics)

        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(queries)} queries")

    # Aggregate
    agg = aggregate_metrics(all_metrics)
    recalls = [r["soft_recall"] for r in results]
    tokens = [r["tokens"] for r in results]

    summary = {
        "alpha": alpha,
        "include_evidence": include_evidence,
        "num_queries": len(results),
        "recall_mean": float(np.mean(recalls)),
        "recall_std": float(np.std(recalls)),
        "tokens_mean": float(np.mean(tokens)),
        "tokens_std": float(np.std(tokens)),
        "tokens_median": float(np.median(tokens)),
        "compression_ratio_mean": float(np.mean([r["compression_ratio"] for r in results])),
        "stage1_ms_mean": float(np.mean(timings["stage1"])),
        "stage2_ms_mean": float(np.mean(timings["stage2"])),
        "total_ms_mean": float(np.mean(timings["total"])),
        "metrics_agg": agg,
        "per_query": results,
    }

    return summary


def run_alpha_sweep(
    pipeline: PruningPipeline,
    queries: List[EvalQuery],
    schemas: Dict[str, DatabaseSchema],
    alphas: List[float] = ALPHA_VALUES,
    include_evidence: bool = False,
    output_dir: str = "results",
) -> List[Dict]:
    """
    Run evaluation across multiple alpha values.
    Generates data for Figures 2, 3, and Table 1.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_summaries = []

    evidence_label = "with_evidence" if include_evidence else "without_evidence"

    for alpha in alphas:
        print(f"\n=== Evaluating alpha={alpha} ({evidence_label}) ===")
        summary = evaluate_single_alpha(
            pipeline, queries, schemas, alpha, include_evidence
        )
        all_summaries.append(summary)

        print(f"  Recall: {summary['recall_mean']:.1%} ± {summary['recall_std']:.1%}")
        print(f"  Tokens: {summary['tokens_mean']:.0f} ± {summary['tokens_std']:.0f}")
        print(f"  η: {summary['metrics_agg']['eta']['mean']:.4f}")
        print(f"  Latency: {summary['total_ms_mean']:.1f}ms")

    # Save results
    output_file = os.path.join(output_dir, f"alpha_sweep_{evidence_label}.json")
    with open(output_file, "w") as f:
        # Remove per_query for summary file (too large)
        summaries_compact = []
        for s in all_summaries:
            s_copy = {k: v for k, v in s.items() if k != "per_query"}
            summaries_compact.append(s_copy)
        json.dump(summaries_compact, f, indent=2)

    print(f"\nResults saved to {output_file}")
    return all_summaries


def print_comparison_table(summaries: List[Dict]):
    """Print Table 1 / Table 2 style comparison."""
    print("\n" + "=" * 80)
    print(f"{'Alpha':>6} {'Recall':>10} {'Tokens':>8} {'η':>10} {'B̂₁₀':>10} {'κ':>10} {'Latency':>10}")
    print("-" * 80)

    for s in summaries:
        eta = s["metrics_agg"]["eta"]["mean"]
        B10 = s["metrics_agg"]["B_N"]["mean"]
        kappa = s["metrics_agg"]["kappa"]["mean"]
        print(
            f"{s['alpha']:>6.1f} "
            f"{s['recall_mean']:>9.1%} "
            f"{s['tokens_mean']:>8.0f} "
            f"{eta:>10.4f} "
            f"{B10:>10.0f} "
            f"${kappa:>9.4f} "
            f"{s['total_ms_mean']:>9.1f}ms"
        )

    print("=" * 80)


def main():
    """Run the full evaluation pipeline."""
    print("Loading data...")
    queries, schemas = load_eval_queries()

    print("\nBuilding pipeline...")
    pipeline = build_pipeline()

    print("\nIndexing catalog...")
    pipeline.retriever.index_catalog(schemas)

    # Run alpha sweep without evidence
    print("\n\n========== WITHOUT EVIDENCE ==========")
    summaries_no_ev = run_alpha_sweep(
        pipeline, queries, schemas,
        include_evidence=False,
        output_dir="results",
    )
    print_comparison_table(summaries_no_ev)

    # Run alpha sweep with evidence
    print("\n\n========== WITH EVIDENCE ==========")
    summaries_with_ev = run_alpha_sweep(
        pipeline, queries, schemas,
        include_evidence=True,
        output_dir="results",
    )
    print_comparison_table(summaries_with_ev)


if __name__ == "__main__":
    main()
