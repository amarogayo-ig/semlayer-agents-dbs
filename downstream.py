"""
Downstream SQL accuracy evaluation via Claude API.
Runs BIRD-SQL queries through Claude under three conditions
(full schema, alpha=0.3, alpha=0.5) and computes execution accuracy.
Corresponds to Section 5.5 of the paper.
"""

import json
import os
import sqlite3
import time
from typing import Dict, List, Optional, Tuple

import anthropic

from config import (
    CLAUDE_MODEL, BIRD_DB_DIR, DOWNSTREAM_CONDITIONS,
    PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M,
)
from data_loader import DatabaseSchema, EvalQuery, load_eval_queries
from pruner import PruningPipeline, build_pipeline
from serializer import serialize_full_schema, serialize_pruned_schema, count_tokens
from metrics import compute_eta_acc


# --- Prompt template ---
SYSTEM_PROMPT = """You are an expert SQL assistant. Given a database schema and a natural language question, generate a SQLite SQL query that answers the question.

Rules:
- Output ONLY the SQL query, nothing else.
- Do not include markdown formatting or code blocks.
- Use only tables and columns present in the provided schema.
- Use SQLite syntax."""

USER_PROMPT_TEMPLATE = """Database schema:
{schema}

Question: {question}

SQL:"""


def generate_sql(
    client: anthropic.Anthropic,
    schema_ddl: str,
    question: str,
    model: str = CLAUDE_MODEL,
) -> Tuple[str, int, int]:
    """
    Generate SQL via Claude API.

    Returns:
        (generated_sql, input_tokens, output_tokens)
    """
    prompt = USER_PROMPT_TEMPLATE.format(schema=schema_ddl, question=question)

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )

    generated = response.content[0].text.strip()
    # Clean up common formatting artifacts
    generated = generated.replace("```sql", "").replace("```", "").strip()

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens

    return generated, input_tokens, output_tokens


def execute_sql(sql: str, db_path: str) -> Optional[List[Tuple]]:
    """
    Execute SQL against a SQLite database.
    Returns result set or None on error.
    """
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(sql)
        results = cursor.fetchall()
        conn.close()
        return results
    except Exception:
        return None


def compare_results(predicted: Optional[List[Tuple]], gold: Optional[List[Tuple]]) -> bool:
    """
    Compare predicted and gold result sets.
    Returns True if they match (order-independent).
    """
    if predicted is None or gold is None:
        return False

    # Convert to sets of tuples for order-independent comparison
    try:
        return set(predicted) == set(gold)
    except TypeError:
        # Unhashable types — fall back to sorted comparison
        return sorted(str(r) for r in predicted) == sorted(str(r) for r in gold)


def evaluate_downstream(
    queries: List[EvalQuery],
    schemas: Dict[str, DatabaseSchema],
    pipeline: PruningPipeline,
    output_dir: str = "results/downstream",
    api_key: str = None,
    rate_limit_delay: float = 0.5,
) -> Dict[str, Dict]:
    """
    Run downstream SQL accuracy evaluation across all conditions.

    Conditions:
      - full_schema: Complete database schema
      - alpha_0.3: Pruned at alpha=0.3
      - alpha_0.5: Pruned at alpha=0.5

    Returns:
        Dict of condition_name -> {acc, eta_acc, tokens_mean, ...}
    """
    os.makedirs(output_dir, exist_ok=True)
    client = anthropic.Anthropic(api_key=api_key)

    all_results = {}

    for condition_name, alpha in DOWNSTREAM_CONDITIONS.items():
        print(f"\n=== Condition: {condition_name} ===")
        condition_results = []

        for i, query in enumerate(queries):
            if query.db_id not in schemas:
                continue

            db_schema = schemas[query.db_id]
            db_path = os.path.join(BIRD_DB_DIR, query.db_id, f"{query.db_id}.sqlite")

            # Get schema DDL for this condition
            if alpha is None:
                # Full schema
                schema_ddl = serialize_full_schema(db_schema)
            else:
                # Pruned schema
                pruning_result = pipeline.prune(
                    query=query,
                    db_schema=db_schema,
                    alpha=alpha,
                    include_evidence=False,
                )
                schema_ddl = pruning_result.serialized_schema

            schema_tokens = count_tokens(schema_ddl)

            # Generate SQL via Claude
            try:
                generated_sql, input_tokens, output_tokens = generate_sql(
                    client, schema_ddl, query.question
                )
            except Exception as e:
                print(f"  API error on query {query.question_id}: {e}")
                condition_results.append({
                    "query_id": query.question_id,
                    "db_id": query.db_id,
                    "error": str(e),
                    "correct": False,
                    "valid_sql": False,
                    "schema_tokens": schema_tokens,
                })
                time.sleep(rate_limit_delay)
                continue

            # Execute predicted SQL
            predicted_result = execute_sql(generated_sql, db_path)
            valid_sql = predicted_result is not None

            # Execute gold SQL
            gold_result = execute_sql(query.gold_sql, db_path)

            # Compare
            correct = compare_results(predicted_result, gold_result)

            condition_results.append({
                "query_id": query.question_id,
                "db_id": query.db_id,
                "question": query.question,
                "generated_sql": generated_sql,
                "gold_sql": query.gold_sql,
                "correct": correct,
                "valid_sql": valid_sql,
                "schema_tokens": schema_tokens,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            })

            if (i + 1) % 50 == 0:
                acc_so_far = sum(r["correct"] for r in condition_results) / len(condition_results)
                print(f"  {i+1}/{len(queries)}: acc={acc_so_far:.1%}")

            time.sleep(rate_limit_delay)

        # Aggregate condition results
        n = len(condition_results)
        n_correct = sum(r["correct"] for r in condition_results)
        n_valid = sum(r["valid_sql"] for r in condition_results)
        avg_tokens = sum(r["schema_tokens"] for r in condition_results) / max(n, 1)
        acc = n_correct / max(n, 1)
        v_rate = n_valid / max(n, 1)
        eta_acc = compute_eta_acc(acc * 100, avg_tokens)  # acc as percentage

        summary = {
            "condition": condition_name,
            "alpha": alpha,
            "num_queries": n,
            "accuracy": acc,
            "valid_sql_rate": v_rate,
            "avg_schema_tokens": avg_tokens,
            "eta_acc": eta_acc,
            "per_query": condition_results,
        }

        all_results[condition_name] = summary
        print(f"  acc={acc:.1%}, tokens={avg_tokens:.0f}, η_acc={eta_acc:.4f}")

        # Save per-condition results
        with open(os.path.join(output_dir, f"{condition_name}.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)

    # Print comparison table (Table 3 in the paper)
    print("\n" + "=" * 70)
    print(f"{'Condition':>15} {'acc':>8} {'η':>10} {'η_acc':>10} {'Tokens':>8}")
    print("-" * 70)
    for name, s in all_results.items():
        eta = s["avg_schema_tokens"]
        # Compute recall-based eta from the pruning results
        print(
            f"{name:>15} "
            f"{s['accuracy']:>7.1%} "
            f"{'--':>10} "
            f"{s['eta_acc']:>10.4f} "
            f"{s['avg_schema_tokens']:>8.0f}"
        )
    print("=" * 70)

    return all_results


def main():
    """Run downstream evaluation."""
    print("Loading data...")
    queries, schemas = load_eval_queries()

    print("\nBuilding pipeline...")
    pipeline = build_pipeline()
    pipeline.retriever.index_catalog(schemas)

    print("\nRunning downstream evaluation...")
    results = evaluate_downstream(
        queries=queries,
        schemas=schemas,
        pipeline=pipeline,
    )

    print("\nDone! Results saved to results/downstream/")


if __name__ == "__main__":
    main()
