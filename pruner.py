"""
Full pruning pipeline: Stage 1 + Stage 2 + Graph Closure + Column Pruning.
Corresponds to Section 4 of the paper.
"""

import time
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field

from config import (
    ALPHA_DEFAULT, ALPHA_BRIDGE, COLUMN_SIGNIFICANCE, STAGE1_TOP_K
)
from data_loader import DatabaseSchema, EvalQuery, TableSchema
from stage1_biencoder import BiEncoderRetriever
from stage2_crossencoder import CrossEncoderScorer
from schema_graph import compute_closure
from serializer import serialize_pruned_schema, count_tokens


@dataclass
class PruningResult:
    """Output of the pruning pipeline for a single query."""
    query_id: int
    db_id: str
    pruned_tables: Dict[str, Dict]       # table_name -> {columns, schema, is_bridge}
    serialized_schema: str               # DDL string
    token_count: int                     # Tokens in serialized schema
    retained_table_names: Set[str]       # All retained tables
    retained_columns: Set[Tuple[str, str]]  # (table, column) pairs
    bridge_tables: Set[str]              # Tables added by graph closure
    stage1_time_ms: float = 0.0
    stage2_time_ms: float = 0.0
    total_time_ms: float = 0.0


class PruningPipeline:
    """
    Two-stage semantic pruning pipeline with graph closure.
    """

    def __init__(
        self,
        retriever: BiEncoderRetriever,
        scorer: CrossEncoderScorer,
    ):
        self.retriever = retriever
        self.scorer = scorer

    def prune(
        self,
        query: EvalQuery,
        db_schema: DatabaseSchema,
        alpha: float = ALPHA_DEFAULT,
        alpha_bridge: float = ALPHA_BRIDGE,
        column_threshold: float = COLUMN_SIGNIFICANCE,
        top_k: int = STAGE1_TOP_K,
        include_evidence: bool = False,
    ) -> PruningResult:
        """
        Run the full pruning pipeline on a single query.

        Args:
            query: Evaluation query
            db_schema: Full database schema
            alpha: Cross-encoder score threshold (table level)
            alpha_bridge: Relaxed threshold for bridge table columns
            column_threshold: Column-level attention weight threshold
            top_k: Number of Stage 1 candidates
            include_evidence: Whether to use BIRD-SQL evidence hints

        Returns:
            PruningResult with pruned schema and timing
        """
        total_start = time.perf_counter()

        # --- Stage 1: Bi-encoder retrieval ---
        s1_start = time.perf_counter()
        candidates = self.retriever.retrieve(
            query=query.question,
            db_id=query.db_id,
            top_k=top_k,
            include_evidence=include_evidence,
            evidence=query.evidence,
        )
        s1_time = (time.perf_counter() - s1_start) * 1000

        # --- Stage 2: Cross-encoder scoring + threshold filtering ---
        s2_start = time.perf_counter()
        scored = self.scorer.score_candidates(
            query=query.question,
            candidates=candidates,
            include_evidence=include_evidence,
            evidence=query.evidence,
        )
        filtered = self.scorer.filter_by_threshold(scored, alpha=alpha)

        # Get semantic table names
        semantic_tables = set()
        for key, _, _, table_schema in filtered:
            semantic_tables.add(table_schema.table_name)

        # --- Column-level scoring for retained tables ---
        column_scores = {}
        for key, _, _, table_schema in filtered:
            scores = self.scorer.score_columns(
                query=query.question,
                table=table_schema,
                include_evidence=include_evidence,
                evidence=query.evidence,
            )
            column_scores[table_schema.table_name] = scores

        s2_time = (time.perf_counter() - s2_start) * 1000

        # --- Schema graph closure ---
        pruned_tables = compute_closure(
            db_schema=db_schema,
            semantic_tables=semantic_tables,
            column_scores=column_scores,
            alpha_bridge=alpha_bridge,
        )

        # --- Column-level pruning within semantic tables ---
        for table_name, info in pruned_tables.items():
            if info["is_bridge"]:
                continue  # Bridge tables already handled by closure

            if table_name in column_scores:
                scores = column_scores[table_name]
                # Always retain PK and FK columns
                essential = set(info["schema"].primary_keys)
                for fk in info["schema"].foreign_keys:
                    essential.add(fk["column"])

                retained = []
                for col in info["schema"].columns:
                    col_name = col["name"]
                    if col_name in essential:
                        retained.append(col_name)
                    elif scores.get(col_name, 0) >= column_threshold:
                        retained.append(col_name)

                info["columns"] = retained

        # --- Serialize ---
        serialized = serialize_pruned_schema(pruned_tables, db_id=query.db_id)
        token_count = count_tokens(serialized)
        total_time = (time.perf_counter() - total_start) * 1000

        # Collect retained elements
        retained_table_names = set(pruned_tables.keys())
        retained_columns = set()
        bridge_tables = set()
        for tname, info in pruned_tables.items():
            for col in info["columns"]:
                retained_columns.add((tname, col))
            if info["is_bridge"]:
                bridge_tables.add(tname)

        return PruningResult(
            query_id=query.question_id,
            db_id=query.db_id,
            pruned_tables=pruned_tables,
            serialized_schema=serialized,
            token_count=token_count,
            retained_table_names=retained_table_names,
            retained_columns=retained_columns,
            bridge_tables=bridge_tables,
            stage1_time_ms=s1_time,
            stage2_time_ms=s2_time,
            total_time_ms=total_time,
        )


def build_pipeline(device: str = None) -> PruningPipeline:
    """Convenience function to build the full pipeline."""
    retriever = BiEncoderRetriever(device=device)
    scorer = CrossEncoderScorer(device=device)
    return PruningPipeline(retriever=retriever, scorer=scorer)
