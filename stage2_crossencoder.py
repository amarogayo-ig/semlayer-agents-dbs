"""
Stage 2: Fine filtering via cross-attention scoring.
Uses a cross-encoder to jointly process the query and each
candidate table, producing relevance scores.
Corresponds to Section 4.1, Stage 2 of the paper.
"""

import torch
from typing import Dict, List, Tuple
from sentence_transformers import CrossEncoder

from config import CROSSENCODER_MODEL, ALPHA_DEFAULT
from data_loader import TableSchema


class CrossEncoderScorer:
    """
    Cross-encoder for fine-grained relevance scoring.
    Processes query-table pairs jointly to capture token-level interactions.
    """

    def __init__(self, model_name: str = CROSSENCODER_MODEL, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading cross-encoder: {model_name} on {self.device}")
        self.model = CrossEncoder(model_name, device=self.device)

    def _table_to_text(self, table: TableSchema) -> str:
        """Serialize table schema for cross-encoder input."""
        col_strs = []
        for col in table.columns:
            parts = [col["name"], col.get("type", "")]
            desc = col.get("description", "")
            if desc:
                parts.append(f"({desc})")
            col_strs.append(" ".join(filter(None, parts)))

        return f"Table: {table.table_name}. Columns: {', '.join(col_strs)}"

    def score_candidates(
        self,
        query: str,
        candidates: List[Tuple[str, float, TableSchema]],
        include_evidence: bool = False,
        evidence: str = "",
    ) -> List[Tuple[str, float, float, TableSchema]]:
        """
        Score each candidate table against the query using cross-attention.

        Args:
            query: Natural language query
            candidates: List of (key, biencoder_score, TableSchema) from Stage 1
            include_evidence: Whether to append evidence to query
            evidence: BIRD-SQL evidence string

        Returns:
            List of (key, biencoder_score, crossencoder_score, TableSchema)
            sorted by cross-encoder score descending
        """
        query_text = query
        if include_evidence and evidence:
            query_text = f"{query} Context: {evidence}"

        # Build query-table pairs
        pairs = []
        for key, bi_score, table_schema in candidates:
            table_text = self._table_to_text(table_schema)
            pairs.append((query_text, table_text))

        # Score all pairs
        if not pairs:
            return []

        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
        )

        # Combine with metadata
        results = []
        for (key, bi_score, table_schema), ce_score in zip(candidates, scores):
            results.append((key, bi_score, float(ce_score), table_schema))

        # Sort by cross-encoder score
        results.sort(key=lambda x: x[2], reverse=True)
        return results

    def score_columns(
        self,
        query: str,
        table: TableSchema,
        include_evidence: bool = False,
        evidence: str = "",
    ) -> Dict[str, float]:
        """
        Score individual columns within a table against the query.
        Used for column-level pruning within retained tables.

        Returns:
            Dict of column_name -> relevance score
        """
        query_text = query
        if include_evidence and evidence:
            query_text = f"{query} Context: {evidence}"

        pairs = []
        col_names = []
        for col in table.columns:
            col_text = f"Table {table.table_name}, column {col['name']} ({col.get('type', 'TEXT')})"
            desc = col.get("description", "")
            if desc:
                col_text += f": {desc}"
            pairs.append((query_text, col_text))
            col_names.append(col["name"])

        if not pairs:
            return {}

        scores = self.model.predict(pairs, show_progress_bar=False)

        return {name: float(score) for name, score in zip(col_names, scores)}

    def filter_by_threshold(
        self,
        scored_candidates: List[Tuple[str, float, float, TableSchema]],
        alpha: float = ALPHA_DEFAULT,
    ) -> List[Tuple[str, float, float, TableSchema]]:
        """
        Filter candidates by normalized cross-encoder score threshold.

        Normalizes scores to [0, 1] range, then retains candidates above alpha.
        """
        if not scored_candidates:
            return []

        scores = [x[2] for x in scored_candidates]
        min_score = min(scores)
        max_score = max(scores)
        score_range = max_score - min_score

        if score_range == 0:
            # All same score — retain all
            return scored_candidates

        filtered = []
        for key, bi_score, ce_score, table_schema in scored_candidates:
            normalized = (ce_score - min_score) / score_range
            if normalized >= alpha:
                filtered.append((key, bi_score, ce_score, table_schema))

        return filtered
