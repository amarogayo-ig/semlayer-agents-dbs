"""
Stage 1: Coarse filtering via bi-encoder retrieval.
Uses SFR-Embedding-Mistral to embed schema elements and retrieve
top-K candidates via cosine similarity.
Corresponds to Section 4.1, Stage 1 of the paper.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple
from sentence_transformers import SentenceTransformer

from config import BIENCODER_MODEL, STAGE1_TOP_K
from data_loader import DatabaseSchema, TableSchema


class BiEncoderRetriever:
    """
    Bi-encoder retrieval for schema elements.
    Pre-computes embeddings for all tables in a catalog,
    then retrieves top-K candidates for a given query.
    """

    def __init__(self, model_name: str = BIENCODER_MODEL, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading bi-encoder: {model_name} on {self.device}")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.table_embeddings: Dict[str, np.ndarray] = {}  # "db_id::table_name" -> embedding
        self.table_metadata: Dict[str, TableSchema] = {}   # "db_id::table_name" -> schema

    def _table_to_text(self, table: TableSchema) -> str:
        """
        Serialize a table schema into text for embedding.
        Includes table name, column names, types, and descriptions.
        """
        col_strs = []
        for col in table.columns:
            parts = [col["name"], col.get("type", "")]
            desc = col.get("description", "")
            if desc:
                parts.append(desc)
            col_strs.append(" ".join(filter(None, parts)))

        return f"Table: {table.table_name}. Columns: {', '.join(col_strs)}"

    def index_catalog(self, schemas: Dict[str, DatabaseSchema], batch_size: int = 32):
        """
        Pre-compute embeddings for all tables in the catalog.
        This is done offline and stored alongside the vector index.
        """
        keys = []
        texts = []

        for db_id, db_schema in schemas.items():
            for table_name, table_schema in db_schema.tables.items():
                key = f"{db_id}::{table_name}"
                keys.append(key)
                texts.append(self._table_to_text(table_schema))
                self.table_metadata[key] = table_schema

        print(f"Indexing {len(texts)} tables from {len(schemas)} databases...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        for key, emb in zip(keys, embeddings):
            self.table_embeddings[key] = emb

        print(f"Indexed {len(self.table_embeddings)} table embeddings")

    def retrieve(
        self,
        query: str,
        db_id: str,
        top_k: int = STAGE1_TOP_K,
        include_evidence: bool = False,
        evidence: str = "",
    ) -> List[Tuple[str, float, TableSchema]]:
        """
        Retrieve top-K candidate tables for a query within a specific database.

        Args:
            query: Natural language query
            db_id: Database to search within
            top_k: Number of candidates to return
            include_evidence: Whether to append evidence hints to the query
            evidence: BIRD-SQL evidence string

        Returns:
            List of (table_key, score, TableSchema) sorted by relevance
        """
        # Build query text
        query_text = query
        if include_evidence and evidence:
            query_text = f"{query} Context: {evidence}"

        # Encode query
        query_emb = self.model.encode(
            [query_text],
            normalize_embeddings=True,
        )[0]

        # Filter to tables in the target database
        candidates = []
        for key, emb in self.table_embeddings.items():
            if key.startswith(f"{db_id}::"):
                score = float(np.dot(query_emb, emb))
                candidates.append((key, score, self.table_metadata[key]))

        # Sort by score descending, return top-K
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def retrieve_global(
        self,
        query: str,
        top_k: int = STAGE1_TOP_K,
        include_evidence: bool = False,
        evidence: str = "",
    ) -> List[Tuple[str, float, TableSchema]]:
        """
        Retrieve top-K candidate tables across ALL databases.
        Used for the multi-database (global catalog) setting.
        """
        query_text = query
        if include_evidence and evidence:
            query_text = f"{query} Context: {evidence}"

        query_emb = self.model.encode(
            [query_text],
            normalize_embeddings=True,
        )[0]

        # Score all tables
        candidates = []
        for key, emb in self.table_embeddings.items():
            score = float(np.dot(query_emb, emb))
            candidates.append((key, score, self.table_metadata[key]))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]
