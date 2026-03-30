"""
BIRD-SQL data loading and ground truth schema extraction.
Loads queries, extracts ground-truth tables/columns from gold SQL,
and provides schema metadata for all databases.
"""

import json
import os
import random
import sqlite3
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from config import BIRD_DB_DIR, BIRD_DEV_JSON, NUM_EVAL_QUERIES, RANDOM_SEED


@dataclass
class TableSchema:
    """Schema metadata for a single table."""
    db_id: str
    table_name: str
    columns: List[Dict[str, str]]  # [{"name": ..., "type": ..., "description": ...}]
    primary_keys: List[str] = field(default_factory=list)
    foreign_keys: List[Dict[str, str]] = field(default_factory=list)
    # FK format: {"column": ..., "ref_table": ..., "ref_column": ...}


@dataclass
class DatabaseSchema:
    """Full schema for a single database."""
    db_id: str
    tables: Dict[str, TableSchema]  # table_name -> TableSchema
    fk_edges: List[Tuple[str, str, str, str]] = field(default_factory=list)
    # (table1, col1, table2, col2)


@dataclass
class EvalQuery:
    """A single evaluation query from BIRD-SQL."""
    question_id: int
    db_id: str
    question: str
    gold_sql: str
    evidence: str  # BIRD-SQL evidence field (disambiguation hints)
    gold_tables: Set[str] = field(default_factory=set)
    gold_columns: Set[Tuple[str, str]] = field(default_factory=set)
    # (table_name, column_name)


def load_database_schema(db_id: str, db_dir: str = BIRD_DB_DIR) -> DatabaseSchema:
    """
    Load schema from a BIRD-SQL SQLite database.
    Extracts tables, columns, types, PKs, and FKs.
    """
    db_path = os.path.join(db_dir, db_id, f"{db_id}.sqlite")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    tables = {}
    fk_edges = []

    # Get all tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    table_names = [row[0] for row in cursor.fetchall()]

    for table_name in table_names:
        # Get column info
        cursor.execute(f"PRAGMA table_info('{table_name}')")
        columns = []
        primary_keys = []
        for row in cursor.fetchall():
            col = {
                "name": row[1],
                "type": row[2] or "TEXT",
                "notnull": bool(row[3]),
                "default": row[4],
            }
            columns.append(col)
            if row[5]:  # pk flag
                primary_keys.append(row[1])

        # Get foreign keys
        cursor.execute(f"PRAGMA foreign_key_list('{table_name}')")
        foreign_keys = []
        for row in cursor.fetchall():
            fk = {
                "column": row[3],       # from column
                "ref_table": row[2],     # to table
                "ref_column": row[4],    # to column
            }
            foreign_keys.append(fk)
            fk_edges.append((table_name, row[3], row[2], row[4]))

        tables[table_name] = TableSchema(
            db_id=db_id,
            table_name=table_name,
            columns=columns,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
        )

    conn.close()
    return DatabaseSchema(db_id=db_id, tables=tables, fk_edges=fk_edges)


def extract_ground_truth_from_sql(sql: str, db_schema: DatabaseSchema) -> Tuple[Set[str], Set[Tuple[str, str]]]:
    """
    Extract referenced tables and columns from a gold SQL query.
    Uses regex-based parsing matched against the known schema.
    """
    sql_upper = sql.upper()
    sql_normalized = re.sub(r'\s+', ' ', sql).strip()

    known_tables = {t.lower(): t for t in db_schema.tables.keys()}
    known_columns = {}  # lowercase col -> set of (table, col)
    for tname, tschema in db_schema.tables.items():
        for col in tschema.columns:
            key = col["name"].lower()
            if key not in known_columns:
                known_columns[key] = set()
            known_columns[key].add((tname, col["name"]))

    gold_tables = set()
    gold_columns = set()

    # Extract table references (FROM, JOIN clauses)
    # Handle aliases: FROM table_name AS alias, FROM table_name alias
    table_pattern = r'(?:FROM|JOIN)\s+[`"\']?(\w+)[`"\']?(?:\s+(?:AS\s+)?(\w+))?'
    aliases = {}  # alias -> real table name

    for match in re.finditer(table_pattern, sql_normalized, re.IGNORECASE):
        table_ref = match.group(1).lower()
        alias = match.group(2)

        if table_ref in known_tables:
            real_name = known_tables[table_ref]
            gold_tables.add(real_name)
            if alias:
                aliases[alias.lower()] = real_name

    # Extract column references
    # Look for alias.column or table.column patterns
    col_pattern = r'(\w+)\.(\w+)'
    for match in re.finditer(col_pattern, sql_normalized):
        qualifier = match.group(1).lower()
        col_name = match.group(2).lower()

        # Resolve qualifier to table name
        table_name = None
        if qualifier in aliases:
            table_name = aliases[qualifier]
        elif qualifier in known_tables:
            table_name = known_tables[qualifier]

        if table_name and col_name in [c["name"].lower() for c in db_schema.tables[table_name].columns]:
            real_col = next(c["name"] for c in db_schema.tables[table_name].columns
                          if c["name"].lower() == col_name)
            gold_columns.add((table_name, real_col))

    # Also find unqualified columns and match to gold tables
    # Remove string literals and subqueries for cleaner parsing
    sql_clean = re.sub(r"'[^']*'", "''", sql_normalized)
    sql_clean = re.sub(r'"[^"]*"', '""', sql_clean)

    tokens = re.findall(r'\b\w+\b', sql_clean)
    for token in tokens:
        token_lower = token.lower()
        if token_lower in known_columns:
            candidates = known_columns[token_lower]
            # Match to tables already identified as gold
            for tname, cname in candidates:
                if tname in gold_tables:
                    gold_columns.add((tname, cname))

    return gold_tables, gold_columns


def load_eval_queries(
    dev_json: str = BIRD_DEV_JSON,
    db_dir: str = BIRD_DB_DIR,
    num_queries: int = NUM_EVAL_QUERIES,
    seed: int = RANDOM_SEED,
) -> Tuple[List[EvalQuery], Dict[str, DatabaseSchema]]:
    """
    Load BIRD-SQL dev queries and sample for evaluation.
    Prefers the pre-sampled file (dev_sample_1000.json) created by setup_data.py
    for reproducibility. Falls back to sampling from the full dev set.

    Returns:
        queries: List of EvalQuery with ground-truth tables/columns
        schemas: Dict of db_id -> DatabaseSchema for all referenced databases
    """
    # Prefer pre-sampled file for reproducibility
    sample_file = os.path.join(os.path.dirname(dev_json), "dev_sample_1000.json")
    if os.path.exists(sample_file):
        print(f"Loading pre-sampled queries from {sample_file}")
        with open(sample_file, "r") as f:
            data = json.load(f)
    else:
        print(f"No sample file found, sampling {num_queries} from {dev_json}")
        with open(dev_json, "r") as f:
            data = json.load(f)
        random.seed(seed)
        if len(data) > num_queries:
            data = random.sample(data, num_queries)

    # Load schemas for all referenced databases
    db_ids = set(item["db_id"] for item in data)
    schemas = {}
    for db_id in db_ids:
        try:
            schemas[db_id] = load_database_schema(db_id, db_dir)
        except Exception as e:
            print(f"Warning: Could not load schema for {db_id}: {e}")

    # Build evaluation queries
    queries = []
    for i, item in enumerate(data):
        db_id = item["db_id"]
        if db_id not in schemas:
            continue

        gold_sql = item.get("SQL", item.get("sql", ""))
        gold_tables, gold_columns = extract_ground_truth_from_sql(
            gold_sql, schemas[db_id]
        )

        queries.append(EvalQuery(
            question_id=item.get("question_id", i),
            db_id=db_id,
            question=item["question"],
            gold_sql=gold_sql,
            evidence=item.get("evidence", ""),
            gold_tables=gold_tables,
            gold_columns=gold_columns,
        ))

    print(f"Loaded {len(queries)} evaluation queries across {len(schemas)} databases")
    return queries, schemas


def get_all_schemas(db_dir: str = BIRD_DB_DIR) -> Dict[str, DatabaseSchema]:
    """Load schemas for all databases in the directory."""
    schemas = {}
    for db_id in os.listdir(db_dir):
        db_path = os.path.join(db_dir, db_id, f"{db_id}.sqlite")
        if os.path.exists(db_path):
            try:
                schemas[db_id] = load_database_schema(db_id, db_dir)
            except Exception as e:
                print(f"Warning: Could not load {db_id}: {e}")
    return schemas
