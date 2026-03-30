"""
Schema serialization for LLM consumption.
Converts pruned schema into DDL format for the downstream model.
"""

import tiktoken
from typing import Dict, List

from config import TOKENIZER_MODEL
from data_loader import DatabaseSchema, TableSchema

# Initialize tokenizer
_tokenizer = tiktoken.get_encoding(TOKENIZER_MODEL)


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken."""
    return len(_tokenizer.encode(text))


def serialize_table_ddl(
    table: TableSchema,
    retained_columns: List[str] = None,
) -> str:
    """
    Serialize a single table as DDL CREATE TABLE statement.

    Args:
        table: Table schema
        retained_columns: If provided, only include these columns.
                          If None, include all columns.
    """
    if retained_columns is None:
        cols = table.columns
    else:
        retained_set = set(c.lower() for c in retained_columns)
        cols = [c for c in table.columns if c["name"].lower() in retained_set]

    col_defs = []
    for col in cols:
        parts = [f"  {col['name']} {col.get('type', 'TEXT')}"]
        if col["name"] in table.primary_keys:
            parts.append("PRIMARY KEY")
        col_defs.append(" ".join(parts))

    # Add FK constraints
    fk_defs = []
    for fk in table.foreign_keys:
        if retained_columns is None or fk["column"].lower() in set(c.lower() for c in retained_columns):
            fk_defs.append(
                f"  FOREIGN KEY ({fk['column']}) REFERENCES {fk['ref_table']}({fk['ref_column']})"
            )

    all_defs = col_defs + fk_defs
    ddl = f"CREATE TABLE {table.table_name} (\n"
    ddl += ",\n".join(all_defs)
    ddl += "\n);"

    return ddl


def serialize_pruned_schema(
    pruned_tables: Dict[str, Dict],
    db_id: str = None,
) -> str:
    """
    Serialize the full pruned schema as DDL.

    Args:
        pruned_tables: Output of compute_closure or pruner.prune()
            Dict of table_name -> {"columns": [...], "schema": TableSchema, ...}
        db_id: Optional database identifier for header

    Returns:
        Full DDL string for the pruned schema
    """
    parts = []
    if db_id:
        parts.append(f"-- Database: {db_id}")
        parts.append("")

    for table_name, info in pruned_tables.items():
        ddl = serialize_table_ddl(
            table=info["schema"],
            retained_columns=info["columns"],
        )
        parts.append(ddl)
        parts.append("")

    return "\n".join(parts)


def serialize_full_schema(db_schema: DatabaseSchema) -> str:
    """Serialize complete database schema as DDL (no pruning)."""
    parts = [f"-- Database: {db_schema.db_id}", ""]

    for table_name, table in db_schema.tables.items():
        ddl = serialize_table_ddl(table)
        parts.append(ddl)
        parts.append("")

    return "\n".join(parts)


def schema_token_count(
    pruned_tables: Dict[str, Dict] = None,
    db_schema: DatabaseSchema = None,
) -> int:
    """
    Count tokens in a schema (pruned or full).
    Provide either pruned_tables or db_schema.
    """
    if pruned_tables is not None:
        text = serialize_pruned_schema(pruned_tables)
    elif db_schema is not None:
        text = serialize_full_schema(db_schema)
    else:
        raise ValueError("Provide either pruned_tables or db_schema")

    return count_tokens(text)
