"""
Schema graph closure over foreign key paths.
Ensures join-path completeness by promoting bridge tables
via Steiner tree approximation.
Corresponds to Section 4.2 of the paper.
"""

from collections import defaultdict, deque
from typing import Dict, List, Set, Tuple

from data_loader import DatabaseSchema, TableSchema
from config import ALPHA_BRIDGE


class SchemaGraph:
    """
    FK-based schema graph for structural closure.
    Precomputed per database and stored alongside the vector index.
    """

    def __init__(self, db_schema: DatabaseSchema):
        self.db_schema = db_schema
        self.adjacency: Dict[str, Set[str]] = defaultdict(set)
        self.edge_columns: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
        # (table1, table2) -> [(col1, col2), ...]

        self._build_graph()

    def _build_graph(self):
        """Build undirected FK graph from database schema."""
        for t1, c1, t2, c2 in self.db_schema.fk_edges:
            self.adjacency[t1].add(t2)
            self.adjacency[t2].add(t1)
            self.edge_columns[(t1, t2)].append((c1, c2))
            self.edge_columns[(t2, t1)].append((c2, c1))

    def get_neighbors(self, table: str) -> Set[str]:
        """Get tables directly connected via FK."""
        return self.adjacency.get(table, set())

    def shortest_path(self, source: str, target: str) -> List[str]:
        """BFS shortest path between two tables in the FK graph."""
        if source == target:
            return [source]

        visited = {source}
        queue = deque([(source, [source])])

        while queue:
            current, path = queue.popleft()
            for neighbor in self.adjacency.get(current, set()):
                if neighbor == target:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return []  # No path exists

    def steiner_tree_approx(self, terminal_tables: Set[str]) -> Set[str]:
        """
        Approximate Steiner tree connecting all terminal tables.

        Uses a greedy approach: iteratively connect the closest
        unconnected terminal to the growing tree via shortest FK path.
        Bridge tables on these paths are included in the result.

        Returns:
            Set of all tables in the Steiner tree (terminals + bridge tables)
        """
        if len(terminal_tables) <= 1:
            return terminal_tables.copy()

        # Filter to tables that exist in the graph
        valid_terminals = {t for t in terminal_tables if t in self.db_schema.tables}
        if len(valid_terminals) <= 1:
            return valid_terminals

        terminals = list(valid_terminals)
        tree_tables = {terminals[0]}
        remaining = set(terminals[1:])

        while remaining:
            best_path = None
            best_target = None
            best_len = float('inf')

            for target in remaining:
                for tree_node in tree_tables:
                    path = self.shortest_path(tree_node, target)
                    if path and len(path) < best_len:
                        best_len = len(path)
                        best_path = path
                        best_target = target

            if best_path is None:
                # No path found — add remaining terminals without bridges
                tree_tables.update(remaining)
                break

            tree_tables.update(best_path)
            remaining.discard(best_target)

        return tree_tables

    def get_bridge_tables(self, semantic_tables: Set[str]) -> Set[str]:
        """
        Identify bridge tables needed to connect the semantic tables.

        Returns only the NEW tables not already in semantic_tables.
        """
        all_tables = self.steiner_tree_approx(semantic_tables)
        return all_tables - semantic_tables

    def get_fk_columns(self, table: str) -> List[Tuple[str, str, str]]:
        """
        Get all FK columns for a table.

        Returns:
            List of (column_name, ref_table, ref_column)
        """
        fk_cols = []
        for fk in self.db_schema.tables[table].foreign_keys:
            fk_cols.append((fk["column"], fk["ref_table"], fk["ref_column"]))
        return fk_cols

    def get_pk_columns(self, table: str) -> List[str]:
        """Get primary key columns for a table."""
        return self.db_schema.tables[table].primary_keys


def compute_closure(
    db_schema: DatabaseSchema,
    semantic_tables: Set[str],
    column_scores: Dict[str, Dict[str, float]] = None,
    alpha_bridge: float = ALPHA_BRIDGE,
) -> Dict[str, Dict]:
    """
    Compute structural closure over the FK graph.

    For semantic tables: retain all columns above the column threshold.
    For bridge tables: retain only PK columns, FK columns on the
    connecting path, and columns above a relaxed threshold alpha_bridge.

    Args:
        db_schema: Full database schema
        semantic_tables: Tables selected by semantic scoring
        column_scores: Dict of table_name -> {col_name: score}
        alpha_bridge: Relaxed threshold for bridge table columns

    Returns:
        Dict of table_name -> {
            "is_bridge": bool,
            "columns": List[str],  # retained column names
            "schema": TableSchema,
        }
    """
    graph = SchemaGraph(db_schema)
    bridge_tables = graph.get_bridge_tables(semantic_tables)

    result = {}

    # Semantic tables — retain as-is (column filtering applied separately)
    for table_name in semantic_tables:
        if table_name in db_schema.tables:
            result[table_name] = {
                "is_bridge": False,
                "columns": [c["name"] for c in db_schema.tables[table_name].columns],
                "schema": db_schema.tables[table_name],
            }

    # Bridge tables — retain only structural columns + high-scoring ones
    for table_name in bridge_tables:
        if table_name not in db_schema.tables:
            continue

        table = db_schema.tables[table_name]
        retained_cols = set()

        # Always retain PK columns
        retained_cols.update(table.primary_keys)

        # Always retain FK columns on connecting paths
        for fk in table.foreign_keys:
            retained_cols.add(fk["column"])

        # Also retain columns that are FK targets from other tables
        for other_table in db_schema.tables.values():
            for fk in other_table.foreign_keys:
                if fk["ref_table"] == table_name:
                    retained_cols.add(fk["ref_column"])

        # Retain columns above relaxed threshold (if scores available)
        if column_scores and table_name in column_scores:
            for col_name, score in column_scores[table_name].items():
                if score >= alpha_bridge:
                    retained_cols.add(col_name)

        result[table_name] = {
            "is_bridge": True,
            "columns": list(retained_cols),
            "schema": table,
        }

    return result
