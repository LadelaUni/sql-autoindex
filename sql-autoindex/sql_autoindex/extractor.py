import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .parser import ParsedQuery


@dataclass
class ColumnFeatures:
    """Vector de caracteristicas (features) de una columna candidata a indexacion."""
    table_name: str
    column_name: str
    query_cost: float
    column_cardinality: float
    is_join_key: int
    query_frequency: int
    table_row_count: int
    index_storage_cost_mb: float
    write_ratio: float
    has_existing_index: bool = False

    def to_feature_vector(self) -> List[float]:
        return [
            float(self.query_cost),
            float(self.column_cardinality),
            float(self.is_join_key),
            float(self.query_frequency),
            float(self.table_row_count),
            float(self.index_storage_cost_mb),
            float(self.write_ratio),
        ]


class DatabaseMetadataExtractor:
    """Extrae estadisticas, planes de ejecucion y cardinalidad de motores SQLite o PostgreSQL."""

    FEATURE_NAMES = [
        "query_cost",
        "column_cardinality",
        "is_join_key",
        "query_frequency",
        "table_row_count",
        "index_storage_cost_mb",
        "write_ratio",
    ]

    def __init__(self, db_uri: str):
        self.db_uri = db_uri
        self.backend = "postgres" if db_uri.startswith("postgresql") else "sqlite"
        self._conn = self._connect()

    def _connect(self) -> Any:
        if self.backend == "sqlite":
            path = self.db_uri.replace("sqlite:///", "", 1)
            return sqlite3.connect(path)
        import psycopg
        return psycopg.connect(self.db_uri)

    def close(self) -> None:
        if self._conn:
            self._conn.close()

    def get_table_row_count(self, table_name: str) -> int:
        cur = self._conn.cursor()
        if self.backend == "sqlite":
            cur.execute(f"SELECT COUNT(*) FROM {table_name}")
            row = cur.fetchone()
            return int(row[0]) if row else 0
        cur.execute(
            "SELECT reltuples::bigint FROM pg_class WHERE relname = %s",
            (table_name,),
        )
        row = cur.fetchone()
        return max(int(row[0]), 0) if row and row[0] is not None else 0

    def get_column_cardinality(self, table_name: str, column_name: str, row_count: int) -> float:
        if row_count <= 0:
            return 0.0
        cur = self._conn.cursor()
        cur.execute(f"SELECT COUNT(DISTINCT {column_name}) FROM {table_name}")
        distinct_count = int(cur.fetchone()[0])
        return round(min(distinct_count / float(row_count), 1.0), 6)

    def estimate_query_cost(self, sql: str, row_count: int) -> float:
        cur = self._conn.cursor()
        try:
            if self.backend == "sqlite":
                cur.execute(f"EXPLAIN QUERY PLAN {sql}")
                plan_rows = cur.fetchall()
                plan_text = " ".join(str(r) for r in plan_rows).upper()
                if "SCAN" in plan_text and "USING INDEX" not in plan_text:
                    return float(max(row_count * 1.2, 100.0))
                return float(max(row_count * 0.05, 10.0))
            else:
                cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
                plan_json = cur.fetchone()[0]
                return float(plan_json[0]["Plan"]["Total Cost"])
        except Exception:
            return float(max(row_count, 50.0))

    def has_existing_index(self, table_name: str, column_name: str) -> bool:
        cur = self._conn.cursor()
        if self.backend == "sqlite":
            cur.execute(f"PRAGMA index_list('{table_name}')")
            indexes = cur.fetchall()
            for idx in indexes:
                idx_name = idx[1]
                cur.execute(f"PRAGMA index_info('{idx_name}')")
                cols = [r[2] for r in cur.fetchall()]
                if cols and cols[0] == column_name:
                    return True
            return False
        cur.execute(
            """
            SELECT COUNT(*) FROM pg_indexes
            WHERE tablename = %s AND indexdef ILIKE %s
            """,
            (table_name, f"%({column_name}%"),
        )
        return int(cur.fetchone()[0]) > 0

    def estimate_index_storage_mb(self, row_count: int, avg_col_bytes: int = 16) -> float:
        # B-Tree overhead factor ~1.35x + 6 bytes tuple pointer per entry
        total_bytes = row_count * (avg_col_bytes + 6) * 1.35
        return round(total_bytes / (1024.0 * 1024.0), 4)

    def extract_features_for_workload(
        self,
        parsed_queries: List[ParsedQuery],
        write_ratios: Optional[Dict[str, float]] = None,
    ) -> List[ColumnFeatures]:
        write_ratios = write_ratios or {}
        freq_map: Dict[str, int] = {}
        join_set = set()
        sample_sql_map: Dict[str, str] = {}

        for pq in parsed_queries:
            if pq.statement_type != "SELECT":
                continue
            candidates = set(pq.where_columns + pq.join_columns + pq.order_group_columns)
            for col_ref in candidates:
                if "." not in col_ref:
                    continue
                freq_map[col_ref] = freq_map.get(col_ref, 0) + 1
                sample_sql_map.setdefault(col_ref, pq.raw_sql)
            for jcol in pq.join_columns:
                join_set.add(jcol)

        features_list: List[ColumnFeatures] = []
        row_count_cache: Dict[str, int] = {}

        for col_ref, freq in freq_map.items():
            table_name, column_name = col_ref.split(".", 1)
            if table_name not in row_count_cache:
                row_count_cache[table_name] = self.get_table_row_count(table_name)
            row_count = row_count_cache[table_name]
            if row_count == 0:
                continue

            cardinality = self.get_column_cardinality(table_name, column_name, row_count)
            q_cost = self.estimate_query_cost(sample_sql_map[col_ref], row_count)
            storage_mb = self.estimate_index_storage_mb(row_count)
            existing = self.has_existing_index(table_name, column_name)
            w_ratio = write_ratios.get(table_name, 0.15)

            features_list.append(
                ColumnFeatures(
                    table_name=table_name,
                    column_name=column_name,
                    query_cost=q_cost,
                    column_cardinality=cardinality,
                    is_join_key=1 if col_ref in join_set else 0,
                    query_frequency=freq,
                    table_row_count=row_count,
                    index_storage_cost_mb=storage_mb,
                    write_ratio=w_ratio,
                    has_existing_index=existing,
                )
            )
        return features_list
