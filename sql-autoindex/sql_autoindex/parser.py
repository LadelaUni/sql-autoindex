import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import sqlparse
from sqlparse.sql import Identifier, IdentifierList, Where, Comparison
from sqlparse.tokens import Keyword, DML


@dataclass
class ParsedQuery:
    """Representacion estructurada de una consulta SQL analizada."""
    raw_sql: str
    statement_type: str
    tables: List[str] = field(default_factory=list)
    aliases: Dict[str, str] = field(default_factory=dict)
    where_columns: List[str] = field(default_factory=list)
    join_columns: List[str] = field(default_factory=list)
    order_group_columns: List[str] = field(default_factory=list)


class SQLWorkloadParser:
    """Analizador sintactico de consultas SQL para identificar tablas y columnas candidatas."""

    def parse_query(self, sql: str) -> ParsedQuery:
        cleaned = sqlparse.format(sql.strip(), strip_comments=True)
        parsed = sqlparse.parse(cleaned)
        if not parsed:
            return ParsedQuery(raw_sql=sql, statement_type="UNKNOWN")

        stmt = parsed[0]
        stmt_type = stmt.get_type() or "UNKNOWN"
        pq = ParsedQuery(raw_sql=sql, statement_type=stmt_type.upper())

        if pq.statement_type != "SELECT":
            return pq

        self._extract_tables_and_aliases(cleaned, pq)
        self._extract_join_columns(cleaned, pq)
        self._extract_where_columns(stmt, pq)
        self._extract_order_group_columns(cleaned, pq)

        return pq

    def _resolve_column(self, token_str: str, pq: ParsedQuery) -> Optional[str]:
        token_str = token_str.strip().strip("();,")
        if not token_str or token_str.upper() in {"AND", "OR", "NOT", "NULL", "TRUE", "FALSE"}:
            return None
        if "." in token_str:
            prefix, col = token_str.split(".", 1)
            table = pq.aliases.get(prefix, prefix)
            return f"{table}.{col}"
        if len(pq.tables) == 1:
            return f"{pq.tables[0]}.{token_str}"
        return token_str

    def _extract_tables_and_aliases(self, sql: str, pq: ParsedQuery) -> None:
        pattern = re.compile(
            r"(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*))?",
            re.IGNORECASE,
        )
        reserved = {"WHERE", "ON", "JOIN", "INNER", "LEFT", "RIGHT", "GROUP", "ORDER", "LIMIT", "SET"}
        for match in pattern.finditer(sql):
            table_name = match.group(1)
            alias = match.group(2)
            if table_name not in pq.tables:
                pq.tables.append(table_name)
            if alias and alias.upper() not in reserved:
                pq.aliases[alias] = table_name

    def _extract_join_columns(self, sql: str, pq: ParsedQuery) -> None:
        on_pattern = re.compile(
            r"ON\s+([a-zA-Z0-9_.]+)\s*=\s*([a-zA-Z0-9_.]+)",
            re.IGNORECASE,
        )
        for match in on_pattern.finditer(sql):
            for side in (match.group(1), match.group(2)):
                resolved = self._resolve_column(side, pq)
                if resolved and resolved not in pq.join_columns:
                    pq.join_columns.append(resolved)

    def _extract_where_columns(self, stmt, pq: ParsedQuery) -> None:
        where_clause = None
        for token in stmt.tokens:
            if isinstance(token, Where):
                where_clause = token
                break

        if not where_clause:
            return

        comp_pattern = re.compile(
            r"([a-zA-Z_][a-zA-Z0-9_.]*)\s*(?:=|!=|<>|<=|>=|<|>|IN|LIKE|BETWEEN)",
            re.IGNORECASE,
        )
        for match in comp_pattern.finditer(str(where_clause)):
            resolved = self._resolve_column(match.group(1), pq)
            if resolved and resolved not in pq.where_columns:
                pq.where_columns.append(resolved)

    def _extract_order_group_columns(self, sql: str, pq: ParsedQuery) -> None:
        og_pattern = re.compile(
            r"(?:ORDER|GROUP)\s+BY\s+([a-zA-Z0-9_.,\s]+?)(?:ASC|DESC|LIMIT|HAVING|;|$)",
            re.IGNORECASE,
        )
        for match in og_pattern.finditer(sql):
            cols = match.group(1).split(",")
            for c in cols:
                c_clean = re.sub(r"(?:ASC|DESC)", "", c, flags=re.IGNORECASE).strip()
                resolved = self._resolve_column(c_clean, pq)
                if resolved and resolved not in pq.order_group_columns:
                    pq.order_group_columns.append(resolved)
