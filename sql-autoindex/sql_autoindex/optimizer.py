from dataclasses import dataclass
from typing import Dict, List, Optional

from .parser import SQLWorkloadParser
from .extractor import DatabaseMetadataExtractor, ColumnFeatures
from .model import IndexRecommendationModel


@dataclass
class IndexRecommendation:
    """Recomendacion accionable de creacion de indice B-Tree."""
    table_name: str
    columns: List[str]
    confidence: float
    estimated_storage_mb: float
    ddl_statement: str
    rationale: str


class IndexOptimizer:
    """Orquestador principal de sql-autoindex."""

    def __init__(self, db_uri: str, confidence_threshold: float = 0.65):
        self.db_uri = db_uri
        self.confidence_threshold = confidence_threshold
        self.parser = SQLWorkloadParser()
        self.extractor = DatabaseMetadataExtractor(db_uri)
        self.model = IndexRecommendationModel()

    def train_default_model(self) -> None:
        self.model.train_default()

    def analyze_workload(
        self,
        sql_queries: List[str],
        write_ratios: Optional[Dict[str, float]] = None,
    ) -> List[IndexRecommendation]:
        if not self.model.is_trained:
            self.train_default_model()

        parsed_queries = [self.parser.parse_query(q) for q in sql_queries]
        candidates = self.extractor.extract_features_for_workload(
            parsed_queries, write_ratios=write_ratios
        )

        # Filtrar columnas que ya poseen indice
        unindexed = [c for c in candidates if not c.has_existing_index]
        if not unindexed:
            return []

        vectors = [c.to_feature_vector() for c in unindexed]
        probas = self.model.predict_proba(vectors)

        # Agrupar candidatos aprobados por tabla para soportar indices compuestos
        approved_by_table: Dict[str, List[tuple[ColumnFeatures, float]]] = {}
        for feat, prob in zip(unindexed, probas):
            if prob >= self.confidence_threshold:
                approved_by_table.setdefault(feat.table_name, []).append((feat, float(prob)))

        recommendations: List[IndexRecommendation] = []
        for table_name, items in approved_by_table.items():
            # Ordenar por cardinalidad descendente (regla B-Tree compuesto)
            items.sort(key=lambda x: (x[0].column_cardinality, x[1]), reverse=True)
            selected = items[:2]  # Maximo 2 columnas por indice compuesto recomendado
            cols = [it[0].column_name for it in selected]
            avg_conf = sum(it[1] for it in selected) / len(selected)
            est_mb = round(sum(it[0].index_storage_cost_mb for it in selected), 4)
            idx_name = f"idx_{table_name}_{'_'.join(cols)}"
            ddl = f"CREATE INDEX {idx_name} ON {table_name} ({', '.join(cols)});"
            rationale = (
                f"Alta selectividad ({selected[0][0].column_cardinality:.2%}), "
                f"frecuencia={selected[0][0].query_frequency}, "
                f"filas={selected[0][0].table_row_count}, "
                f"write_ratio={selected[0][0].write_ratio:.2f}."
            )
            recommendations.append(
                IndexRecommendation(
                    table_name=table_name,
                    columns=cols,
                    confidence=round(avg_conf, 4),
                    estimated_storage_mb=est_mb,
                    ddl_statement=ddl,
                    rationale=rationale,
                )
            )

        recommendations.sort(key=lambda r: r.confidence, reverse=True)
        return recommendations

    def close(self) -> None:
        self.extractor.close()
