import pickle
from pathlib import Path
from typing import List, Tuple
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class IndexRecommendationModel:
    """Modelo predictivo supervisado (Random Forest) para evaluar utilidad de indices B-Tree."""

    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=8,
            min_samples_split=4,
            random_state=random_state,
            class_weight="balanced",
        )
        self.is_trained = False

    def generate_synthetic_training_data(
        self, n_samples: int = 1500, seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Genera un dataset sintetico calibrado basado en heuristica DBA de Space-Time Tradeoff."""
        rng = np.random.default_rng(seed)
        query_cost = rng.uniform(5.0, 250000.0, n_samples)
        column_cardinality = rng.uniform(0.0001, 1.0, n_samples)
        is_join_key = rng.integers(0, 2, n_samples)
        query_frequency = rng.integers(1, 200, n_samples)
        table_row_count = rng.integers(50, 2000000, n_samples)
        index_storage_cost_mb = (table_row_count * 22 * 1.35) / (1024.0 * 1024.0)
        write_ratio = rng.uniform(0.01, 0.95, n_samples)

        X = np.column_stack([
            query_cost,
            column_cardinality,
            is_join_key,
            query_frequency,
            table_row_count,
            index_storage_cost_mb,
            write_ratio,
        ])

        # Regla latente con ruido realista:
        # Beneficioso si tabla tiene volumen suficiente, alta selectividad o clave JOIN,
        # frecuencia relevante, y write_ratio no penaliza excesivamente.
        benefit_score = (
            (table_row_count > 5000).astype(float) * 2.0
            + (column_cardinality > 0.08).astype(float) * 2.5
            + (is_join_key == 1).astype(float) * 2.0
            + (query_frequency >= 3).astype(float) * 1.5
            + (query_cost > 1500.0).astype(float) * 1.5
            - (write_ratio > 0.65).astype(float) * 3.0
            - (column_cardinality < 0.01).astype(float) * 4.0
        )
        noise = rng.normal(0, 0.6, n_samples)
        y = ((benefit_score + noise) >= 4.5).astype(int)
        return X, y

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IndexRecommendationModel":
        self.clf.fit(X, y)
        self.is_trained = True
        return self

    def train_default(self) -> "IndexRecommendationModel":
        X, y = self.generate_synthetic_training_data()
        return self.fit(X, y)

    def predict_proba(self, feature_vectors: List[List[float]]) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("El modelo debe entrenarse antes de realizar predicciones.")
        X = np.asarray(feature_vectors, dtype=float)
        return self.clf.predict_proba(X)[:, 1]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.clf, f)

    def load(self, path: str) -> "IndexRecommendationModel":
        with open(path, "rb") as f:
            self.clf = pickle.load(f)
        self.is_trained = True
        return self
