# sql-autoindex

Librería desacoplada en Python para la **recomendación e indexación predictiva B-Tree en bases de datos relacionales** mediante aprendizaje automático supervisado (*Random Forest Classifier*).

## Características Principales
- **Arquitectura Asíncrona Desacoplada:** Analiza cargas de trabajo (*slow query logs* o lotes de consultas) fuera de línea sin introducir latencia en tiempo real.
- **Extracción Automática de Metadatos:** Calcula costo estimado del plan de ejecución, cardinalidad/selectividad de columnas, claves foráneas (`is_join_key`), volumen de filas, costo de almacenamiento estimado y tasa de escrituras (`write_ratio`).
- **Gestión del Space-Time Tradeoff:** Evita la sobre-indexación rechazando columnas de baja cardinalidad, tablas pequeñas o tablas intensivas en escritura con bajas lecturas.
- **Soporte de Índices Simples y Compuestos:** Genera sentencias `CREATE INDEX` B-Tree listas para aplicar o auditar.

## Instalación
```bash
pip install -e .[dev]
```

## Uso Rápido
```python
from sql_autoindex import IndexOptimizer

optimizer = IndexOptimizer(db_uri="sqlite:///mi_base_datos.db")
optimizer.train_default_model()

queries = [
    "SELECT * FROM facturas WHERE cliente_id = 450 AND fecha_emision >= '2024-01-01';",
]
recommendations = optimizer.analyze_workload(queries)
for rec in recommendations:
    print(rec.ddl_statement, f"(Confianza: {rec.confidence:.2%})")
```

## Ejecución de Pruebas
```bash
pytest -v
```
