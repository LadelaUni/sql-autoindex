import argparse
import json
from pathlib import Path
from .optimizer import IndexOptimizer


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sql-autoindex",
        description="Recomendador predictivo de indices B-Tree mediante Machine Learning.",
    )
    parser.add_argument("--db-uri", required=True, help="URI de conexion (ej. sqlite:///demo.db)")
    parser.add_argument("--queries-file", required=True, help="Archivo .sql con consultas a analizar")
    parser.add_argument("--threshold", type=float, default=0.65, help="Umbral de confianza [0-1]")
    parser.add_argument("--json", action="store_true", help="Salida estructurada en formato JSON")

    args = parser.parse_args()
    raw_text = Path(args.queries_file).read_text(encoding="utf-8")
    queries = [q.strip() + ";" for q in raw_text.split(";") if q.strip()]

    optimizer = IndexOptimizer(db_uri=args.db_uri, confidence_threshold=args.threshold)
    try:
        recs = optimizer.analyze_workload(queries)
        if args.json:
            payload = [
                {
                    "table": r.table_name,
                    "columns": r.columns,
                    "confidence": r.confidence,
                    "estimated_storage_mb": r.estimated_storage_mb,
                    "ddl": r.ddl_statement,
                    "rationale": r.rationale,
                }
                for r in recs
            ]
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            if not recs:
                print("No se recomendaron nuevos indices para la carga analizada.")
            for r in recs:
                print(f"[{r.confidence:.1%}] {r.ddl_statement}  -- {r.rationale}")
    finally:
        optimizer.close()


if __name__ == "__main__":
    main()
