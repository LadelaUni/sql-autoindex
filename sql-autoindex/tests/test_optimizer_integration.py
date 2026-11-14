import sqlite3
from sql_autoindex.optimizer import IndexOptimizer


def test_end_to_end_sqlite_recommendation(tmp_path):
    db_file = tmp_path / "ventas.db"
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE transacciones (
            id INTEGER PRIMARY KEY,
            cliente_id INTEGER,
            estado TEXT,
            monto REAL
        );
    """)
    rows = [(i, i % 4000, "COMPLETADA" if i % 2 == 0 else "PENDIENTE", float(i * 10)) for i in range(1, 25001)]
    cur.executemany("INSERT INTO transacciones VALUES (?, ?, ?, ?);", rows)
    conn.commit()
    conn.close()

    optimizer = IndexOptimizer(db_uri=f"sqlite:///{db_file}", confidence_threshold=0.60)
    queries = [
        "SELECT * FROM transacciones WHERE cliente_id = 120 AND estado = 'COMPLETADA';"
        for _ in range(15)
    ]
    recs = optimizer.analyze_workload(queries, write_ratios={"transacciones": 0.05})
    optimizer.close()

    assert len(recs) >= 1
    top_rec = recs[0]
    assert top_rec.table_name == "transacciones"
    # cliente_id tiene alta selectividad (~4000/25000 = 16%), estado solo 2 valores (0.008%)
    assert "cliente_id" in top_rec.columns
    assert "estado" not in top_rec.columns
    assert top_rec.ddl_statement.startswith("CREATE INDEX")
