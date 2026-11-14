from sql_autoindex.parser import SQLWorkloadParser


def test_parse_select_with_where_and_join():
    parser = SQLWorkloadParser()
    sql = """
    SELECT f.id, c.nombre
    FROM facturas f
    JOIN clientes c ON f.cliente_id = c.id
    WHERE f.estado = 'PAGADA' AND f.fecha >= '2024-01-01'
    ORDER BY f.fecha DESC;
    """
    pq = parser.parse_query(sql)
    assert pq.statement_type == "SELECT"
    assert "facturas" in pq.tables
    assert "clientes" in pq.tables
    assert "facturas.cliente_id" in pq.join_columns
    assert "facturas.estado" in pq.where_columns
    assert "facturas.fecha" in pq.where_columns
    assert "facturas.fecha" in pq.order_group_columns
