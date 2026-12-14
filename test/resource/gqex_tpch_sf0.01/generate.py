"""Generate the TPC-H SF0.01 fixture of the Flight SQL semantics tests.

Run with DuckDB 1.5.6 (tpch extension): python generate.py OUTPUT_DIR. Writes schema.sql and one
parquet file per table (nation, region, supplier, customer, orders, part), with BIGINT keys,
DECIMAL(15, 2) amounts and DATE dates. The expected results in flight_sql_tpch_test.cpp were
computed with DuckDB 1.5.6 over these files.
"""
import duckdb, os, sys
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
c = duckdb.connect()
c.execute("INSTALL tpch; LOAD tpch; CALL dbgen(sf=0.01)")
schema = {
 "nation": "n_nationkey BIGINT NOT NULL, n_name VARCHAR NOT NULL, n_regionkey BIGINT NOT NULL, n_comment VARCHAR NOT NULL",
 "region": "r_regionkey BIGINT NOT NULL, r_name VARCHAR NOT NULL, r_comment VARCHAR NOT NULL",
 "part": "p_partkey BIGINT NOT NULL, p_name VARCHAR NOT NULL, p_mfgr VARCHAR NOT NULL, p_brand VARCHAR NOT NULL, p_type VARCHAR NOT NULL, p_size INTEGER NOT NULL, p_container VARCHAR NOT NULL, p_retailprice DECIMAL(15,2) NOT NULL, p_comment VARCHAR NOT NULL",
 "supplier": "s_suppkey BIGINT NOT NULL, s_name VARCHAR NOT NULL, s_address VARCHAR NOT NULL, s_nationkey BIGINT NOT NULL, s_phone VARCHAR NOT NULL, s_acctbal DECIMAL(15,2) NOT NULL, s_comment VARCHAR NOT NULL",
 "partsupp": "ps_partkey BIGINT NOT NULL, ps_suppkey BIGINT NOT NULL, ps_availqty INTEGER NOT NULL, ps_supplycost DECIMAL(15,2) NOT NULL, ps_comment VARCHAR NOT NULL",
 "customer": "c_custkey BIGINT NOT NULL, c_name VARCHAR NOT NULL, c_address VARCHAR NOT NULL, c_nationkey BIGINT NOT NULL, c_phone VARCHAR NOT NULL, c_acctbal DECIMAL(15,2) NOT NULL, c_mktsegment VARCHAR NOT NULL, c_comment VARCHAR NOT NULL",
 "orders": "o_orderkey BIGINT NOT NULL, o_custkey BIGINT NOT NULL, o_orderstatus VARCHAR NOT NULL, o_totalprice DECIMAL(15,2) NOT NULL, o_orderdate DATE NOT NULL, o_orderpriority VARCHAR NOT NULL, o_clerk VARCHAR NOT NULL, o_shippriority INTEGER NOT NULL, o_comment VARCHAR NOT NULL",
 "lineitem": "l_orderkey BIGINT NOT NULL, l_partkey BIGINT NOT NULL, l_suppkey BIGINT NOT NULL, l_linenumber INTEGER NOT NULL, l_quantity DECIMAL(15,2) NOT NULL, l_extendedprice DECIMAL(15,2) NOT NULL, l_discount DECIMAL(15,2) NOT NULL, l_tax DECIMAL(15,2) NOT NULL, l_returnflag VARCHAR NOT NULL, l_linestatus VARCHAR NOT NULL, l_shipdate DATE NOT NULL, l_commitdate DATE NOT NULL, l_receiptdate DATE NOT NULL, l_shipinstruct VARCHAR NOT NULL, l_shipmode VARCHAR NOT NULL, l_comment VARCHAR NOT NULL",
}
TABLES = ["nation", "region", "supplier", "customer", "orders", "part"]
order = {"nation":"n_nationkey","region":"r_regionkey","part":"p_partkey","supplier":"s_suppkey","partsupp":"ps_partkey, ps_suppkey","customer":"c_custkey","orders":"o_orderkey","lineitem":"l_orderkey, l_linenumber"}
with open(os.path.join(out, "schema.sql"), "w") as f:
    for t, cols in schema.items():
        if t not in TABLES:
            continue
        f.write(f"CREATE TABLE {t} ({cols});\n")
for t, cols in schema.items():
    if t not in TABLES:
        continue
    names = [c.split()[0] for c in cols.split(", ")]
    types = [" ".join(c.split()[1:]).replace(" NOT NULL", "") for c in cols.split(", ")]
    sel = ", ".join(f"CAST({n} AS {ty}) AS {n}" for n, ty in zip(names, types))
    os.makedirs(os.path.join(out, t), exist_ok=True)
    c.execute(f"COPY (SELECT {sel} FROM {t} ORDER BY {order[t]}) TO '{os.path.join(out, t, t + '.parquet')}' (FORMAT parquet, COMPRESSION zstd)")
