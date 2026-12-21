# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43c r2: the DuckDB 1.5.6 rows of integer_stddev_arguments_reach_gqe_as_double in
rust/gqe-cli/tests/stddev_checks.rs (the join of two STDDEV outputs; STDDEV_SAMP of a SMALLINT
column), over that test's GROUPS (the inv table; name is w<wh>).

Run: python -I f43c_stddev_join_duckdb.py
"""

import duckdb

GROUPS = [
    (1, 1, 1, [0, 0, 0, 8, None]),
    (1, 1, 2, [1, 9]),
    (1, 2, 1, [2, 4]),
    (1, 2, 2, [0, 0, 0, 0, 0, 5]),
    (2, 1, 1, [0, 0, 10]),
    (2, 1, 2, [0] * 8 + [7]),
    (2, 2, 1, [0, 0]),
    (2, 2, 2, [3]),
    (3, 1, 1, [-2, 6]),
    (3, 1, 2, [-4, 0, 1]),
]

SQL = (
    "SELECT a.wh, a.sd, b.sd AS sd2 FROM (SELECT wh, stddev_samp(q) AS sd FROM inv WHERE moy = 1 "
    "GROUP BY wh) AS a JOIN (SELECT wh, stddev_samp(q) AS sd FROM inv WHERE moy = 2 GROUP BY wh) "
    "AS b ON a.wh = b.wh ORDER BY a.wh"
)

SMALLINT_SQL = (
    "SELECT wh, stddev_samp(q16) AS sd FROM (SELECT wh, CAST(q AS SMALLINT) AS q16 FROM inv) AS d "
    "GROUP BY wh ORDER BY wh"
)


def main():
    assert duckdb.__version__ == "1.5.6", duckdb.__version__
    con = duckdb.connect()
    con.execute("CREATE TABLE inv (wh INTEGER, item INTEGER, moy INTEGER, q INTEGER, name VARCHAR)")
    for wh, item, moy, quantities in GROUPS:
        for q in quantities:
            con.execute("INSERT INTO inv VALUES (?, ?, ?, ?, ?)", [wh, item, moy, q, f"w{wh}"])
    for sql in (SQL, SMALLINT_SQL):
        print(sql)
        for row in con.execute(sql).fetchall():
            print("|".join("NULL" if v is None else repr(v) for v in row))


if __name__ == "__main__":
    main()
