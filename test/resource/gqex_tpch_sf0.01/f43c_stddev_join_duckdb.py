# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43c r2: the DuckDB 1.5.6 rows of the join of two STDDEV outputs in
rust/gqe-cli/tests/stddev_checks.rs (integer_stddev_arguments_reach_gqe_as_double), over that
test's GROUPS (the inv table; name is w<wh>).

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


def main():
    assert duckdb.__version__ == "1.5.6", duckdb.__version__
    con = duckdb.connect()
    con.execute("CREATE TABLE inv (wh INTEGER, item INTEGER, moy INTEGER, q INTEGER, name VARCHAR)")
    for wh, item, moy, quantities in GROUPS:
        for q in quantities:
            con.execute("INSERT INTO inv VALUES (?, ?, ?, ?, ?)", [wh, item, moy, q, f"w{wh}"])
    for row in con.execute(SQL).fetchall():
        print("|".join("NULL" if v is None else repr(v) for v in row))


if __name__ == "__main__":
    main()
