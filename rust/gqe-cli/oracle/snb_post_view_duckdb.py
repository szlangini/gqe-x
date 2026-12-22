#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DuckDB 1.5.6 rows of tests/snb_post_view.rs (F47, SNB bi-9 over the loaded Post_View).

DuckDB holds message and person with creationdate TIMESTAMP, and post_view as the SNB harness
view (snb_benchmark/schema.py POST_VIEW_DDL, the view of the reference database). GQE holds
creationdate as BIGINT microseconds (loader rule L2) and post_view as a table loaded from the
view's rows (design TOOLS-NEXT-765 Q2). The query is bi-9 as packaged (original SQL, the
batch's sql/bi-9.sql), read from test/resource/gqex_tpch_sf0.01/snb/bi-9.sql; its SHA-256 is
checked. The rows are '|'-joined, NULL as "NULL", in DuckDB's order (ORDER BY messageCount DESC,
Person.id orders them totally).

Run (from rust/gqe-cli), offline:
  experiment/guard/limited.sh --mem 8G -- <duckdb 1.5.6 venv>/bin/python -I \
      oracle/snb_post_view_duckdb.py
"""

import hashlib
import pathlib

import duckdb

BI9 = pathlib.Path(__file__).resolve().parents[3] / "test/resource/gqex_tpch_sf0.01/snb/bi-9.sql"
BI9_SHA256 = "02dc687d2b76c76cc6eb4320b674f1c9492c0c8ea4fd14e969ae073f03c02008"

# 2012-08-29 00:00:00 and 2012-11-24 00:00:00 UTC in microseconds: bi-9's DATE bounds.
LO = 1_346_198_400_000_000
HI = 1_353_715_200_000_000
S = 1_000_000

# (creationdate, messageid, rootpostid, creatorpersonid, parentmessageid)
MESSAGE = [
    # Posts (parentmessageid NULL): in the window, on both bounds, and outside it.
    (LO, 10, 10, 1, None),
    (HI, 11, 11, 1, None),
    (LO + 5 * S, 12, 12, 2, None),
    (LO - 1, 13, 13, 2, None),
    (HI + 1, 14, 14, 3, None),
    (LO + 7 * S, 15, 15, 3, None),
    (LO + 9 * S, 16, 16, 4, None),
    (LO + 9 * S, 17, 17, 9, None),
    # Comments (parentmessageid set): they count in MPP, never as a thread.
    (LO + 1 * S, 20, 10, 2, 10),
    (LO + 2 * S, 21, 10, 3, 20),
    (HI + 1, 22, 10, 3, 10),
    (LO + 3 * S, 23, 12, 1, 12),
    (LO - 1, 24, 15, 1, 15),
    (LO + 4 * S, 25, 13, 4, 13),
    (LO + 4 * S, 26, 16, 4, 16),
    (LO + 4 * S, 27, 16, 4, 16),
    (LO + 4 * S, 28, 15, 2, 15),
    # A comment whose creator posts nothing; a comment of a root outside post_view.
    (LO + 6 * S, 29, 99, 5, 98),
]

PERSON = [
    (1, "Ada", "Lovelace"),
    (2, "Bob", "Builder"),
    (3, "Cy", None),
    (4, "Dee", "Dee"),
    (5, "Eve", "E"),
]

POST_VIEW_DDL = (
    "CREATE VIEW post_view AS SELECT creationdate, messageid AS id, imagefile, locationip, "
    "browserused, rootpostlanguage, \"content\", length, creatorpersonid, containerforumid, "
    "locationcountryid FROM message WHERE (parentmessageid IS NULL)"
)


def main() -> None:
    raw = BI9.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BI9_SHA256, "bi-9.sql is not the packaged text"
    sql = raw.decode("utf-8")
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute(
        "CREATE TABLE message (creationdate TIMESTAMP, messageid BIGINT, rootpostid BIGINT, "
        "rootpostlanguage VARCHAR, content VARCHAR, imagefile VARCHAR, locationip VARCHAR, "
        "browserused VARCHAR, length INTEGER, creatorpersonid BIGINT, containerforumid BIGINT, "
        "locationcountryid BIGINT, parentmessageid BIGINT)"
    )
    for c, m, r, p, parent in MESSAGE:
        con.execute(
            "INSERT INTO message VALUES (make_timestamp(?), ?, ?, 'en', 'c', NULL, 'ip', 'b', 1, "
            "?, 7, 8, ?)",
            [c, m, r, p, parent],
        )
    con.execute(
        "CREATE TABLE person (creationdate TIMESTAMP, id BIGINT, firstname VARCHAR, "
        "lastname VARCHAR)"
    )
    for i, f, l in PERSON:
        con.execute("INSERT INTO person VALUES (make_timestamp(?), ?, ?, ?)", [LO, i, f, l])
    con.execute(POST_VIEW_DDL)
    print("version", duckdb.__version__)
    print("columns", [d[0] for d in con.execute(sql).description])
    for row in con.execute(sql).fetchall():
        print("|".join("NULL" if v is None else str(v) for v in row))


if __name__ == "__main__":
    main()
