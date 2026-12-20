#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DuckDB 1.5.6 rows of tests/tablesample.rs (F45): the word TABLESAMPLE in a literal, a comment
or a quoted identifier is no sample; a real TABLESAMPLE / USING SAMPLE returns a sample (2 rows),
which GQE would not (DataFusion drops it), hence the refusal.

Run (from rust/gqe-cli): experiment/guard/limited.sh --mem 4G -- <duckdb 1.5.6 venv>/bin/python -I
oracle/tablesample_duckdb.py
"""
import duckdb
c=duckdb.connect()
c.execute("CREATE TABLE l AS SELECT * FROM (VALUES (1,10,'a'),(2,20,'b'),(NULL,30,'c'),(3,40,NULL),(1,50,'a'),(4,-1,'d'),(0,60,'e')) v(k,v,s)")
c.execute("CREATE TABLE r AS SELECT * FROM (VALUES (1,'a',1),(1,'a',2),(NULL,'b',3),(3,NULL,4),(5,'x',5),(2,NULL,6)) v(k,s,w)")
for sql in ["SELECT count(*) AS c FROM l WHERE s <> 'TABLESAMPLE (2 ROWS)'","SELECT count(*) AS c FROM l -- TABLESAMPLE (2 ROWS)\n","SELECT count(*) AS c FROM l /* TABLESAMPLE (2 ROWS) */","SELECT count(*) AS \"TABLESAMPLE\" FROM l WHERE k > 1","SELECT count(*) FROM l TABLESAMPLE (2 ROWS)", "SELECT count(*) FROM l USING SAMPLE 2"]:
    print(repr(sql), c.sql(sql).fetchall())
