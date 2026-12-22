// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

pub mod client;
pub mod collate;
pub mod correlated_names;
pub mod data_bounds;
pub mod date_days;
pub mod date_diff;
pub mod row_in;
pub mod decimal;
pub mod dependent_keys;
pub mod distinct;
pub mod distinct_on;
pub mod division;
pub mod flight_ext;
pub mod folding;
pub mod functions;
pub mod grouping_sets;
pub mod guard;
pub mod intervals;
pub mod join_keys;
pub mod semi_pushdown;
pub mod l2;
pub mod least_greatest;
pub mod lateral;
pub mod materialized;
pub mod left_mark;
pub mod rank;
pub mod recursive;
pub mod regexp;
pub mod sample;
pub mod scaled_compare;
pub mod semi_anti;
pub mod server;
pub mod spatial;
pub mod spatial_polygons;
pub mod sql_dialect;
pub mod stddev_checks;
pub mod string_case;
pub mod subqueries;
mod subquery_join;
pub mod substrait_ext;
pub mod timestamps;
pub mod validate;
pub mod window_filter;

#[cfg(test)]
mod guard_regressions;

/// Generated bindings used only for the `prost::Name` impl; bytes stay opaque.
/// Two modules because cross-package proto refs (`gqe.proto` → `proto`)
/// resolve through `super::super` and need both as crate-root siblings.
pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/proto.rs"));
}
pub mod gqe {
    pub mod proto {
        include!(concat!(env!("OUT_DIR"), "/gqe.proto.rs"));
    }
}
