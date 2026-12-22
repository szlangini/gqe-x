-- LDBC SNB BI read query bi-9 (BI query 9) -- reconstruction, SF10
-- Query text: https://github.com/ldbc/ldbc_snb_bi @ 47dd38b40844ecdb0e42e5a610c369535304786d umbra/queries/bi-9.sql
--   (official Umbra implementation, PostgreSQL dialect); text unchanged except parameter substitution
-- Parameter source: https://datasets.ldbcouncil.org/snb-bi/ldbc-snb-bi-parameters-sf1-to-sf30000.zip :: parameters-sf10/bi-9.csv, first data row (file line 2)
-- Raw parameter row (name:TYPE=value): startDate:DATE=2012-08-29 | endDate:DATE=2012-11-24
-- Substitution (official umbra/queries.py cast_parameter_to_driver_input + str.replace of :name):
--   startDate = '2012-08-29 00:00:00'::date ; endDate = '2012-11-24 00:00:00'::date
/* Q9. Top thread initiators
\set startDate '\'2011-10-01\''::timestamp
\set endDate '\'2011-10-15\''::timestamp
 */
WITH
MPP AS (SELECT RootPostId, count(*) as MessageCount FROM Message WHERE Message.creationDate BETWEEN '2012-08-29 00:00:00'::date AND '2012-11-24 00:00:00'::date GROUP BY RootPostId)
SELECT Person.id AS "person.id"
     , Person.firstName AS "person.firstName"
     , Person.lastName AS "person.lastName"
     , count(Post.id) AS threadCount
     , sum(MPP.MessageCount) AS messageCount
  FROM Person
  JOIN Post_View Post
    ON Person.id = Post.CreatorPersonId
  JOIN MPP
    ON Post.id = MPP.RootPostId
 WHERE Post.creationDate BETWEEN '2012-08-29 00:00:00'::date AND '2012-11-24 00:00:00'::date
 GROUP BY Person.id, Person.firstName, Person.lastName
 ORDER BY messageCount DESC, Person.id
 LIMIT 100
;
