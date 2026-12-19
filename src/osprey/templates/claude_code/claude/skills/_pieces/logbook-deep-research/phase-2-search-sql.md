### 2d. SQL / structural queries

- Use `sql_query` for structural questions:
  - Counts (`COUNT(*)` of entries matching a tag or author)
  - Date-range groupings (`GROUP BY DATE_TRUNC('day', timestamp)`)
  - JSONB metadata filters
- The query is read-only; it cannot mutate the database.
