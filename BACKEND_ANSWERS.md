# Backend Questions

## 1. SQL Optimization (`status = 'active'` + `created_at`)

Use a composite index `(status, created_at)` — equality column first, range/sort column
second, so the planner can filter and order using the same index. If `'active'` rows are
a small fraction of the table, a partial index is even better:

```sql
CREATE INDEX ON orders (created_at) WHERE status = 'active';
```

Smaller, cheaper to maintain, and more selective — a plain index on `status` alone is
often useless since that column usually has low cardinality. Avoid stacking extra
indexes beyond what queries actually need: each one slows down `INSERT`/`UPDATE`/`DELETE`,
adds storage/maintenance overhead, and can even mislead the planner into a worse plan, so
only add what `EXPLAIN` shows is actually used.

**Validation**: run `EXPLAIN (ANALYZE, BUFFERS)` before and after — confirm the plan
switches from `Seq Scan` to `Index Scan`, and compare actual execution time at realistic
data volume.

## 2. JSONB vs. Normalized Model

Use JSONB when data is semi-structured or its shape varies per row (avoids sparse
null-filled columns or a painful EAV table); use a normalized model when you need
constraints, foreign keys, or cross-row aggregation.

- **Pros**: no migrations for new fields, handles nested/variable data well, still
  indexable (GIN).
- **Cons**: no integrity enforcement inside the JSON (pushed to app code), inconsistent
  shapes possible across rows, worse for joins/aggregates than real columns.
- **Example**: a `products` table — keep `id`, `name`, `price`, `category_id` as columns,
  but put category-specific attributes (screen size for TVs, shoe size for footwear) in
  an `attributes JSONB` column with a GIN index.
