# Phase 03 — Data Preprocessing & Partitioning Integrity Report

- **Manifest File:** `rg_spa_175p/SPLIT_MANIFEST.csv`
- **Total Trajectories:** 190
- **Disjointness Assertion:** `PASS` (0 overlapping `cycle_id`s across splits)
- **Trajectory Integrity:** Complete discharge trajectories kept intact ($\Delta t = 1.0	ext{ s}$).

## Partition Summary

| Split | Cycles | Cells |
|---|---:|---|
| `source_test` | 70 | `Dis_RW3` |
| `source_train` | 30 | `Dis_RW3` |
| `target_cal` | 15 | `B1,B2,B3` |
| `target_test` | 75 | `B1,B2,B3,B4,B5` |