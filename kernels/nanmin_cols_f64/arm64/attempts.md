# nanmin_cols_f64 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C for now. No assembly has been tried yet; the one attempt is the C itself.

The naive C carries 32 columns at once, a row at a time, which keeps bottleneck's order within each column and lets clang make vector code of the row. Its speed against bottleneck, from the prototype it was taken from, is in [docs/bottleneck-design.md](../../../docs/bottleneck-design.md#a-prototype): 3.3x to 7.1x at 252 × 4,789 on an Apple M1 Pro. An assembly run starts once `spec.py` and `naive.c` are on `main`; for `nanmin` and `nanmax` the target is NumPy's `np.fmin.reduce`, which is 1.5x faster than this C along axis 0.

## 1. The naive C: 32 columns at a time, a row at a time

- **Idea:** bottleneck reduces one column at a time, each addition (or comparison) waiting for the one before. Carry 32 columns together, one accumulator each, and walk the rows in order: each column keeps bottleneck's order, so the result is the same bits, and the 32 operations of a row are independent, so clang makes NEON code of them.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** from Python at 252 × 4,789 against bottleneck's own call, best of 15, Apple M1 Pro at a load average of 14: see [docs/kernel-findings.md](../../../docs/kernel-findings.md#bottlenecks-nan-aware-reductions).

## 2. First assembly: blocks of up to 32 columns in registers, tiles of rows, no "found" flag

- **Idea:** one accumulator of two columns per vector register, `fcmge` (extreme >= v) and `bit` per vector: two operations where the C has three, since the "found" flag is dropped. A column that ends at +inf is read again at the end, only when the largest result is +inf, and given NaN if it holds no number. Blocks of 32, 16, 8, 4 or 2 columns; the columns left after the blocks of 32 are one block of the smallest size that covers them, ending at the last column and overlapping columns already done (a second pass over the same rows gives the same bits). Rows in tiles of 32 KB, each block of a tile starting from `out`, so a matrix of several blocks is read from memory once.
- **check:** pass
- **compare:** none (first version). `run` at a load average of 16 to 22: 2.76x [2.76 – 2.77] over the naive C over all three tables, 12.0x over NumPy. Default (37 columns) 3.25x, C-ordered 64 columns 2.30x, rolling windows of 64 columns 2.83x.
- **Kept:** yes
- **Notes:** rolling windows run at 0.086 ns per element, about 1.8 vectors a cycle: the two operations per vector on four vector pipes. 37 columns at 16,777,216 elements is 5.2x (the C reads the matrix twice); 64 columns C-ordered from 4,194,304 elements is only 1.43x (943 µs, where 37 columns takes 726 µs for the same bytes).
