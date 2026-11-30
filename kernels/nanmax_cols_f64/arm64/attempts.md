# nanmax_cols_f64 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C for now. No assembly has been tried yet; the one attempt is the C itself.

The naive C carries 32 columns at once, a row at a time, which keeps bottleneck's order within each column and lets clang make vector code of the row. Its speed against bottleneck, from the prototype it was taken from, is in [docs/bottleneck-design.md](../../../docs/bottleneck-design.md#a-prototype): 3.3x to 7.1x at 252 × 4,789 on an Apple M1 Pro. An assembly run starts once `spec.py` and `naive.c` are on `main`; for `nanmin` and `nanmax` the target is NumPy's `np.fmin.reduce`, which is 1.5x faster than this C along axis 0.

## 1. The naive C: 32 columns at a time, a row at a time

- **Idea:** bottleneck reduces one column at a time, each addition (or comparison) waiting for the one before. Carry 32 columns together, one accumulator each, and walk the rows in order: each column keeps bottleneck's order, so the result is the same bits, and the 32 operations of a row are independent, so clang makes NEON code of them.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** from Python at 252 × 4,789 against bottleneck's own call, best of 15, Apple M1 Pro at a load average of 14: see [docs/kernel-findings.md](../../../docs/kernel-findings.md#bottlenecks-nan-aware-reductions).

## 2. First assembly: nanmin_cols_f64's attempt 2 with the comparison reversed

- **Idea:** the kernel of [nanmin's attempt 2](../../nanmin_cols_f64/arm64/attempts.md#2-first-assembly-blocks-of-up-to-32-columns-in-registers-tiles-of-rows-no-found-flag): blocks of up to 32 columns in registers, `fcmge` (v >= extreme) and `bit` per vector, no "found" flag (a column at -inf is read again at the end), tiles of 32 KB. Taken first so that nanmin's fast pass is judged again here, against it.
- **check:** pass; a fuzz of my own against bottleneck (20,000 matrices of 1 to 79 columns, steps 1, `cols`, `cols + 3` and `2 cols + 1`, zeros of both signs, quiet and signalling NaNs of both signs, infinities): no difference.
- **compare:** none (first version). `run` at a load average of 7 to 19: 2.77x [2.76 – 2.77] over the naive C, 11.3x over NumPy. Default (37 columns) 3.25x, C-ordered 64 columns 2.31x, rolling windows 2.82x: nanmin's figures.
- **Kept:** yes
