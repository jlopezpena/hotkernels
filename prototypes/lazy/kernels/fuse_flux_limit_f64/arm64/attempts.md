# fuse_flux_limit_f64 attempts (arm64)

All figures are from an Apple M1 Pro, with the kernel's spec not yet on `main` (`--unlocked`).

## 1. Subtract, multiply, compare, select, eight elements per iteration, overlapping tail

- **Idea:** `fsub`, `fmul`, `fcmgt` against the threshold and `bsl` between the fill value and the fourth array, on four vectors of two per iteration. The mask never leaves its register. Fewer than 8 elements use `fcmp` and `fcsel`. A remainder of 1 to 7 elements is one more block that ends exactly at the end of the arrays, and fewer than 8 elements are done one at a time.
- **check:** pass, 188,668 cases
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** the loop of `fuse_add_scaled_f64`, whose log has the reasons for its shape.

## 2. Non-temporal loads (`ldnp`) in the loop

- **Idea:** as `fuse_add_scaled_f64` attempt 2: `ldnp` reads the same bytes as `ldp`, and the hint lets a loop that streams through its inputs keep up with the memory once the arrays no longer fit the first-level cache.
- **check:** pass
- **compare:** significantly faster, 1.012x [1.008 – 1.017]
- **Kept:** yes
- **Notes:** 65,536: 1.00x, 262,144: 1.05x, 1,048,576: 1.07x, 4,194,304: 1.02x, 16,777,216: 1.01x. Nothing changes below 65,536 elements. The gain is smaller the more arrays the loop reads: 1.2x with two, 1.1x with three.

## 3. A comparison that raises no flag for a NaN

- **Idea:** `fcmgt` raises the invalid-operation flag for a quiet NaN, and the layer then drops the kernel's result and computes the expression with NumPy's calls. `fuse_where_le_f64` compares as `fmax(a, s) == s`, which raises nothing. For `p > lo` the same needs `fmin(p, lo) == lo` and not `p == lo`: four instructions on every vector (`fmin`, two `fcmeq`, `bic`) where `fcmgt` is one. Data with a NaN would then stay the kernel's.
- **check:** pass, 188,668 cases
- **compare:** significantly slower, 0.911x [0.909 – 0.912]
- **Kept:** no
- **Notes:** 0.75x at 4,096 elements, the length a program calls it with, and 0.78x to 0.90x below; level from 16,384, where memory sets the pace. No program of the corpus hands the flux limiter a NaN, so the gain would be on data no program has.

## As it stands

`uv run judge run fuse_flux_limit_f64 --unlocked`: 6.52x over the compiled `naive.c` across the judge's sizes [6.51 – 6.53]. Against NumPy's passes for the same expression, called from Python: 4,096: 6.98x, 65,536: 3.16x, 1,048,576: 3.00x, 16,777,216: 2.47x.
