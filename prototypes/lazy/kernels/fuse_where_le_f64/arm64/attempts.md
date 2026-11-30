# fuse_where_le_f64 attempts (arm64)

All figures are from an Apple M1 Pro, with the kernel's spec not yet on `main` (`--unlocked`). The kernel was written on x86-64 for [issue 317](https://github.com/sofeikov/hotkernels/issues/317) and built from its `naive.c` here until this run.

The compiled C is a scalar loop on ARM64: clang compiles `islessequal` to `fcmp`, the quiet scalar comparison, and does not vectorise the selection. So the C raises no flag for a NaN, and runs one element at a time.

## 1. A quiet comparison as `fmax` and `fcmeq`, `bsl`, eight elements per iteration

- **Idea:** the loop of `fuse_flux_limit_f64`, with the comparison made so that it raises no flag. ARM64 has no quiet vector comparison for an order: `fcmge` and `fcmgt` raise the invalid-operation flag for a quiet NaN (checked on the M1 Pro with `fetestexcept` after `vcgeq_f64`; `fcmeq` does not), and the layer drops a result whose kernel raised a flag NumPy would not have reported. `a <= s` is `fmax(a, s) == s`: the maximum is `s` exactly when `a` is at most `s`, a pair of zeros of either sign compares equal under `fcmeq`, and a NaN of `a` or of `s` makes the maximum a NaN, equal to nothing. `fmax` and `fcmeq` raise the flag only for a signalling NaN. Then `bsl` between `b` and `c`, four vectors of two per iteration, every load of a block before its store. A remainder of 1 to 7 elements is one more block that ends exactly at the end of the arrays; fewer than 8 elements are done one at a time with `fcmp` and `fcsel ... ls`, which is false for an unordered pair.
- **check:** pass, 114,502 cases
- **compare:** n/a (first version). `run`: 1.61x [1.60 – 1.62] overall against `naive.c`; 4,096 elements, the length of a block of a program: 702.5 ns against 1.4 µs, 2.02x; 65,536: 1.40x; 1,048,576: 1.24x; 16,777,216: 1.22x. Against NumPy's two calls from Python, 5.85x at 4,096 and 1.80x at 16,777,216.
- **Kept:** yes
- **Notes:** with the output 16 bytes behind its input the loop is level with itself clear of it at every size but 1,048,576, where it is 0.90x (489.6 µs against 442.0 µs) and still 1.27x the C there. The layer's test that a selection of data with a NaN raises nothing now holds on ARM64 as well as on x86-64.

## 2. Non-temporal loads (`ldnp`) in the loop

- **Idea:** as `fuse_flux_limit_f64` attempt 2: `ldnp` reads the same bytes as `ldp`, and the hint lets a loop that streams through its inputs keep up with memory once the arrays leave the first-level cache.
- **check:** pass
- **compare:** significantly faster, 1.016x [1.013 – 1.020]
- **Kept:** yes
- **Notes:** level up to 65,536 elements; 262,144: 1.07x, 1,048,576: 1.08x, 4,194,304: 1.04x, 16,777,216: 1.01x.

## As it stands

`uv run judge run fuse_where_le_f64 --unlocked`: 1.68x over the compiled `naive.c` across the judge's sizes [1.68 – 1.68]; 4,096: 2.02x, 1,048,576: 1.45x, 16,777,216: 1.23x. Against NumPy's two calls from Python: 4,096: 5.86x, 1,048,576: 2.29x, 16,777,216: 1.81x. With the output 16 bytes behind its input it is level with itself clear of it or ahead (1.07x overall).
