# Elementwise loops on ARM64

[Issue 239](https://github.com/sofeikov/hotkernels/issues/239) found that NumPy's plain elementwise loops make up about a tenth of a tabular workload, and that on x86-64 every one of them is an AVX2 loop running at the speed of memory, so a kernel has nothing to find there. It asked whether the same holds on ARM64. This document is the answer for the Apple M1 Pro.

Every figure here is ARM64's: Apple M1 Pro, macOS, NumPy 2.5.5, CPython 3.13, Apple clang 21. The survey ran while other work ran on the machine (load average 20 to 32), so single figures are rough. The ratios are steadier, since NumPy and the C are timed in turn. The issue's own figures are x86-64's.

## Summary

- **The float64 comparisons are not at the speed of memory.** `x < y`, `x <= y`, `x == y` and `x != y` on float64 take about 0.34 ns per element at every size, in the caches and beyond them alike, so NumPy's loop, not memory, is the limit. Naive C is 1.3x to 1.8x faster against an array and 2.3x to 3.6x faster against a scalar (`x < 0.5`). Against a scalar NumPy is 3.3x to 4.8x the floor of the bytes it moves. This is the one place in the issue's list with room for a kernel on ARM64.
- **Everything else is at the compiler's speed.** int64 add, subtract, maximum and minimum, float32 and float64 add, multiply and divide, the int64 comparisons, `np.isnan`, and `&`, `|` and `~` on bool are within about 1.1x of naive C from a million elements up. Their distance from the copy floor (1.1x to 1.8x) is the C's as well, so a kernel would have to beat the compiler's loop, not NumPy's.
- **Two smaller gaps, in the caches only.** int64 multiply is 1.32x the C at 65,536 elements (ARM64 has no single vector instruction for it) and 1.06x at a million. Boolean `&` and `|` are 2.1x the C at 65,536 elements and 1.1x at a million. Both are inside the second-level cache, where a call on 65,536 elements takes 3 to 30 µs, and both fade once memory is the limit.

## How it was measured

`uv run survey run --only "ew "`, recorded in [survey/results/apple-m1-pro-elementwise.md](../survey/results/apple-m1-pro-elementwise.md). Each NumPy statement is timed against the naive C loop a compiler is given (`ew_*` in `survey/naive.c`). The C allocates its output on every call, as NumPy does.

The floor is measured on the same run, as `x.copy()` of float64, float32 and bool, scaled by the bytes each operation moves:
- a binary operation on float64 moves three arrays of 8 bytes, 1.5 copies;
- a comparison of two float64 arrays moves 8 + 8 + 1 bytes;
- a comparison with a scalar moves 8 + 1 bytes.

## The float64 comparisons

Nanoseconds per element, NumPy's best time:

| Statement | 65,536 | 1,048,576 | 16,777,216 | NumPy / C at 16,777,216 |
|---|---|---|---|---|
| `x < y`, float64 | 0.346 | 0.350 | 0.348 | 1.26x |
| `x < 0.5`, float64 | 0.346 | 0.341 | 0.339 | 2.31x |
| `x < y`, int64, for comparison | 0.201 | 0.257 | 0.291 | 0.99x |
| `x < 0`, int64, for comparison | 0.111 | 0.106 | 0.152 | 1.01x |
| copy of float64, for scale | 0.127 | 0.147 | 0.183 | |

The same holds for `<=`, `==` and `!=`, to within 1%. The int64 comparisons write the same bool array and follow the size of the data. The float64 ones stay at one time per element whatever the size, which is what a loop limited by its own instructions looks like. The naive C is a plain loop that clang vectorises against a scalar; against an array the C is close to the int64 figures.

The result is a bool array of NumPy's, bit for bit, so a kernel needs no tolerance. NaN compares unequal and unordered, as `fcmeq`, `fcmgt` and `fcmge` already do.

## What it would be worth

Per call, up to the factors above: about 2.3x for a comparison with a scalar on 16 million elements and 3.4x on a million, which is how filters are usually written (`x[x > t]`, `np.where(x < 0.5, ...)`). Across the issue's workload, comparisons were 2.1% of the time on x86-64, and the issue gives no ARM64 profile of it.

The follow-up is [issue 360](https://github.com/sofeikov/hotkernels/issues/360): a kernel for the float64 comparisons on ARM64, with a spec whose oracle is NumPy's bool array.

## The other loops

The rest of the survey's table, at 1,048,576 elements (NumPy against naive C): int64 add 1.02x, subtract 0.96x, multiply 1.06x, maximum 1.05x, minimum 1.00x; float64 add 1.00x, multiply 1.07x, divide 1.10x; float32 add 0.98x, multiply 0.99x, divide 1.01x; int64 comparisons 0.99x to 1.24x; `np.isnan` 1.00x and 1.01x; `&`, `|` and `~` 1.10x to 1.11x. The full table, with every size, is in the result file.
