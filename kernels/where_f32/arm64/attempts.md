# where_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), macOS. **Every run is `--unlocked`:** `spec.py` and `naive.c` are new and were written in the same pull request as this kernel, so they are not on `main` for the judge to lock them against, and the judge marks these results as not trustworthy for an agent run for that reason alone. The machine was busy throughout (other agents and CI on the same desktop, load averages of 8 to 16 on ten cores), so the sizes from about 16,384 elements up are noisier than usual. Each entry gives the load average at the time.

Every element is 9 bytes read and 4 written. The naive C is left scalar by clang on this machine (about 0.36 ns per element in the first-level cache).

## 1. Baseline: half blocks of 16 elements, cmtst and tbl to lane masks, bsl, blocks of 32, overlapping last block

- **Idea:** the `where_f64` kernel at the 4-byte width. Sixteen bytes of c are loaded once and made 0xff or 0x00 by `cmtst`; four `tbl` spread each byte over the four bytes of a 32-bit lane, and `bsl` takes each lane from a or b. A block is two such halves, 32 elements, so 128 bytes (one cache line of this core) of each of a, b and out, read with `ldnp` as `where_f64` attempt 2 found best. The elements left after the whole blocks are done by one more block that ends at the end of the buffers; 16 to 31 elements by two half blocks, the second ending at the end; under 16 a scalar loop with `csel`.
- **check:** pass
- **compare:** n/a (first version). `run` (load 11.2): 3.18x [3.17 – 3.18] over naive C overall (half_true 3.25x, mostly_true 3.11x), 9.65x over NumPy.
- **Kept:** yes
- **Notes:** 2.1x at 16, 4.0x at 64, 4.9x to 5.0x from 256 to 4,096 (0.073 ns per element), 2.9x to 3.3x from 16,384 to 1,048,576, 1.7x to 2.3x from 4,194,304 up. Close placement: 1.00x [0.96 – 1.03] of the clear placement overall, the two sizes below 1 (16,384 and 65,536) within the noise of a loaded machine.
