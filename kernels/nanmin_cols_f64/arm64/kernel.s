// size_t nanmin_cols_f64(const double *a, double *out, size_t n, size_t cols, size_t step);
//
// x0 = a, x1 = out, x2 = n, x3 = cols, x4 = step. Element (i, j) of the
// matrix is a[i * step + j], j < cols, for rows = (n - cols) / step + 1 rows
// (none when n < cols: return 0, write nothing). Writes bottleneck's
// nanmin of each column to out and returns cols. cols >= 1, step >= 1.
//
// bottleneck starts each column at +inf and replaces it with each element v,
// in row order, for which v <= extreme. A NaN never compares; among equal
// elements the last wins, which decides the sign of a zero. Here each column
// has an accumulator that starts at +inf and is replaced, row by row, through
// `fcmge` (extreme >= v) and `bit`: the same test in the same order, so the
// same bits. bottleneck's "found" flag is not carried: a column that ends at
// +inf either held a +inf (the answer) or nothing but NaN (the answer is NaN),
// and only such columns are looked at again, at the end.
//
// Columns are taken in blocks of 32, 16, 8, 4 or 2 that sit in the vector
// registers: 16, 8, 4, 2 or 1 accumulators of two columns, v16 up. Whole
// blocks of 32 first; the columns left over are one block of the smallest
// size that covers them, placed to end at the last column, so it may overlap
// columns already done. Doing a column twice over the same rows gives the same
// bits (the second pass ends on the same last element), so the overlap is
// harmless. Under 32 columns, when the covering size is wider than the matrix,
// half of it is placed at the left and the rest covered the same way. One
// column alone is done in the low lane of v16.
//
// The rows are taken in tiles of about TILE_BYTES, so that a matrix whose
// blocks are several is read from memory once: for each tile, each block
// starts from out (from +inf in the first tile), runs over the tile's rows and
// is stored back to out. Taking a column's rows in consecutive runs, each
// starting where the last ended, is the same sequence of tests.
//
// At the end the largest value in out is found; if it is +inf, each column at
// +inf is read again, and a column with no number is given NaN, the positive
// quiet NaN.

// Bytes of rows per tile: a quarter of the first-level data cache.
.set TILE_BYTES, 32768
// Fewest rows in a tile, for rows wider than TILE_BYTES.
.set MIN_TILE_ROWS, 8

// Four vectors at x13 + \off compared with accumulators v\a to v\d; each
// accumulator lane takes the element when the accumulator is >= it.
.macro QUAD off, a, b, c, d
    ldp     q0, q1, [x13, #\off]
    ldp     q2, q3, [x13, #(\off + 32)]
    fcmge   v4.2d, v\a\().2d, v0.2d
    fcmge   v5.2d, v\b\().2d, v1.2d
    fcmge   v6.2d, v\c\().2d, v2.2d
    fcmge   v7.2d, v\d\().2d, v3.2d
    bit     v\a\().16b, v0.16b, v4.16b
    bit     v\b\().16b, v1.16b, v5.16b
    bit     v\c\().16b, v2.16b, v6.16b
    bit     v\d\().16b, v3.16b, v7.16b
.endm

// Block of \v accumulators (2 * \v columns) at column x15, over the x10 rows
// of the tile at x11. Starts from +inf in the first tile (x8 = 0) and from
// out otherwise; stores to out and goes back to choose the next block.
.macro BLOCK v
    add     x16, x1, x15, lsl #3
    add     x13, x11, x15, lsl #3
    mov     x14, x10
    cbnz    x8, 1f
    dup     v16.2d, x9
.if \v >= 2
    mov     v17.16b, v16.16b
.endif
.if \v >= 4
    mov     v18.16b, v16.16b
    mov     v19.16b, v16.16b
.endif
.if \v >= 8
    mov     v20.16b, v16.16b
    mov     v21.16b, v16.16b
    mov     v22.16b, v16.16b
    mov     v23.16b, v16.16b
.endif
.if \v >= 16
    mov     v24.16b, v16.16b
    mov     v25.16b, v16.16b
    mov     v26.16b, v16.16b
    mov     v27.16b, v16.16b
    mov     v28.16b, v16.16b
    mov     v29.16b, v16.16b
    mov     v30.16b, v16.16b
    mov     v31.16b, v16.16b
.endif
    b       2f
1:
.if \v == 1
    ldr     q16, [x16]
.else
    ldp     q16, q17, [x16]
.endif
.if \v >= 4
    ldp     q18, q19, [x16, #32]
.endif
.if \v >= 8
    ldp     q20, q21, [x16, #64]
    ldp     q22, q23, [x16, #96]
.endif
.if \v >= 16
    ldp     q24, q25, [x16, #128]
    ldp     q26, q27, [x16, #160]
    ldp     q28, q29, [x16, #192]
    ldp     q30, q31, [x16, #224]
.endif
2:
.if \v == 1
    ldr     q0, [x13]
    fcmge   v4.2d, v16.2d, v0.2d
    bit     v16.16b, v0.16b, v4.16b
.elseif \v == 2
    ldp     q0, q1, [x13]
    fcmge   v4.2d, v16.2d, v0.2d
    fcmge   v5.2d, v17.2d, v1.2d
    bit     v16.16b, v0.16b, v4.16b
    bit     v17.16b, v1.16b, v5.16b
.else
    QUAD    0, 16, 17, 18, 19
.endif
.if \v >= 8
    QUAD    64, 20, 21, 22, 23
.endif
.if \v >= 16
    QUAD    128, 24, 25, 26, 27
    QUAD    192, 28, 29, 30, 31
.endif
    add     x13, x13, x6
    subs    x14, x14, #1
    b.ne    2b
.if \v == 1
    str     q16, [x16]
.else
    stp     q16, q17, [x16]
.endif
.if \v >= 4
    stp     q18, q19, [x16, #32]
.endif
.if \v >= 8
    stp     q20, q21, [x16, #64]
    stp     q22, q23, [x16, #96]
.endif
.if \v >= 16
    stp     q24, q25, [x16, #128]
    stp     q26, q27, [x16, #160]
    stp     q28, q29, [x16, #192]
    stp     q30, q31, [x16, #224]
.endif
    b       Lsel
.endm

    .text
    .globl  _nanmin_cols_f64
    .p2align 2
_nanmin_cols_f64:
    subs    x5, x2, x3
    b.lo    Lnone
    udiv    x5, x5, x4
    add     x5, x5, #1              // x5 = rows
    lsl     x6, x4, #3              // x6 = bytes from one row to the next
    mov     x7, #TILE_BYTES
    udiv    x7, x7, x6
    mov     x16, #MIN_TILE_ROWS
    cmp     x7, x16
    csel    x7, x7, x16, hs         // x7 = rows per tile
    mov     x9, #0x7ff0000000000000 // +inf
    mov     x8, #0                  // x8 = first row of the tile
    mov     x11, x0                 // x11 = address of that row

Ltile:
    sub     x10, x5, x8
    cmp     x10, x7
    csel    x10, x10, x7, lo        // x10 = rows in this tile
    mov     x12, #0                 // x12 = columns done in this tile
    cmp     x3, #1
    b.eq    Lcol1

// Choose the next block: x15 = its first column, x12 moves past it.
Lsel:
    subs    x16, x3, x12            // columns left
    b.eq    Lnext_tile
    cmp     x16, #32
    b.hs    Lwhole32
    // x17 = smallest of 2, 4, 8, 16, 32 that is >= the columns left
    sub     x17, x16, #1
    orr     x17, x17, #1
    clz     x17, x17
    mov     x14, #64
    sub     x14, x14, x17
    mov     x17, #1
    lsl     x17, x17, x14
    cmp     x17, x3
    b.hi    Lhalf
    sub     x15, x3, x17            // ends at the last column
    mov     x12, x3
    b       Ldispatch
Lhalf:
    lsr     x17, x17, #1            // wider than the matrix: half, at the left
    mov     x15, x12
    add     x12, x12, x17
Ldispatch:
    cmp     x17, #16
    b.eq    Lblock8
    b.hi    Lblock16
    cmp     x17, #4
    b.eq    Lblock2
    b.hi    Lblock4
    b       Lblock1
Lwhole32:
    mov     x15, x12
    add     x12, x12, #32
Lblock16:
    BLOCK   16
Lblock8:
    BLOCK   8
Lblock4:
    BLOCK   4
Lblock2:
    BLOCK   2
Lblock1:
    BLOCK   1

// One column: the low lane of v16.
Lcol1:
    mov     x13, x11
    mov     x14, x10
    fmov    d16, x9
    cbz     x8, 2f
    ldr     d16, [x1]
2:
    ldr     d0, [x13]
    fcmge   d4, d16, d0
    bit     v16.8b, v0.8b, v4.8b
    add     x13, x13, x6
    subs    x14, x14, #1
    b.ne    2b
    str     d16, [x1]

Lnext_tile:
    add     x8, x8, x10
    madd    x11, x10, x6, x11
    cmp     x8, x5
    b.lo    Ltile

// Is any result +inf? The results are never NaN, so the largest says.
    cmp     x3, #1
    b.eq    Lmax1
    add     x17, x1, x3, lsl #3     // end of out
    ldur    q0, [x17, #-16]
    mov     v1.16b, v0.16b
    mov     v2.16b, v0.16b
    mov     v3.16b, v0.16b
    mov     x13, x1
    sub     x14, x17, #64
1:
    cmp     x13, x14
    b.hi    2f
    ld1     {v4.2d, v5.2d, v6.2d, v7.2d}, [x13], #64
    fmax    v0.2d, v0.2d, v4.2d
    fmax    v1.2d, v1.2d, v5.2d
    fmax    v2.2d, v2.2d, v6.2d
    fmax    v3.2d, v3.2d, v7.2d
    b       1b
2:
    sub     x14, x17, #16
3:
    cmp     x13, x14
    b.hs    4f
    ldr     q4, [x13], #16
    fmax    v0.2d, v0.2d, v4.2d
    b       3b
4:
    fmax    v0.2d, v0.2d, v1.2d
    fmax    v2.2d, v2.2d, v3.2d
    fmax    v0.2d, v0.2d, v2.2d
    fmaxp   d0, v0.2d
    fmov    x16, d0
    cmp     x16, x9
    b.eq    Lfix
    mov     x0, x3
    ret
Lmax1:
    ldr     x16, [x1]
    cmp     x16, x9
    b.eq    Lfix
    mov     x0, x3
    ret

// Some column ended at +inf: give NaN to each such column with no number.
Lfix:
    mov     x12, #0
5:
    ldr     x16, [x1, x12, lsl #3]
    cmp     x16, x9
    b.ne    7f
    add     x13, x0, x12, lsl #3
    mov     x14, x5
6:
    ldr     d0, [x13]
    fcmp    d0, d0
    b.vc    7f                      // ordered: a number, +inf stands
    add     x13, x13, x6
    subs    x14, x14, #1
    b.ne    6b
    mov     x16, #0x7ff8000000000000
    str     x16, [x1, x12, lsl #3]
7:
    add     x12, x12, #1
    cmp     x12, x3
    b.lo    5b
    mov     x0, x3
    ret

Lnone:
    mov     x0, #0
    ret
