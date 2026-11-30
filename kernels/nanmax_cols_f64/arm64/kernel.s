// size_t nanmax_cols_f64(const double *a, double *out, size_t n, size_t cols, size_t step);
//
// x0 = a, x1 = out, x2 = n, x3 = cols, x4 = step. Element (i, j) of the
// matrix is a[i * step + j], j < cols, for rows = (n - cols) / step + 1 rows
// (none when n < cols: return 0, write nothing). Writes bottleneck's
// nanmax of each column to out and returns cols. cols >= 1, step >= 1.
//
// nanmin_cols_f64's kernel with every comparison reversed; its header says
// more about each part.
//
// bottleneck starts each column at -inf and replaces it with each element v,
// in row order, for which v >= extreme. A NaN never compares; among equal
// elements the last wins, which decides the sign of a zero. The kernel makes
// two passes, the second only when the first's results say so.
//
// One row is a copy, each NaN made the positive quiet NaN.
//
// The fast pass takes each column's `fmaxnm` from its element in row 0: one
// instruction per vector of two columns. It ignores a quiet NaN (a NaN in row
// 0 acts as -inf would) and gives the same value as bottleneck, so the same
// bits, except where they can differ:
//   +0.0   `fmaxnm` takes +0.0 as above -0.0 in either order, where
//          bottleneck keeps the last zero. A result of -0.0 means no +0.0
//          was in the column, and is right; +0.0 may be wrong.
//   -inf   the column held -inf and otherwise only NaN: the answer.
//   NaN    the column held nothing but NaN, or a signalling NaN, which
//          `fmaxnm` makes a quiet NaN.
// If any result is one of these, the exact pass runs every block of columns
// that has one again, from -inf over all the rows: `fcmge` (v >= extreme) and
// `bit`, bottleneck's test in its order, so its bits. Its results are never
// NaN; a column it leaves at -inf is read again at the end, and given NaN, the
// positive quiet NaN, if it holds no number.
//
// Columns are taken in blocks of 32, 16, 8, 4 or 2 that sit in the vector
// registers: 16, 8, 4, 2 or 1 accumulators of two columns, v16 up. Whole
// blocks of 32 first; the columns left over are one block of the smallest
// size that covers them, placed to end at the last column, so it may overlap
// columns already done. Doing a column twice over the same rows gives the same
// bits in either pass, so the overlap is harmless. Under 32 columns, when the
// covering size is wider than the matrix, half of it is placed at the left
// and the rest covered the same way. One column alone is done in the low lane
// of v16.
//
// The fast pass takes the rows in tiles of about TILE_BYTES (SMALL_TILE_BYTES
// for a matrix larger than the caches), so that a matrix whose blocks are
// several is read from memory once: for each tile, each block starts from out
// (from row 0 in the first tile), runs over the tile's rows and is stored back
// to out. The exact pass takes all the rows as one tile; taking a column's
// rows in consecutive runs would give the same bits as well. For a matrix
// larger than the caches the blocks of 32 and 16 columns load with `ldnp`.
//
// A signalling NaN is the one case the results of the fast pass cannot show:
// `fmaxnm` makes it a quiet NaN, and the next `fmaxnm` of that with a number
// is the number, so the column's maximum so far is lost. It is the only thing
// in the fast pass that raises FPSR's invalid-operation flag (IOC), so FPSR is
// read after the fast pass and a raised IOC sends the whole matrix to the
// exact pass. A flag the caller left set is cleared first and set again on
// return, so flags are only ever added. A matrix of fewer than
// FAST_MIN_ELEMENTS elements, or with an unusual FPCR (flush-to-zero, default
// NaN), goes to the exact pass directly.
//
// Registers through both passes: x5 rows, x6 bytes from row to row, x7 rows
// per tile in the fast pass and +0.0's bits after it, x8 first row of the
// tile, x9 -inf's bits, x10 rows in the tile, x11 the tile's first row, x12
// columns done in the tile, x15 the block's first column, x4 the pass (FAST,
// FAST_NT, EXACT_REDO, EXACT_ALL), x2 1 when IOC is to be set again on return.

// Bytes of rows per tile: half the first-level data cache ...
.set TILE_BYTES, 65536
// ... and an eighth of it for a matrix of more than BIG_MATRIX_BYTES, which
// comes from memory and is read faster in short tiles.
.set SMALL_TILE_BYTES, 16384
.set BIG_MATRIX_BYTES, 16777216
// Fewest rows in a tile, for rows wider than TILE_BYTES.
.set MIN_TILE_ROWS, 8
// Below this many elements of the matrix the exact pass alone is quicker than
// the two reads of FPSR the fast pass needs.
.set FAST_MIN_ELEMENTS, 128
// Below this many elements, clearing and setting again an IOC flag the caller
// left set (a write of FPSR each) costs more than the fast pass saves.
.set STALE_MIN_ELEMENTS, 4096
// FPSR.IOC, the cumulative invalid-operation flag, is bit 0.
.set IOC_BIT, 0
// Every FPCR bit except the rounding mode (bits 22 and 23).
.set FPCR_NOT_ROUNDING, 0xff3fffff
// The passes, in x4.
.set FAST, 0
.set FAST_NT, 1                     // the fast pass loading with ldnp
.set EXACT_REDO, 2
.set EXACT_ALL, 3

// Fast pass: four vectors at x13 + \off into accumulators v\a to v\d,
// loaded with \ld (ldp, or ldnp for a matrix larger than the caches).
.macro FAST4 off, a, b, c, d, ld
    \ld     q0, q1, [x13, #\off]
    \ld     q2, q3, [x13, #(\off + 32)]
    fmaxnm  v\a\().2d, v\a\().2d, v0.2d
    fmaxnm  v\b\().2d, v\b\().2d, v1.2d
    fmaxnm  v\c\().2d, v\c\().2d, v2.2d
    fmaxnm  v\d\().2d, v\d\().2d, v3.2d
.endm

// Exact pass: four vectors at x13 + \off compared with accumulators v\a to
// v\d; each accumulator lane takes the element when the accumulator is <= it.
.macro EXACT4 off, a, b, c, d
    ldp     q0, q1, [x13, #\off]
    ldp     q2, q3, [x13, #(\off + 32)]
    fcmge   v4.2d, v0.2d, v\a\().2d
    fcmge   v5.2d, v1.2d, v\b\().2d
    fcmge   v6.2d, v2.2d, v\c\().2d
    fcmge   v7.2d, v3.2d, v\d\().2d
    bit     v\a\().16b, v0.16b, v4.16b
    bit     v\b\().16b, v1.16b, v5.16b
    bit     v\c\().16b, v2.16b, v6.16b
    bit     v\d\().16b, v3.16b, v7.16b
.endm

// Block of \v accumulators (2 * \v columns) at column x15, over the x10 rows
// at x11, in the fast pass (\e = 0) or the exact one (\e = 1). The fast pass
// starts from row 0 in the first tile (x8 = 0) and from out otherwise. The
// exact pass first looks for a result it must redo in the block's columns,
// and skips the block if there is none. Both store to out and go back to
// choose the next block.
.macro BLOCK v, e, ld=ldp
    add     x16, x1, x15, lsl #3
.if \e
    cmp     x4, #EXACT_ALL
    b.eq    4f
    mov     x13, x16
    mov     x14, #(2 * \v)
    fmov    d1, x9
3:
    ldr     d0, [x13], #8
    fcmp    d1, d0
    b.hs    4f                      // -inf, or unordered: NaN
    fmov    x17, d0
    cmp     x17, x7
    b.eq    4f                      // +0.0
    subs    x14, x14, #1
    b.ne    3b
    b       Lsel
4:
.endif
    add     x13, x11, x15, lsl #3
    mov     x14, x10
.if \e == 0
    cbnz    x8, 1f
    // First tile: row 0 is the start. A NaN there acts as -inf would, since
    // `fmaxnm` of a quiet NaN and a number is the number; a column of nothing
    // but NaN ends at NaN, which the exact pass redoes.
.if \v == 1
    ldr     q16, [x13]
.else
    ldp     q16, q17, [x13]
.endif
.if \v >= 4
    ldp     q18, q19, [x13, #32]
.endif
.if \v >= 8
    ldp     q20, q21, [x13, #64]
    ldp     q22, q23, [x13, #96]
.endif
.if \v >= 16
    ldp     q24, q25, [x13, #128]
    ldp     q26, q27, [x13, #160]
    ldp     q28, q29, [x13, #192]
    ldp     q30, q31, [x13, #224]
.endif
    add     x13, x13, x6
    sub     x14, x14, #1            // the first tile has at least two rows
    b       2f
.else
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
.endif
.if \e == 0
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
.endif
2:
.if \e == 0
.if \v == 1
    ldr     q0, [x13]
    fmaxnm  v16.2d, v16.2d, v0.2d
.elseif \v == 2
    ldp     q0, q1, [x13]
    fmaxnm  v16.2d, v16.2d, v0.2d
    fmaxnm  v17.2d, v17.2d, v1.2d
.else
    FAST4   0, 16, 17, 18, 19, \ld
.endif
.if \v >= 8
    FAST4   64, 20, 21, 22, 23, \ld
.endif
.if \v >= 16
    FAST4   128, 24, 25, 26, 27, \ld
    FAST4   192, 28, 29, 30, 31, \ld
.endif
.else
.if \v == 1
    ldr     q0, [x13]
    fcmge   v4.2d, v0.2d, v16.2d
    bit     v16.16b, v0.16b, v4.16b
.elseif \v == 2
    ldp     q0, q1, [x13]
    fcmge   v4.2d, v0.2d, v16.2d
    fcmge   v5.2d, v1.2d, v17.2d
    bit     v16.16b, v0.16b, v4.16b
    bit     v17.16b, v1.16b, v5.16b
.else
    EXACT4  0, 16, 17, 18, 19
.endif
.if \v >= 8
    EXACT4  64, 20, 21, 22, 23
.endif
.if \v >= 16
    EXACT4  128, 24, 25, 26, 27
    EXACT4  192, 28, 29, 30, 31
.endif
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
    .globl  _nanmax_cols_f64
    .p2align 2
_nanmax_cols_f64:
    subs    x5, x2, x3
    b.lo    Lnone
    udiv    x5, x5, x4
    add     x5, x5, #1              // x5 = rows
    cmp     x5, #1
    b.eq    Lone_row
    lsl     x6, x4, #3              // x6 = bytes from one row to the next
    mov     x9, #0xfff0000000000000 // -inf
    mov     x2, #0                  // x2 = 1 when IOC has to be set again on return
    mul     x16, x5, x3
    cmp     x16, #FAST_MIN_ELEMENTS
    b.lo    Lexact_all
    mrs     x16, fpcr
    tst     w16, #FPCR_NOT_ROUNDING
    b.ne    Lexact_all              // flush-to-zero, default-NaN or anything else unusual
    mrs     x16, fpsr
    tbnz    w16, #IOC_BIT, Lstale
Lclean:
    mul     x16, x5, x6             // bytes the matrix spans, about
    mov     x17, #BIG_MATRIX_BYTES
    mov     x7, #TILE_BYTES
    mov     x15, #SMALL_TILE_BYTES
    cmp     x16, x17
    csel    x7, x15, x7, hi
    cset    x4, hi                  // FAST, or FAST_NT for a large matrix
    udiv    x7, x7, x6
    mov     x16, #MIN_TILE_ROWS
    cmp     x7, x16
    csel    x7, x7, x16, hs         // x7 = rows per tile
    mov     x8, #0
    mov     x11, x0

Ltile:
    sub     x10, x5, x8
    cmp     x10, x7
    csel    x10, x10, x7, lo
    mov     x12, #0
    cmp     x3, #1
    b.eq    Lcol1_fast

// Choose the next block: x15 = its first column, x17 its columns; x12 moves
// past it.
Lsel:
    subs    x16, x3, x12            // columns left
    b.eq    Lblocks_done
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
    b       Ldispatch
Lwhole32:
    mov     x15, x12
    add     x12, x12, #32
    mov     x17, #32
Ldispatch:
    cmp     x4, #FAST_NT
    b.hi    Ldispatch_exact
    b.ne    Ldispatch_fast
    cmp     x17, #16
    b.eq    Lfastnt8
    b.hi    Lfastnt16
Ldispatch_fast:
    cmp     x17, #16
    b.eq    Lfast8
    b.hi    Lfast16
    cmp     x17, #4
    b.eq    Lfast2
    b.hi    Lfast4
    b       Lfast1
Ldispatch_exact:
    cmp     x17, #16
    b.eq    Lexact8
    b.hi    Lexact16
    cmp     x17, #4
    b.eq    Lexact2
    b.hi    Lexact4
    b       Lexact1
Lblocks_done:
    cmp     x4, #EXACT_REDO
    b.hs    Linf
    b       Lnext_tile

Lfast16:
    BLOCK   16, 0
Lfast8:
    BLOCK   8, 0
Lfast4:
    BLOCK   4, 0
Lfast2:
    BLOCK   2, 0
Lfast1:
    BLOCK   1, 0
Lfastnt16:
    BLOCK   16, 0, ldnp
Lfastnt8:
    BLOCK   8, 0, ldnp
Lexact16:
    BLOCK   16, 1
Lexact8:
    BLOCK   8, 1
Lexact4:
    BLOCK   4, 1
Lexact2:
    BLOCK   2, 1
Lexact1:
    BLOCK   1, 1

// One column, fast pass: the low lane of v16.
Lcol1_fast:
    mov     x13, x11
    mov     x14, x10
    fmov    d16, x9
    cbz     x8, 2f
    ldr     d16, [x1]
2:
    ldr     d0, [x13]
    fmaxnm  d16, d16, d0
    add     x13, x13, x6
    subs    x14, x14, #1
    b.ne    2b
    str     d16, [x1]

Lnext_tile:
    add     x8, x8, x10
    madd    x11, x10, x6, x11
    cmp     x8, x5
    b.lo    Ltile

// A signalling NaN went through `fmaxnm` (the only instruction of the fast
// pass that raises IOC, and only for one): its column's maximum was lost, and
// nothing in the results shows it. Start over, exactly.
    mrs     x16, fpsr
    tbnz    w16, #IOC_BIT, Lexact_all
// Does any result need the exact pass: +0.0, -inf or NaN? The smallest
// result is -inf or NaN if any is (`fmin` gives NaN if either is NaN), and
// +0.0 is looked for by its bits.
    mov     x7, #0                  // x7 = +0.0 from here on
    fmov    d1, x9
    cmp     x3, #1
    b.eq    Lcheck1
    dup     v6.2d, x7
    add     x17, x1, x3, lsl #3     // end of out
    ldur    q0, [x17, #-16]
    cmeq    v4.2d, v0.2d, v6.2d
    mov     v5.16b, v4.16b
    mov     v7.16b, v0.16b
    mov     x13, x1
    sub     x14, x17, #32
1:
    cmp     x13, x14
    b.hi    2f
    ldp     q2, q3, [x13], #32
    fmin    v0.2d, v0.2d, v2.2d
    fmin    v7.2d, v7.2d, v3.2d
    cmeq    v2.2d, v2.2d, v6.2d
    cmeq    v3.2d, v3.2d, v6.2d
    orr     v4.16b, v4.16b, v2.16b
    orr     v5.16b, v5.16b, v3.16b
    b       1b
2:
    sub     x14, x17, #16
    cmp     x13, x14
    b.hi    3f
    ldr     q2, [x13]
    fmin    v0.2d, v0.2d, v2.2d
    cmeq    v2.2d, v2.2d, v6.2d
    orr     v4.16b, v4.16b, v2.16b
3:
    fmin    v0.2d, v0.2d, v7.2d
    fminp   d0, v0.2d
    fcmp    d1, d0
    b.hs    Lexact                  // -inf, or unordered: NaN
    orr     v4.16b, v4.16b, v5.16b
    umaxv   s4, v4.4s
    fmov    w16, s4
    cbnz    w16, Lexact
    b       Lret
Lcheck1:
    ldr     d0, [x1]
    fcmp    d1, d0
    b.hs    Lexact
    fmov    x16, d0
    cmp     x16, x7
    b.eq    Lexact
    b       Lret

Lstale:
    // The caller left IOC set. Clear it so the fast pass can use it, and set
    // it again on return; on a small matrix that costs more than it saves.
    mov     x17, #STALE_MIN_ELEMENTS
    mul     x15, x5, x3
    cmp     x15, x17
    b.lo    Lexact_all
    and     x16, x16, #~(1 << IOC_BIT)
    msr     fpsr, x16
    mov     x2, #1
    b       Lclean

// The exact pass over every block, without looking at out first.
Lexact_all:
    mov     x4, #EXACT_ALL
    b       1f
// The exact pass over the blocks with a result to redo.
Lexact:
    mov     x4, #EXACT_REDO
1:
    mov     x8, #0
    mov     x10, x5
    mov     x11, x0
    mov     x12, #0
    cmp     x3, #1
    b.ne    Lsel
    // One column: redo it if its result is -inf, NaN or +0.0, or always.
    cmp     x4, #EXACT_ALL
    b.eq    1f
    ldr     d0, [x1]
    fcmp    d1, d0
    b.hs    1f
    fmov    x16, d0
    cmp     x16, x7
    b.ne    Linf
1:
    mov     x13, x0
    mov     x14, x5
    fmov    d16, x9
2:
    ldr     d0, [x13]
    fcmge   d4, d0, d16
    bit     v16.8b, v0.8b, v4.8b
    add     x13, x13, x6
    subs    x14, x14, #1
    b.ne    2b
    str     d16, [x1]

// After the exact pass: is any result -inf? Its results are never NaN, so
// the smallest says.
Linf:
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
    fmin    v0.2d, v0.2d, v4.2d
    fmin    v1.2d, v1.2d, v5.2d
    fmin    v2.2d, v2.2d, v6.2d
    fmin    v3.2d, v3.2d, v7.2d
    b       1b
2:
    sub     x14, x17, #16
3:
    cmp     x13, x14
    b.hs    4f
    ldr     q4, [x13], #16
    fmin    v0.2d, v0.2d, v4.2d
    b       3b
4:
    fmin    v0.2d, v0.2d, v1.2d
    fmin    v2.2d, v2.2d, v3.2d
    fmin    v0.2d, v0.2d, v2.2d
    fminp   d0, v0.2d
    fmov    x16, d0
    cmp     x16, x9
    b.eq    Lfix
    b       Lret
Lmax1:
    ldr     x16, [x1]
    cmp     x16, x9
    b.eq    Lfix
    b       Lret

// Some column ended at -inf: give NaN to each such column with no number.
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
    b.vc    7f                      // ordered: a number, -inf stands
    add     x13, x13, x6
    subs    x14, x14, #1
    b.ne    6b
    mov     x16, #0x7ff8000000000000
    str     x16, [x1, x12, lsl #3]
7:
    add     x12, x12, #1
    cmp     x12, x3
    b.lo    5b
    b       Lret

Lret:
    cbz     x2, 8f
    mrs     x16, fpsr
    orr     x16, x16, #(1 << IOC_BIT)
    msr     fpsr, x16
8:
    mov     x0, x3
    ret

// One row: each column's maximum is its one element, or NaN for a NaN.
Lone_row:
    mov     x16, #0x7ff8000000000000
    cmp     x3, #1
    b.eq    Lone_row1
    dup     v7.2d, x16
    add     x17, x0, x3, lsl #3     // end of the row
    add     x15, x1, x3, lsl #3     // end of out
    ldur    q0, [x17, #-16]         // the last two columns, stored last
    fcmeq   v1.2d, v0.2d, v0.2d
    bif     v0.16b, v7.16b, v1.16b
    mov     x13, x0
    mov     x14, x1
    sub     x12, x17, #32
1:
    cmp     x13, x12
    b.hi    2f
    ldp     q2, q3, [x13], #32
    fcmeq   v4.2d, v2.2d, v2.2d
    fcmeq   v5.2d, v3.2d, v3.2d
    bif     v2.16b, v7.16b, v4.16b
    bif     v3.16b, v7.16b, v5.16b
    stp     q2, q3, [x14], #32
    b       1b
2:
    sub     x12, x17, #16
    cmp     x13, x12
    b.hi    3f
    ldr     q2, [x13]
    fcmeq   v4.2d, v2.2d, v2.2d
    bif     v2.16b, v7.16b, v4.16b
    str     q2, [x14]
3:
    stur    q0, [x15, #-16]
    mov     x0, x3
    ret
Lone_row1:
    ldr     d0, [x0]
    fmov    d1, x16
    fcmp    d0, d0
    fcsel   d0, d0, d1, vc          // ordered: the element, else NaN
    str     d0, [x1]
    mov     x0, x3
    ret

Lnone:
    mov     x0, #0
    ret
