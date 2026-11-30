// void fuse_where_le_f64(const double *a, const double *b, const double *c,
//                        double *out, size_t n, double s);
// out[i] = a[i] <= s ? b[i] : c[i]
//
// x0 = a, x1 = b, x2 = c, x3 = out, x4 = n, d0 = s.
//
// A fused kernel: the two passes NumPy makes for np.where(a <= s, b, c), a
// comparison into a mask of bytes and a selection, in one, with the mask in
// a register. bsl copies bits, so a NaN, an infinity or a signed zero of b
// or c comes out as it went in.
//
// The comparison raises no flag for a NaN. ARM64 has no quiet vector
// comparison for an order: fcmge and fcmgt raise the invalid-operation flag
// for a quiet NaN, where NumPy's comparison reports nothing, and the layer
// would then drop the result and make NumPy's calls. So a <= s is computed
// as fmax(a, s) == s:
//   - a < s:  the maximum is s, equal to s.
//   - a == s: the maximum is s (or the other zero, which fcmeq takes as
//             equal to s), equal.
//   - a > s:  the maximum is a, not equal to s.
//   - a or s a NaN: the maximum is a NaN, equal to nothing.
// fmax raises the flag only for a signalling NaN, and fcmeq only for one
// too. One instruction more than fcmge, on numbers already in registers.
//
// Eight elements per iteration, four vectors of two, every load of a block
// before its store. The loads are ldnp, which read the same bytes as ldp; the
// hint keeps the loop up with memory once the arrays leave the cache. A remainder of 1 to 7 elements is one more block that
// ends exactly at the end of the arrays and overlaps the block before it,
// computed from the inputs again: out must not overlap an input then.
// Fewer than 8 elements are done one at a time, with fcmp, the quiet
// scalar comparison.

.text
.globl _fuse_where_le_f64
.p2align 2
_fuse_where_le_f64:
    cmp     x4, #8
    b.lo    Lsmall
    dup     v28.2d, v0.d[0]         // s in every lane
    sub     x8, x4, #8              // x8 = elements left after this block
Lblock:
    ldnp    q0, q1, [x0]            // a
    ldnp    q2, q3, [x0, #32]
    ldnp    q4, q5, [x1]            // b
    ldnp    q6, q7, [x1, #32]
    ldnp    q16, q17, [x2]          // c
    ldnp    q18, q19, [x2, #32]
    fmax    v0.2d, v0.2d, v28.2d    // max(a, s)
    fmax    v1.2d, v1.2d, v28.2d
    fmax    v2.2d, v2.2d, v28.2d
    fmax    v3.2d, v3.2d, v28.2d
    fcmeq   v0.2d, v0.2d, v28.2d    // all ones where that is s: a <= s, neither a NaN
    fcmeq   v1.2d, v1.2d, v28.2d
    fcmeq   v2.2d, v2.2d, v28.2d
    fcmeq   v3.2d, v3.2d, v28.2d
    bsl     v0.16b, v4.16b, v16.16b // b there, c elsewhere
    bsl     v1.16b, v5.16b, v17.16b
    bsl     v2.16b, v6.16b, v18.16b
    bsl     v3.16b, v7.16b, v19.16b
    stp     q0, q1, [x3]
    stp     q2, q3, [x3, #32]
    add     x0, x0, #64
    add     x1, x1, #64
    add     x2, x2, #64
    add     x3, x3, #64
    subs    x8, x8, #8
    b.hs    Lblock
    adds    x8, x8, #8              // elements left: 0 to 7
    b.eq    Ldone
    // Step back so that one more block ends exactly at the end.
    sub     x9, x8, #8
    add     x0, x0, x9, lsl #3
    add     x1, x1, x9, lsl #3
    add     x2, x2, x9, lsl #3
    add     x3, x3, x9, lsl #3
    mov     x8, #0
    b       Lblock
Lsmall:
    cbz     x4, Ldone
Lone:
    ldr     d1, [x0], #8
    ldr     d2, [x1], #8
    ldr     d3, [x2], #8
    fcmp    d1, d0                  // quiet: no flag for a quiet NaN
    fcsel   d1, d2, d3, ls          // b where a <= s; c where it is not, or unordered
    str     d1, [x3], #8
    subs    x4, x4, #1
    b.ne    Lone
Ldone:
    ret
