// int64_t argmin_f32(const float *x, size_t n);   n >= 1
//
// Index of the first minimum; the first NaN wins over everything.
//
// Method. `fmin` returns NaN if either operand is NaN, so the minimum of a
// group of elements is NaN exactly when the group contains one.
//
//   n <= 64   One straight-line pass: take the minimum m of everything, then
//             compare every element with m and turn the compare results into
//             a bit mask whose lowest set bit is the answer. The elements are
//             covered by a front half and a back half that may overlap; the
//             back half ends exactly at the end of the array. Above 32
//             elements the search takes two steps: first the "quads" (lane
//             minima of 16 consecutive elements) the minimum tree passes
//             through, then the 16 elements of the first quad that holds m.
//   129..256  The same two steps as for 33..64, over sixteen quads: straight
//             line, and cheaper than the block loop plus its rescan.
//   otherwise Blocks of 64 elements. Each block is reduced to its minimum (15
//             `fmin` and one `fminv`). A scalar compare with the minimum so
//             far sets the flags once: unordered means the block holds a NaN,
//             strictly less moves the "best block" pointer with `csel`. No
//             branch depends on the data unless there is a NaN. At the end
//             only the best block is rescanned. Keeping the best block in a
//             general register matters: its address is ready before the loop
//             ends, so the rescan does not wait for a vector-to-integer move.
//
// A NaN makes m NaN. A scalar loop then finds the first NaN: inside the
// offending block on the block path, in the whole input otherwise.
//
// Every second look is bounded. If another thread writes to the array during
// the call, the element or NaN the first look found may be gone. A mask that
// comes back empty then gives the last element it covers (`orr #1` after
// `rbit`, which leaves a mask with a bit set unchanged), and a NaN scan that
// reaches the end of the array hands the call to the scalar loop. Either
// way the answer is an index inside the array, and nothing outside it is read.

// v\d = lane-wise minimum of v\a and v\b (NaN if either is NaN).
.macro MN d, a, b
    fmin    v\d\().4s, v\a\().4s, v\b\().4s
.endm

// v\r = all-ones in each lane of v\r that equals the minimum broadcast in v0.
.macro EQ r
    fcmeq   v\r\().4s, v\r\().4s, v0.4s
.endm

// Narrow two vectors of 32-bit lane masks (\a, \b) into one of 16-bit masks.
.macro NARROW16 a, b
    uzp1    v\a\().8h, v\a\().8h, v\b\().8h
.endm

// Narrow two vectors of 16-bit lane masks (\a, \b) into one of byte masks.
.macro NARROW8 a, b
    uzp1    v\a\().16b, v\a\().16b, v\b\().16b
.endm

// Load the bit weights 1,2,4,...,128 (twice) into v7. Clobbers x14.
.macro LOAD_WEIGHTS
    adrp    x14, Lweights@PAGE
    ldr     q7, [x14, Lweights@PAGEOFF]
.endm

// Sixteen vectors v16..v31 hold 64 elements in order, v0 holds the minimum in
// every lane, v7 the bit weights. Leaves in x10 a mask with bit k set when
// element k equals the minimum. Clobbers v16..v31.
.macro MASK64
    EQ 16
    EQ 17
    EQ 18
    EQ 19
    EQ 20
    EQ 21
    EQ 22
    EQ 23
    EQ 24
    EQ 25
    EQ 26
    EQ 27
    EQ 28
    EQ 29
    EQ 30
    EQ 31
    NARROW16 16, 17
    NARROW16 18, 19
    NARROW16 20, 21
    NARROW16 22, 23
    NARROW16 24, 25
    NARROW16 26, 27
    NARROW16 28, 29
    NARROW16 30, 31
    NARROW8 16, 18                      // elements  0..15, one byte each
    NARROW8 20, 22                      // elements 16..31
    NARROW8 24, 26                      // elements 32..47
    NARROW8 28, 30                      // elements 48..63
    and     v16.16b, v16.16b, v7.16b    // keep one distinct bit per byte
    and     v20.16b, v20.16b, v7.16b
    and     v24.16b, v24.16b, v7.16b
    and     v28.16b, v28.16b, v7.16b
    addp    v16.16b, v16.16b, v20.16b   // three pairwise adds fold each
    addp    v24.16b, v24.16b, v28.16b   // group of eight bytes into one byte
    addp    v16.16b, v16.16b, v24.16b
    addp    v16.16b, v16.16b, v16.16b
    fmov    x10, d16
.endm

.text
.globl _argmin_f32
.p2align 4
_argmin_f32:
    add     x9, x0, x1, lsl #2          // end of the array
    cmp     x1, #16
    b.hi    Lover16
    cmp     x1, #8
    b.hs    Lupto16

// ---- n < 8: one element at a time -------------------------------------------
Lscalar:
    ldr     s0, [x0]                    // best value so far
    mov     x2, #0                      // its index
    fcmp    s0, s0
    b.vs    Lscalar_done                // x[0] is NaN
    mov     x3, #1
    b       Lscalar_test
Lscalar_loop:
    ldr     s1, [x0, x3, lsl #2]
    fcmp    s1, s0
    b.lt    Lscalar_new                 // less than the best, or NaN
Lscalar_next:
    add     x3, x3, #1
Lscalar_test:
    cmp     x3, x1
    b.lo    Lscalar_loop
Lscalar_done:
    mov     x0, x2
    ret
Lscalar_new:
    mov     x2, x3
    fcmp    s1, s1
    fmov    s0, s1
    b.vc    Lscalar_next                // a real new minimum: carry on
    mov     x0, x2                      // NaN: it wins
    ret

Lover16:
    cmp     x1, #64
    b.hi    Lover64
    cmp     x1, #32
    b.hi    Lupto64
    b       Lupto32
Lover64:
    sub     x10, x1, #129
    cmp     x10, #127
    b.hi    Lbig                        // n <= 128 or n > 256
    b       Lupto256

// ---- 8 <= n <= 16: vectors at 0, 4, n-8, n-4 -------------------------------
Lupto16:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x9, #-32]
    MN 0, 16, 17
    MN 1, 18, 19
    MN 0, 0, 1
    fminv   s0, v0.4s
    dup     v0.4s, v0.s[0]
    EQ 16
    EQ 17
    EQ 18
    EQ 19
    NARROW16 16, 17
    NARROW16 18, 19
    NARROW8 16, 18
    shrn    v16.8b, v16.8h, #4          // four mask bits per element
    fmov    x10, d16
    cbz     x10, Lnan_small             // nothing equals m: m is NaN
    rbit    x10, x10
    clz     x10, x10
    lsr     x10, x10, #2                // k: position among the 16 loaded
    sub     x11, x1, #16
    cmp     x10, #8
    add     x11, x11, x10               // back half: index = n - 16 + k
    csel    x0, x10, x11, lo            // front half: index = k
    ret

// ---- 16 < n <= 32: 16 elements at 0 and 16 ending at n ---------------------
Lupto32:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x9, #-64]
    ldp     q22, q23, [x9, #-32]
    LOAD_WEIGHTS
    MN 0, 16, 17
    MN 1, 18, 19
    MN 2, 20, 21
    MN 3, 22, 23
    MN 0, 0, 1
    MN 2, 2, 3
    MN 0, 0, 2
    fminv   s0, v0.4s
    dup     v0.4s, v0.s[0]
    EQ 16
    EQ 17
    EQ 18
    EQ 19
    EQ 20
    EQ 21
    EQ 22
    EQ 23
    NARROW16 16, 17
    NARROW16 18, 19
    NARROW16 20, 21
    NARROW16 22, 23
    NARROW8 16, 18
    NARROW8 20, 22
    and     v16.16b, v16.16b, v7.16b
    and     v20.16b, v20.16b, v7.16b
    addp    v16.16b, v16.16b, v20.16b
    addp    v16.16b, v16.16b, v16.16b
    addp    v16.16b, v16.16b, v16.16b
    fmov    w10, s16                    // bit k: loaded element k equals m
    cbz     w10, Lnan_small
    rbit    w10, w10
    clz     w10, w10
    sub     x11, x1, #32
    cmp     x10, #16
    add     x11, x11, x10               // back half: index = n - 32 + k
    csel    x0, x10, x11, lo
    ret

// ---- 32 < n <= 64: 32 elements at 0 and 32 ending at n ---------------------
// Two steps, to keep the number of vector operations down: the minimum tree
// passes through four "quads" (the lane minima of 16 consecutive elements), so
// first find the first quad that holds m, then look only at its 16 elements.
Lupto64:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x0, #64]
    ldp     q22, q23, [x0, #96]
    ldp     q24, q25, [x9, #-128]
    ldp     q26, q27, [x9, #-96]
    ldp     q28, q29, [x9, #-64]
    ldp     q30, q31, [x9, #-32]
    MN 0, 16, 17
    MN 1, 18, 19
    MN 2, 20, 21
    MN 3, 22, 23
    MN 4, 24, 25
    MN 5, 26, 27
    MN 6, 28, 29
    MN 7, 30, 31
    MN 0, 0, 1                          // quad 0: elements 0..15
    MN 2, 2, 3                          // quad 1: elements 16..31
    MN 4, 4, 5                          // quad 2: elements n-32..n-17
    MN 6, 6, 7                          // quad 3: elements n-16..n-1
    MN 1, 0, 2
    MN 3, 4, 6
    MN 1, 1, 3
    fminv   s1, v1.4s
    dup     v1.4s, v1.s[0]              // m in every lane
    fcmeq   v0.4s, v0.4s, v1.4s
    fcmeq   v2.4s, v2.4s, v1.4s
    fcmeq   v4.4s, v4.4s, v1.4s
    fcmeq   v6.4s, v6.4s, v1.4s
    NARROW16 0, 2
    NARROW16 4, 6
    NARROW8 0, 4
    shrn    v0.8b, v0.8h, #4            // four mask bits per quad lane
    fmov    x10, d0
    cbz     x10, Lnan_small             // nothing equals m: m is NaN
    rbit    x10, x10
    clz     x10, x10
    lsr     x10, x10, #4                // q: the first quad that holds m
    sub     x11, x1, #64
    cmp     x10, #2
    csel    x11, xzr, x11, lo           // quads 2 and 3 sit n-64 further on
    add     x11, x11, x10, lsl #4       // index of the quad's first element
    add     x12, x0, x11, lsl #2
    ldp     q16, q17, [x12]
    ldp     q18, q19, [x12, #32]
    fcmeq   v16.4s, v16.4s, v1.4s
    fcmeq   v17.4s, v17.4s, v1.4s
    fcmeq   v18.4s, v18.4s, v1.4s
    fcmeq   v19.4s, v19.4s, v1.4s
    NARROW16 16, 17
    NARROW16 18, 19
    NARROW8 16, 18
    shrn    v16.8b, v16.8h, #4
    fmov    x10, d16
    rbit    x10, x10
    orr     x10, x10, #1                // an empty mask gives the last element
    clz     x10, x10
    add     x0, x11, x10, lsr #2
    ret

// Load one quad (16 elements at \base + \off) and leave its lane minima in
// v\d. Clobbers v0..v3.
.macro QUAD d, base, off
    ldp     q0, q1, [\base, #\off]
    ldp     q2, q3, [\base, #\off + 32]
    MN 0, 0, 1
    MN 2, 2, 3
    MN \d, 0, 2
.endm

// ---- 128 < n <= 256: 128 elements at 0 and 128 ending at n -----------------
// Sixteen quads, then the same two steps as for 32 < n <= 64.
Lupto256:
    QUAD 16, x0, 0
    QUAD 17, x0, 64
    QUAD 18, x0, 128
    QUAD 19, x0, 192
    QUAD 20, x0, 256
    QUAD 21, x0, 320
    QUAD 22, x0, 384
    QUAD 23, x0, 448
    QUAD 24, x9, -512
    QUAD 25, x9, -448
    QUAD 26, x9, -384
    QUAD 27, x9, -320
    QUAD 28, x9, -256
    QUAD 29, x9, -192
    QUAD 30, x9, -128
    QUAD 31, x9, -64
    MN 0, 16, 17
    MN 1, 18, 19
    MN 2, 20, 21
    MN 3, 22, 23
    MN 4, 24, 25
    MN 5, 26, 27
    MN 6, 28, 29
    MN 7, 30, 31
    MN 0, 0, 1
    MN 2, 2, 3
    MN 4, 4, 5
    MN 6, 6, 7
    MN 0, 0, 2
    MN 4, 4, 6
    MN 0, 0, 4
    fminv   s0, v0.4s
    dup     v0.4s, v0.s[0]              // m in every lane
    LOAD_WEIGHTS
    EQ 16
    EQ 17
    EQ 18
    EQ 19
    EQ 20
    EQ 21
    EQ 22
    EQ 23
    EQ 24
    EQ 25
    EQ 26
    EQ 27
    EQ 28
    EQ 29
    EQ 30
    EQ 31
    NARROW16 16, 17
    NARROW16 18, 19
    NARROW16 20, 21
    NARROW16 22, 23
    NARROW16 24, 25
    NARROW16 26, 27
    NARROW16 28, 29
    NARROW16 30, 31
    NARROW8 16, 18                      // quads  0..3, one byte per lane
    NARROW8 20, 22                      // quads  4..7
    NARROW8 24, 26                      // quads  8..11
    NARROW8 28, 30                      // quads 12..15
    and     v16.16b, v16.16b, v7.16b
    and     v20.16b, v20.16b, v7.16b
    and     v24.16b, v24.16b, v7.16b
    and     v28.16b, v28.16b, v7.16b
    addp    v16.16b, v16.16b, v20.16b
    addp    v24.16b, v24.16b, v28.16b
    addp    v16.16b, v16.16b, v24.16b
    addp    v16.16b, v16.16b, v16.16b
    fmov    x10, d16                    // bit 4q+l: lane l of quad q holds m
    cbz     x10, Lnan_small             // nothing equals m: m is NaN
    rbit    x10, x10
    clz     x10, x10
    lsr     x10, x10, #2                // q: the first quad that holds m
    sub     x11, x1, #256
    cmp     x10, #8
    csel    x11, xzr, x11, lo           // quads 8..15 sit n-256 further on
    add     x11, x11, x10, lsl #4       // index of the quad's first element
    add     x12, x0, x11, lsl #2
    ldp     q16, q17, [x12]
    ldp     q18, q19, [x12, #32]
    EQ 16
    EQ 17
    EQ 18
    EQ 19
    NARROW16 16, 17
    NARROW16 18, 19
    NARROW8 16, 18
    shrn    v16.8b, v16.8h, #4
    fmov    x10, d16
    rbit    x10, x10
    orr     x10, x10, #1                // an empty mask gives the last element
    clz     x10, x10
    add     x0, x11, x10, lsr #2
    ret

// ---- A NaN is present ------------------------------------------------------
Lnan_small:
    mov     x8, x0
    mov     x10, x0
// x8 = start of the array, x10 = where to start looking, x9 = end of the
// array. The first look saw a NaN at or after x10, but another thread may
// have overwritten it since, so the loop stops at the end all the same.
Lnan_scan:
    cmp     x10, x9
    b.hs    Lredo
    ldr     s0, [x10], #4
    fcmp    s0, s0
    b.vc    Lnan_scan
    sub     x0, x10, x8
    sub     x0, x0, #4
    lsr     x0, x0, #2
    ret

// ---- The array changed during the call -------------------------------------
// A second look at the data did not find what the first one saw, so another
// thread wrote to the array in between. Any index inside the array is then a
// defensible answer. One pass of the scalar loop gives one, and it reads
// nothing outside the array whatever is written meanwhile.
Lredo:
    mov     x0, x8
    b       Lscalar

// ---- 64 < n <= 128, and n > 256 --------------------------------------------
// x8  start of the array          x0  current block
// x12 end of the whole blocks     x5  first block that reached the minimum
// x13 the block ending at n       s4  minimum so far
// x11 nonzero while that last, overlapping block is still to be done
.p2align 4
Lbig:
    mov     x8, x0
    and     x12, x1, #-64
    and     x11, x1, #63
    sub     x13, x9, #256
    add     x12, x0, x12, lsl #2
    ldr     s4, [x0]                    // start from x[0]; a NaN there is caught below
    mov     x5, x0
.p2align 4
Lblock:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x0, #64]
    ldp     q22, q23, [x0, #96]
    ldp     q24, q25, [x0, #128]
    ldp     q26, q27, [x0, #160]
    ldp     q28, q29, [x0, #192]
    ldp     q30, q31, [x0, #224]
    MN 16, 16, 17
    MN 18, 18, 19
    MN 20, 20, 21
    MN 22, 22, 23
    MN 24, 24, 25
    MN 26, 26, 27
    MN 28, 28, 29
    MN 30, 30, 31
    MN 16, 16, 18
    MN 20, 20, 22
    MN 24, 24, 26
    MN 28, 28, 30
    MN 16, 16, 20
    MN 24, 24, 28
    MN 16, 16, 24
    fminv   s16, v16.4s                 // minimum of this block, NaN if it has one
    fcmp    s16, s4
    b.vs    Lnan_block
    csel    x5, x0, x5, mi              // strictly less: this block takes over
    fmin    s4, s4, s16
    add     x0, x0, #256
    cmp     x0, x12
    b.lo    Lblock

    cbz     x11, Lfinish
    mov     x0, x13                     // run the block that ends at n
    mov     x11, #0
    add     x12, x13, #256
    b       Lblock

Lnan_block:
    mov     x10, x0                     // the NaN is inside this block
    b       Lnan_scan

Lfinish:
    ldp     q16, q17, [x5]
    ldp     q18, q19, [x5, #32]
    ldp     q20, q21, [x5, #64]
    ldp     q22, q23, [x5, #96]
    ldp     q24, q25, [x5, #128]
    ldp     q26, q27, [x5, #160]
    ldp     q28, q29, [x5, #192]
    ldp     q30, q31, [x5, #224]
    dup     v0.4s, v4.s[0]
    LOAD_WEIGHTS
    MASK64
    rbit    x10, x10
    orr     x10, x10, #1                // an empty mask gives the last element
    clz     x10, x10                    // position inside the block
    sub     x0, x5, x8
    add     x0, x10, x0, lsr #2
    ret

.section __TEXT,__const
.p2align 4
Lweights:
    .byte 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
