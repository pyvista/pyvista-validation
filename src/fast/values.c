/* values.c: the element-wise checks, each array walked once. */

/* A comparison bound, kept exact for integers the way NumPy compares them. */
typedef struct {
    enum { BOUND_INT, BOUND_UINT, BOUND_DOUBLE } kind;
    npy_int64 i;
    npy_uint64 u;
    double d;
} bound;

typedef struct {
    int nonnegative;
    int finite;
    int integer;
    int low_set, high_set;
    bound low, high;
    int strict_low, strict_high;
} values_spec;

static float half_to_float(npy_uint16 h)
{
    npy_uint32 sign = (npy_uint32)(h & 0x8000) << 16;
    npy_uint32 exponent = (h >> 10) & 0x1f;
    npy_uint32 mantissa = h & 0x3ff;
    npy_uint32 bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        }
        else {
            exponent = 113;
            while (!(mantissa & 0x400)) {
                mantissa <<= 1;
                exponent--;
            }
            bits = sign | (exponent << 23) | ((mantissa & 0x3ff) << 13);
        }
    }
    else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    }
    else {
        bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

#define TWO_53 9007199254740992.0
#define TWO_63 9223372036854775808.0
#define TWO_64 18446744073709551616.0

/* Where a double lies beside an integer bound: -1 below, 0 equal, 1 above, 2 for NaN. */
static int double_beside(double d, const bound *b)
{
    if (d != d) {
        return 2;
    }
    double whole = floor(d);
    if (b->kind == BOUND_INT) {
        if (d >= TWO_63 || d < -TWO_63) {
            return d > 0 ? 1 : -1;
        }
        if ((npy_int64)whole != b->i) {
            return (npy_int64)whole < b->i ? -1 : 1;
        }
    }
    else {
        if (d >= TWO_64 || d < 0) {
            return d > 0 ? 1 : -1;
        }
        if ((npy_uint64)whole != b->u) {
            return (npy_uint64)whole < b->u ? -1 : 1;
        }
    }
    return d > whole;
}

/* A bound as one element category sees it, so that the loops compare without branching. */
typedef struct {
    enum { L_NONE, L_ALWAYS, L_NEVER, L_INT, L_UINT, L_DBL } kind;
    npy_int64 i;
    npy_uint64 u;
    double d;
    int strict;
} limit;

/* The limits of a float array: the float nearest an integer bound, strict when that float is
 * on the excluded side of the integer. */
static limit float_limit(const bound *b, int set, int strict, int is_low)
{
    limit l = {L_NONE, 0, 0, 0, strict};
    if (!set) {
        return l;
    }
    l.kind = L_DBL;
    if (b->kind == BOUND_DOUBLE) {
        l.d = b->d;
        return l;
    }
    l.d = b->kind == BOUND_INT ? (double)b->i : (double)b->u;
    if (fabs(l.d) >= TWO_53) {
        int beside = double_beside(l.d, b);
        if (beside != 0) {
            l.strict = is_low ? beside < 0 : beside > 0;
        }
    }
    return l;
}

/* A finite double bound within [lowest, past) as the whole number at or below it, strict
 * when that number is on the excluded side; outside, every element passes or none does. */
static void whole_limit(limit *l, double d, double lowest, double past, int is_low)
{
    if (d != d) {
        l->kind = L_NEVER;
    }
    else if (d >= past) {
        l->kind = is_low ? L_NEVER : L_ALWAYS;
    }
    else if (d < lowest) {
        l->kind = is_low ? L_ALWAYS : L_NEVER;
    }
    else {
        int fraction = d > floor(d);
        l->d = floor(d);
        l->strict = is_low ? l->strict || fraction : l->strict && !fraction;
    }
}

/* The limits of a signed integer array: a uint64 beyond int64 is above every element. */
static limit signed_limit(const bound *b, int set, int strict, int is_low)
{
    limit l = {L_NONE, 0, 0, 0, strict};
    if (!set) {
        return l;
    }
    if (b->kind == BOUND_DOUBLE) {
        l.kind = L_INT;
        whole_limit(&l, b->d, -TWO_63, TWO_63, is_low);
        l.i = l.kind == L_INT ? (npy_int64)l.d : 0;
    }
    else if (b->kind == BOUND_INT) {
        l.kind = L_INT;
        l.i = b->i;
    }
    else {
        l.kind = is_low ? L_NEVER : L_ALWAYS;
    }
    return l;
}

/* The limits of an unsigned or boolean array: a negative bound is below every element. */
static limit unsigned_limit(const bound *b, int set, int strict, int is_low)
{
    limit l = {L_NONE, 0, 0, 0, strict};
    if (!set) {
        return l;
    }
    if (b->kind == BOUND_DOUBLE) {
        l.kind = L_UINT;
        whole_limit(&l, b->d, 0.0, TWO_64, is_low);
        l.u = l.kind == L_UINT ? (npy_uint64)l.d : 0;
    }
    else if (b->kind == BOUND_INT && b->i < 0) {
        l.kind = is_low ? L_ALWAYS : L_NEVER;
    }
    else {
        l.kind = L_UINT;
        l.u = b->kind == BOUND_INT ? (npy_uint64)b->i : b->u;
    }
    return l;
}

/* The loops below accumulate a `bad` flag over a cache-sized block instead of returning at
 * the first failure, which lets the compiler vectorize them; they stop after the first bad
 * block. `x` is contiguous; `step` in elements is 1 unless the run is strided. */
#define BLOCK 4096

#define BLOCK_LOOP(cond)                                     \
    for (npy_intp k = start; k < end; k++) {                 \
        bad |= !(cond);                                      \
    }
#define LIMIT_LOOPS(low_cmp, high_cmp, CONVERT)                                                \
    if (low.kind == L_NEVER || high.kind == L_NEVER) {                                          \
        bad = 1;                                                                                \
    }                                                                                           \
    if (low.kind == L_DBL) {                                                                    \
        if (low.strict) BLOCK_LOOP((double)x[k * step] > low.d)                                 \
        else BLOCK_LOOP((double)x[k * step] >= low.d)                                           \
    }                                                                                           \
    else if (low.kind == L_INT || low.kind == L_UINT) {                                         \
        if (low.strict) BLOCK_LOOP(CONVERT(x[k * step]) > low_cmp)                              \
        else BLOCK_LOOP(CONVERT(x[k * step]) >= low_cmp)                                        \
    }                                                                                           \
    if (high.kind == L_DBL) {                                                                   \
        if (high.strict) BLOCK_LOOP((double)x[k * step] < high.d)                               \
        else BLOCK_LOOP((double)x[k * step] <= high.d)                                          \
    }                                                                                           \
    else if (high.kind == L_INT || high.kind == L_UINT) {                                       \
        if (high.strict) BLOCK_LOOP(CONVERT(x[k * step]) < high_cmp)                            \
        else BLOCK_LOOP(CONVERT(x[k * step]) <= high_cmp)                                       \
    }

/* An infinite bound that only NaN fails needs no loop when the other bound has one, and a
 * lower bound at or above zero already says the elements are nonnegative. */
static void trim_float_limits(limit *low, limit *high, int *nonnegative)
{
    int low_open = low->kind == L_DBL && !low->strict && low->d == -INFINITY;
    int high_open = high->kind == L_DBL && !high->strict && high->d == INFINITY;
    if (high_open && low->kind == L_DBL) {
        high->kind = L_ALWAYS;
    }
    else if (low_open && high->kind == L_DBL) {
        low->kind = L_ALWAYS;
    }
    if (low->kind == L_DBL && !low->strict && low->d >= 0) {
        *nonnegative = 0;
    }
}
static void trim_signed_limits(limit *low, limit *high, npy_int64 lowest, npy_int64 highest,
                               int *nonnegative)
{
    if (low->kind == L_INT) {
        if (low->strict ? low->i < lowest : low->i <= lowest) {
            low->kind = L_ALWAYS;
        }
        else if (low->strict ? low->i >= highest : low->i > highest) {
            low->kind = L_NEVER;
        }
        else if (low->strict ? low->i >= -1 : low->i >= 0) {
            *nonnegative = 0;
        }
    }
    if (high->kind == L_INT) {
        if (high->strict ? high->i > highest : high->i >= highest) {
            high->kind = L_ALWAYS;
        }
        else if (high->strict ? high->i <= lowest : high->i < lowest) {
            high->kind = L_NEVER;
        }
    }
}
static void trim_unsigned_limits(limit *low, limit *high, npy_uint64 highest)
{
    if (low->kind == L_UINT) {
        if (!low->strict && low->u == 0) {
            low->kind = L_ALWAYS;
        }
        else if (low->strict ? low->u >= highest : low->u > highest) {
            low->kind = L_NEVER;
        }
    }
    if (high->kind == L_UINT) {
        if (high->strict ? high->u > highest : high->u >= highest) {
            high->kind = L_ALWAYS;
        }
        else if (high->strict && high->u == 0) {
            high->kind = L_NEVER;
        }
    }
}

/* Both bounds in one loop, for two limits that compare the same way. */
#define PAIR_LOOPS(X, low_value, high_value)                                                   \
    switch (2 * low->strict + high->strict) {                                                   \
        case 0: BLOCK_LOOP((X >= low_value) & (X <= high_value)) break;                         \
        case 1: BLOCK_LOOP((X >= low_value) & (X < high_value)) break;                          \
        case 2: BLOCK_LOOP((X > low_value) & (X <= high_value)) break;                          \
        default: BLOCK_LOOP((X > low_value) & (X < high_value)) break;                          \
    }

/* Whether two limits compare the same way, so that one loop tests both. */
static inline int limits_pair(const limit *low, const limit *high)
{
    return low->kind == high->kind && (low->kind == L_DBL || low->kind == L_INT || low->kind == L_UINT);
}

/* Each check has a second function for a pair of limits; two finite bounds leave no NaN. */
#define DEFINE_FLOAT_CHECK(NAME, CTYPE, FABS, FLOOR, LARGEST)                                   \
    NPY_NOINLINE int NAME##_between(const CTYPE *x, npy_intp n, npy_intp step,                  \
                                    const values_spec *s, const limit *low, const limit *high,  \
                                    int nonnegative)                                            \
    {                                                                                           \
        int finite = s->finite && !(isfinite(low->d) && isfinite(high->d));                     \
        for (npy_intp start = 0; start < n; start += BLOCK) {                                   \
            npy_intp end = start + BLOCK < n ? start + BLOCK : n;                               \
            int bad = 0;                                                                        \
            if (finite) BLOCK_LOOP(FABS(x[k * step]) <= LARGEST)                                \
            if (nonnegative) BLOCK_LOOP(x[k * step] >= 0)                                       \
            if (s->integer) BLOCK_LOOP(x[k * step] == FLOOR(x[k * step]))                       \
            PAIR_LOOPS((double)x[k * step], low->d, high->d)                                    \
            if (bad) {                                                                          \
                return 0;                                                                       \
            }                                                                                   \
        }                                                                                       \
        return 1;                                                                               \
    }                                                                                           \
    static int NAME(const CTYPE *x, npy_intp n, npy_intp step, const values_spec *s)            \
    {                                                                                           \
        limit low = float_limit(&s->low, s->low_set, s->strict_low, 1);                         \
        limit high = float_limit(&s->high, s->high_set, s->strict_high, 0);                     \
        int nonnegative = s->nonnegative;                                                       \
        trim_float_limits(&low, &high, &nonnegative);                                           \
        if (limits_pair(&low, &high)) {                                                         \
            return NAME##_between(x, n, step, s, &low, &high, nonnegative);                     \
        }                                                                                       \
        for (npy_intp start = 0; start < n; start += BLOCK) {                                   \
            npy_intp end = start + BLOCK < n ? start + BLOCK : n;                               \
            int bad = 0;                                                                        \
            if (s->finite) BLOCK_LOOP(FABS(x[k * step]) <= LARGEST)                             \
            if (nonnegative) BLOCK_LOOP(x[k * step] >= 0)                                       \
            if (s->integer) BLOCK_LOOP(x[k * step] == FLOOR(x[k * step]))                       \
            LIMIT_LOOPS(low.d, high.d, (double))                                                \
            if (bad) {                                                                          \
                return 0;                                                                       \
            }                                                                                   \
        }                                                                                       \
        return 1;                                                                               \
    }
#define DEFINE_INTEGER_BETWEEN(NAME, CTYPE, WIDE, FIELD)                                        \
    NPY_NOINLINE int NAME##_between(const CTYPE *x, npy_intp n, npy_intp step, const limit *low, \
                                    const limit *high, int nonnegative)                         \
    {                                                                                           \
        for (npy_intp start = 0; start < n; start += BLOCK) {                                   \
            npy_intp end = start + BLOCK < n ? start + BLOCK : n;                               \
            int bad = 0;                                                                        \
            if (nonnegative) BLOCK_LOOP(x[k * step] >= 0)                                       \
            if (low->kind == L_DBL) {                                                           \
                PAIR_LOOPS((double)x[k * step], low->d, high->d)                                \
            }                                                                                   \
            else {                                                                              \
                PAIR_LOOPS((WIDE)x[k * step], low->FIELD, high->FIELD)                          \
            }                                                                                   \
            if (bad) {                                                                          \
                return 0;                                                                       \
            }                                                                                   \
        }                                                                                       \
        return 1;                                                                               \
    }
#define DEFINE_SIGNED_CHECK(NAME, CTYPE, LOWEST, HIGHEST)                                       \
    DEFINE_INTEGER_BETWEEN(NAME, CTYPE, npy_int64, i)                                           \
    static int NAME(const CTYPE *x, npy_intp n, npy_intp step, const values_spec *s)            \
    {                                                                                           \
        limit low = signed_limit(&s->low, s->low_set, s->strict_low, 1);                        \
        limit high = signed_limit(&s->high, s->high_set, s->strict_high, 0);                    \
        int nonnegative = s->nonnegative;                                                       \
        trim_signed_limits(&low, &high, LOWEST, HIGHEST, &nonnegative);                         \
        if (limits_pair(&low, &high)) {                                                         \
            return NAME##_between(x, n, step, &low, &high, nonnegative);                        \
        }                                                                                       \
        for (npy_intp start = 0; start < n; start += BLOCK) {                                   \
            npy_intp end = start + BLOCK < n ? start + BLOCK : n;                               \
            int bad = 0;                                                                        \
            if (nonnegative) BLOCK_LOOP(x[k * step] >= 0)                                       \
            LIMIT_LOOPS(low.i, high.i, (npy_int64))                                             \
            if (bad) {                                                                          \
                return 0;                                                                       \
            }                                                                                   \
        }                                                                                       \
        return 1;                                                                               \
    }
#define DEFINE_UNSIGNED_CHECK(NAME, CTYPE, HIGHEST)                                             \
    DEFINE_INTEGER_BETWEEN(NAME, CTYPE, npy_uint64, u)                                          \
    static int NAME(const CTYPE *x, npy_intp n, npy_intp step, const values_spec *s)            \
    {                                                                                           \
        limit low = unsigned_limit(&s->low, s->low_set, s->strict_low, 1);                      \
        limit high = unsigned_limit(&s->high, s->high_set, s->strict_high, 0);                  \
        trim_unsigned_limits(&low, &high, HIGHEST);                                             \
        if (limits_pair(&low, &high)) {                                                         \
            return NAME##_between(x, n, step, &low, &high, 0);                                  \
        }                                                                                       \
        for (npy_intp start = 0; start < n; start += BLOCK) {                                   \
            npy_intp end = start + BLOCK < n ? start + BLOCK : n;                               \
            int bad = 0;                                                                        \
            LIMIT_LOOPS(low.u, high.u, (npy_uint64))                                            \
            if (bad) {                                                                          \
                return 0;                                                                       \
            }                                                                                   \
        }                                                                                       \
        return 1;                                                                               \
    }

DEFINE_FLOAT_CHECK(check_double, npy_double, fabs, floor, DBL_MAX)
DEFINE_FLOAT_CHECK(check_float, npy_float, fabsf, floorf, FLT_MAX)
DEFINE_SIGNED_CHECK(check_int8, npy_int8, NPY_MIN_INT8, NPY_MAX_INT8)
DEFINE_SIGNED_CHECK(check_int16, npy_int16, NPY_MIN_INT16, NPY_MAX_INT16)
DEFINE_SIGNED_CHECK(check_int32, npy_int32, NPY_MIN_INT32, NPY_MAX_INT32)
DEFINE_SIGNED_CHECK(check_int64, npy_int64, NPY_MIN_INT64, NPY_MAX_INT64)
DEFINE_UNSIGNED_CHECK(check_uint8, npy_uint8, NPY_MAX_UINT8)
DEFINE_UNSIGNED_CHECK(check_uint16, npy_uint16, NPY_MAX_UINT16)
DEFINE_UNSIGNED_CHECK(check_uint32, npy_uint32, NPY_MAX_UINT32)
DEFINE_UNSIGNED_CHECK(check_uint64, npy_uint64, NPY_MAX_UINT64)

/* Half floats are converted to a block of floats first. */
static int check_half(const npy_uint16 *x, npy_intp n, npy_intp step, const values_spec *s)
{
    float block[BLOCK];
    for (npy_intp start = 0; start < n; start += BLOCK) {
        npy_intp end = start + BLOCK < n ? start + BLOCK : n;
        for (npy_intp k = start; k < end; k++) {
            block[k - start] = half_to_float(x[k * step]);
        }
        if (!check_float(block, end - start, 1, s)) {
            return 0;
        }
    }
    return 1;
}

/* Whether every element of a run passes; `step` is in elements. */
NPY_NOINLINE int values_run(int typenum, const char *p, npy_intp n, npy_intp step,
                            const values_spec *s)
{
    switch (typenum) {
        case NPY_BOOL: return check_uint8((const npy_uint8 *)p, n, step, s);
        case NPY_BYTE: return check_int8((const npy_int8 *)p, n, step, s);
        case NPY_UBYTE: return check_uint8((const npy_uint8 *)p, n, step, s);
        case NPY_SHORT: return check_int16((const npy_int16 *)p, n, step, s);
        case NPY_USHORT: return check_uint16((const npy_uint16 *)p, n, step, s);
        case NPY_INT: return check_int32((const npy_int32 *)p, n, step, s);
        case NPY_UINT: return check_uint32((const npy_uint32 *)p, n, step, s);
        case NPY_LONG:
        case NPY_LONGLONG:
            return sizeof(npy_long) == 8 || typenum == NPY_LONGLONG
                       ? check_int64((const npy_int64 *)p, n, step, s)
                       : check_int32((const npy_int32 *)p, n, step, s);
        case NPY_ULONG:
        case NPY_ULONGLONG:
            return sizeof(npy_ulong) == 8 || typenum == NPY_ULONGLONG
                       ? check_uint64((const npy_uint64 *)p, n, step, s)
                       : check_uint32((const npy_uint32 *)p, n, step, s);
        case NPY_HALF: return check_half((const npy_uint16 *)p, n, step, s);
        case NPY_FLOAT: return check_float((const npy_float *)p, n, step, s);
        case NPY_DOUBLE: return check_double((const npy_double *)p, n, step, s);
        default: return -1; /* GCOV_EXCL_LINE */
    }
}

/* The dtypes the element-wise checks handle. */
static int values_supported(int typenum)
{
    return typenum == NPY_BOOL || (is_real_type(typenum) && typenum != NPY_LONGDOUBLE);
}

#define RELEASE_GIL_FROM 65536

static npy_intp abs_stride(npy_intp stride)
{
    return stride < 0 ? -stride : stride;
}

/* The length from which the axis of the smallest stride makes a good inner loop. */
#define LONG_RUN 16

/* Put the axes of an array in order of stride, joining those that continue one another, with
 * the one to loop over innermost first. The number of axes left, at least one. */
static int memory_order(PyArrayObject *array, npy_intp *dims, npy_intp *strides)
{
    int n = 0;
    for (int i = PyArray_NDIM(array) - 1; i >= 0; i--) {
        npy_intp dim = PyArray_DIM(array, i), stride = PyArray_STRIDE(array, i);
        int k = n++;
        for (; k > 0 && abs_stride(strides[k - 1]) > abs_stride(stride); k--) {
            dims[k] = dims[k - 1];
            strides[k] = strides[k - 1];
        }
        dims[k] = dim;
        strides[k] = stride;
    }
    int last = 0;
    for (int i = 1; i < n; i++) {
        if (strides[i] == strides[last] * dims[last]) {
            dims[last] *= dims[i];
        }
        else {
            last++;
            dims[last] = dims[i];
            strides[last] = strides[i];
        }
    }
    int inner = 0;
    for (int i = 1; i <= last && dims[inner] < LONG_RUN; i++) {
        if (dims[i] > dims[inner]) {
            inner = i;
        }
    }
    npy_intp dim = dims[inner], stride = strides[inner];
    dims[inner] = dims[0];
    strides[inner] = strides[0];
    dims[0] = dim;
    strides[0] = stride;
    return last + 1;
}

/* Whether every element of an array of any strides passes, each block of elements gathered
 * into a buffer instead of the array copied whole. The items are 1, 2, 4 or 8 bytes wide. */
NPY_NOINLINE int values_gathered(PyArrayObject *array, int typenum, const values_spec *s)
{
    npy_intp dims[MAXDIMS], strides[MAXDIMS], index[MAXDIMS] = {0};
    int ndim = memory_order(array, dims, strides);
    size_t size = (size_t)PyArray_ITEMSIZE(array);
    npy_intp inner = dims[0], step = strides[0];
    npy_uint64 block[BLOCK];
    char *buffer = (char *)block;
    npy_intp filled = 0;
    const char *run = PyArray_BYTES(array);
#define GATHER(CTYPE)                                                            \
    for (npy_intp k = 0; k < take; k++, p += step) {                             \
        memcpy(buffer + (size_t)(filled + k) * sizeof(CTYPE), p, sizeof(CTYPE)); \
    }
    for (;;) {
        const char *p = run;
        npy_intp left = inner;
        while (left > 0) {
            npy_intp take = left < BLOCK - filled ? left : BLOCK - filled;
            if (step == (npy_intp)size) {
                memcpy(buffer + (size_t)filled * size, p, (size_t)take * size);
                p += take * step;
            }
            else switch (size) {
                case 1: GATHER(npy_uint8) break;
                case 2: GATHER(npy_uint16) break;
                case 4: GATHER(npy_uint32) break;
                default: GATHER(npy_uint64) break;
            }
            filled += take;
            left -= take;
            if (filled == BLOCK) {
                if (values_run(typenum, buffer, filled, 1, s) != 1) {
                    return 0;
                }
                filled = 0;
            }
        }
        /* The next run, stepping through the other dimensions */
        int j = 1;
        for (; j < ndim; j++) {
            run += strides[j];
            if (++index[j] < dims[j]) {
                break;
            }
            run -= strides[j] * dims[j];
            index[j] = 0;
        }
        if (j >= ndim) {
            break;
        }
    }
#undef GATHER
    return filled == 0 || values_run(typenum, buffer, filled, 1, s) == 1;
}

/* Whether every element of the array passes. 1, 0, or -1 to fall back. */
static int values_ok(PyArrayObject *array, const values_spec *s)
{
    int typenum = PyArray_TYPE(array);
    if (!values_supported(typenum) || !PyArray_ISNOTSWAPPED(array)) {
        return -1;
    }
    npy_intp n = PyArray_SIZE(array);
    if (n == 0) {
        return 1;
    }
    /* Integers are finite whole numbers, and unsigned ones are not negative */
    if (!PyTypeNum_ISFLOAT(typenum) && !s->low_set && !s->high_set &&
        !(s->nonnegative && PyTypeNum_ISSIGNED(typenum))) {
        return 1;
    }
    npy_intp itemsize = PyArray_ITEMSIZE(array), step = 0;
    if (PyArray_IS_C_CONTIGUOUS(array) || PyArray_IS_F_CONTIGUOUS(array)) {
        step = 1;
    }
    else if (PyArray_NDIM(array) == 1 && PyArray_STRIDE(array, 0) % itemsize == 0 &&
             PyArray_STRIDE(array, 0) > 0) {
        step = PyArray_STRIDE(array, 0) / itemsize;
    }
    const char *p = PyArray_BYTES(array);
    int whole = PyTypeNum_ISSIGNED(typenum) && itemsize == 8;
    PyThreadState *state = n >= RELEASE_GIL_FROM ? PyEval_SaveThread() : NULL;
    /* Any layout but a contiguous or evenly strided one is gathered */
    int result = step == 0               ? values_gathered(array, typenum, s)
                 : typenum == NPY_DOUBLE ? check_double((const npy_double *)p, n, step, s)
                 : whole                 ? check_int64((const npy_int64 *)p, n, step, s)
                                         : values_run(typenum, p, n, step, s);
    if (state != NULL) {
        PyEval_RestoreThread(state);
    }
    return result;
}

/* ---- Bounds ----------------------------------------------------------------------------- */

/* Element `index` of a real array as a bound, widened the way `.item()` and NumPy's
 * comparison promotion see it. 0 when the array is not one the fast path compares. */
static int read_bound(PyArrayObject *array, npy_intp index, bound *b)
{
    int typenum = PyArray_TYPE(array);
    if (!PyArray_ISNOTSWAPPED(array) || is_masked((PyObject *)array)) {
        return 0;
    }
    const char *p = PyArray_BYTES(array) + (PyArray_NDIM(array) ? index * PyArray_STRIDE(array, 0) : 0);
#define READ(CTYPE, FIELD, KIND)          \
    do {                                  \
        CTYPE raw;                        \
        memcpy(&raw, p, sizeof raw);      \
        b->FIELD = raw;                   \
        b->kind = KIND;                   \
    } while (0)
    switch (typenum) {
        case NPY_BYTE: READ(npy_byte, i, BOUND_INT); break;
        case NPY_SHORT: READ(npy_short, i, BOUND_INT); break;
        case NPY_INT: READ(npy_int, i, BOUND_INT); break;
        case NPY_LONG: READ(npy_long, i, BOUND_INT); break;
        case NPY_LONGLONG: READ(npy_longlong, i, BOUND_INT); break;
        case NPY_UBYTE: READ(npy_ubyte, u, BOUND_UINT); break;
        case NPY_USHORT: READ(npy_ushort, u, BOUND_UINT); break;
        case NPY_UINT: READ(npy_uint, u, BOUND_UINT); break;
        case NPY_ULONG: READ(npy_ulong, u, BOUND_UINT); break;
        case NPY_ULONGLONG: READ(npy_ulonglong, u, BOUND_UINT); break;
        case NPY_HALF: {
            npy_uint16 raw;
            memcpy(&raw, p, sizeof raw);
            b->d = half_to_float(raw);
            b->kind = BOUND_DOUBLE;
            break;
        }
        case NPY_FLOAT: READ(npy_float, d, BOUND_DOUBLE); break;
        case NPY_DOUBLE: READ(npy_double, d, BOUND_DOUBLE); break;
        default: return 0;
    }
#undef READ
    /* A Python int that fits is an int64 again once it becomes an array */
    if (b->kind == BOUND_UINT && b->u <= (npy_uint64)NPY_MAX_INT64) {
        b->i = (npy_int64)b->u;
        b->kind = BOUND_INT;
    }
    return 1;
}

/* Whether low <= high, the way check_sorted decides it for the two elements. */
static int bounds_ordered(const bound *low, const bound *high)
{
    if (low->kind == BOUND_DOUBLE && high->kind == BOUND_DOUBLE) {
        return low->d <= high->d;
    }
    if (low->kind == BOUND_DOUBLE) {
        int beside = double_beside(low->d, high);
        return beside == -1 || beside == 0;
    }
    if (high->kind == BOUND_DOUBLE) {
        int beside = double_beside(high->d, low);
        return beside == 0 || beside == 1;
    }
    /* A bound is unsigned only beyond the int64 range */
    if (low->kind != high->kind) {
        return high->kind == BOUND_UINT;
    }
    return low->kind == BOUND_INT ? low->i <= high->i : low->u <= high->u;
}

/* _validate_real_value: a real scalar as a bound. 1, or 0 when Python would raise. */
static int scalar_bound(PyObject *value, bound *b)
{
    if (PyBool_Check(value)) {
        return 0;
    }
    if (PyFloat_Check(value)) {
        b->kind = BOUND_DOUBLE;
        b->d = PyFloat_AsDouble(value);
        return 1;
    }
    if (PyLong_Check(value)) {
        int overflow;
        long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
        if (overflow == 0) {
            b->kind = BOUND_INT;
            b->i = v;
            return 1;
        }
        if (overflow > 0) {
            unsigned long long u = PyLong_AsUnsignedLongLong(value);
            if (u == (unsigned long long)-1 && PyErr_Occurred()) {
                PyErr_Clear();
                return 0;
            }
            b->kind = BOUND_UINT;
            b->u = u;
            return 1;
        }
        return 0;
    }
    PyArrayObject *array = (PyArrayObject *)PyArray_FromAny(value, NULL, 0, 0, 0, NULL);
    if (array == NULL) {
        PyErr_Clear();
        return 0;
    }
    int ok = PyArray_NDIM(array) == 0 && read_bound(array, 0, b);
    Py_DECREF(array);
    return ok;
}

/* An exact float, or an exact int that fits 64 bits, as a bound. 1, or 0 for anything else. */
static int plain_bound(PyObject *value, bound *b)
{
    if (PyFloat_CheckExact(value)) {
        b->kind = BOUND_DOUBLE;
        b->d = PyFloat_AsDouble(value);
        return 1;
    }
    if (!PyLong_CheckExact(value)) {
        return 0;
    }
    int overflow;
    long long whole = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow != 0) {
        return scalar_bound(value, b);
    }
    b->kind = BOUND_INT;
    b->i = whole;
    return 1;
}

/* Whether NumPy may have rounded an integer to make this element of a double array. */
static int maybe_rounded(const bound *b)
{
    return b->kind == BOUND_DOUBLE && fabs(b->d) >= TWO_53 && fabs(b->d) <= DBL_MAX;
}

/* check_range's rng: two ordered real numbers as bounds. 1, or 0 when Python would raise. */
static int range_bounds(PyObject *rng, bound *low, bound *high)
{
    if ((PyList_CheckExact(rng) && PyList_Size(rng) == 2) ||
        (PyTuple_CheckExact(rng) && PyTuple_Size(rng) == 2)) {
        int is_list = PyList_CheckExact(rng);
        PyObject *first = is_list ? PyList_GetItem(rng, 0) : PyTuple_GetItem(rng, 0);
        PyObject *second = is_list ? PyList_GetItem(rng, 1) : PyTuple_GetItem(rng, 1);
        if (plain_bound(first, low) && plain_bound(second, high)) {
            return bounds_ordered(low, high);
        }
    }
    PyArrayObject *array = (PyArrayObject *)PyArray_FromAny(rng, NULL, 0, 0, 0, NULL);
    if (array == NULL) {
        PyErr_Clear();
        return 0;
    }
    int ok = PyArray_NDIM(array) == 1 && PyArray_DIM(array, 0) == 2 &&
             read_bound(array, 0, low) && read_bound(array, 1, high) && bounds_ordered(low, high);
    /* Python compares the integers as given, and a sequence may hold one the array rounded */
    if (ok && !PyArray_Check(rng) && (maybe_rounded(low) || maybe_rounded(high))) {
        ok = 0;
    }
    Py_DECREF(array);
    return ok;
}

/* ---- Sorted ----------------------------------------------------------------------------- */

#define DEFINE_SORTED(NAME, CTYPE)                                                             \
    static int NAME(const CTYPE *x, npy_intp n, npy_intp step, int mode)                        \
    {                                                                                           \
        for (npy_intp start = 1; start < n; start += BLOCK) {                                   \
            npy_intp end = start + BLOCK < n ? start + BLOCK : n;                               \
            int bad = 0;                                                                        \
            switch (mode) {                                                                     \
                case 0: BLOCK_LOOP(x[(k - 1) * step] <= x[k * step]) break;                     \
                case 1: BLOCK_LOOP(x[(k - 1) * step] < x[k * step]) break;                      \
                case 2: BLOCK_LOOP(x[(k - 1) * step] >= x[k * step]) break;                     \
                default: BLOCK_LOOP(x[(k - 1) * step] > x[k * step]) break;                     \
            }                                                                                   \
            if (bad) {                                                                          \
                return 0;                                                                       \
            }                                                                                   \
        }                                                                                       \
        return 1;                                                                               \
    }

DEFINE_SORTED(sorted_int8, npy_int8)
DEFINE_SORTED(sorted_int16, npy_int16)
DEFINE_SORTED(sorted_int32, npy_int32)
DEFINE_SORTED(sorted_int64, npy_int64)
DEFINE_SORTED(sorted_uint8, npy_uint8)
DEFINE_SORTED(sorted_uint16, npy_uint16)
DEFINE_SORTED(sorted_uint32, npy_uint32)
DEFINE_SORTED(sorted_uint64, npy_uint64)
DEFINE_SORTED(sorted_float, npy_float)
DEFINE_SORTED(sorted_double, npy_double)
DEFINE_SORTED(sorted_longdouble, npy_longdouble)

static int sorted_half(const npy_uint16 *x, npy_intp n, npy_intp step, int mode)
{
    float block[BLOCK + 1];
    for (npy_intp start = 0; start + 1 < n; start += BLOCK) {
        npy_intp end = start + BLOCK + 1 < n ? start + BLOCK + 1 : n;
        for (npy_intp k = start; k < end; k++) {
            block[k - start] = half_to_float(x[k * step]);
        }
        if (!sorted_float(block, end - start, 1, mode)) {
            return 0;
        }
    }
    return 1;
}

/* Whether one run along the axis is sorted; mode: 0 <=, 1 <, 2 >=, 3 >. `step` in elements. */
static int sorted_run(int typenum, const char *p, npy_intp n, npy_intp step, int mode)
{
    switch (typenum) {
        case NPY_BOOL: return sorted_uint8((const npy_uint8 *)p, n, step, mode);
        case NPY_BYTE: return sorted_int8((const npy_int8 *)p, n, step, mode);
        case NPY_UBYTE: return sorted_uint8((const npy_uint8 *)p, n, step, mode);
        case NPY_SHORT: return sorted_int16((const npy_int16 *)p, n, step, mode);
        case NPY_USHORT: return sorted_uint16((const npy_uint16 *)p, n, step, mode);
        case NPY_INT: return sorted_int32((const npy_int32 *)p, n, step, mode);
        case NPY_UINT: return sorted_uint32((const npy_uint32 *)p, n, step, mode);
        case NPY_LONG:
        case NPY_LONGLONG:
            return sizeof(npy_long) == 8 || typenum == NPY_LONGLONG
                       ? sorted_int64((const npy_int64 *)p, n, step, mode)
                       : sorted_int32((const npy_int32 *)p, n, step, mode);
        case NPY_ULONG:
        case NPY_ULONGLONG:
            return sizeof(npy_ulong) == 8 || typenum == NPY_ULONGLONG
                       ? sorted_uint64((const npy_uint64 *)p, n, step, mode)
                       : sorted_uint32((const npy_uint32 *)p, n, step, mode);
        case NPY_HALF: return sorted_half((const npy_uint16 *)p, n, step, mode);
        case NPY_FLOAT: return sorted_float((const npy_float *)p, n, step, mode);
        case NPY_DOUBLE: return sorted_double((const npy_double *)p, n, step, mode);
        case NPY_LONGDOUBLE: return sorted_longdouble((const npy_longdouble *)p, n, step, mode);
        default: return -1; /* GCOV_EXCL_LINE */
    }
}

/* check_sorted's axis: -1 by default, None to flatten, else an in-range int or NumPy
 * integer. Returns the axis, NDIM for None, or -2 for any other value. */
static int read_axis(PyObject *axis_obj, int ndim)
{
    if (axis_obj == NULL) {
        return ndim - 1;
    }
    if (axis_obj == Py_None) {
        return ndim;
    }
    if (!(PyLong_CheckExact(axis_obj) || PyArray_IsScalar(axis_obj, Integer))) {
        return -2;
    }
    long value = PyLong_AsLong(axis_obj);
    if ((value == -1 && PyErr_Occurred()) || value < -ndim || value > ndim - 1) {
        PyErr_Clear();
        return -2;
    }
    int axis = (int)value;
    return axis < 0 ? axis + ndim : axis;
}

/* check_sorted. 1, 0, or -1 to fall back. */
static int sorted_ok(PyArrayObject *array, int ascending, int strict, PyObject *axis_obj)
{
    int typenum = PyArray_TYPE(array);
    if (!(typenum == NPY_BOOL || is_real_type(typenum)) || !PyArray_ISNOTSWAPPED(array)) {
        return -1;
    }
    int ndim = PyArray_NDIM(array);
    if (ndim == 0) {
        return 1;
    }
    int axis = read_axis(axis_obj, ndim);
    if (axis == -2) {
        return -1;
    }
    int mode = ascending ? (strict ? 1 : 0) : (strict ? 3 : 2);
    npy_intp size = PyArray_SIZE(array);
    if (size < 2) {
        return 1;
    }
    PyObject *owned = NULL;
    PyArrayObject *walk = array;
    if (axis == ndim) {
        /* ravel(order='A'): a contiguous array is already flat in memory */
        if (!(PyArray_IS_C_CONTIGUOUS(array) || PyArray_IS_F_CONTIGUOUS(array))) {
            owned = PyArray_Ravel(array, NPY_ANYORDER);
            if (owned == NULL) {
                PyErr_Clear();
                return -1;
            }
            walk = (PyArrayObject *)owned;
        }
    }
    npy_intp itemsize = PyArray_ITEMSIZE(array);
    npy_intp stride = axis == ndim ? (PyArray_NDIM(walk) == 1 ? PyArray_STRIDE(walk, 0) : itemsize)
                                   : PyArray_STRIDE(array, axis);
    if (stride <= 0 || stride % itemsize != 0) {
        /* Reversed or unaligned views are rare; a C-ordered copy is walked instead */
        PyObject *copy = PyArray_NewCopy(array, NPY_CORDER);
        Py_XDECREF(owned);
        if (copy == NULL) {
            PyErr_Clear();
            return -1;
        }
        owned = copy;
        walk = array = (PyArrayObject *)copy;
        stride = axis == ndim ? itemsize : PyArray_STRIDE(array, axis);
    }
    npy_intp step = stride / itemsize;
    PyThreadState *state = size >= RELEASE_GIL_FROM ? PyEval_SaveThread() : NULL;
    int result;
    if (axis == ndim) {
        result = sorted_run(typenum, PyArray_BYTES(walk), size, step, mode);
    }
    else {
        /* Every run along the axis, stepping through the other dimensions */
        npy_intp n = PyArray_DIM(array, axis);
        npy_intp dims[MAXDIMS], strides[MAXDIMS], index[MAXDIMS];
        int m = 0;
        for (int i = 0; i < ndim; i++) {
            if (i != axis) {
                dims[m] = PyArray_DIM(array, i);
                strides[m] = PyArray_STRIDE(array, i);
                index[m] = 0;
                m++;
            }
        }
        const char *p = PyArray_BYTES(array);
        result = 1;
        while (result == 1) {
            result = sorted_run(typenum, p, n, step, mode);
            int j = m - 1;
            for (; j >= 0; j--) {
                p += strides[j];
                if (++index[j] < dims[j]) {
                    break;
                }
                p -= strides[j] * dims[j];
                index[j] = 0;
            }
            if (j < 0) {
                break;
            }
        }
    }
    if (state != NULL) {
        PyEval_RestoreThread(state);
    }
    Py_XDECREF(owned);
    return result;
}

/* ---- Unique ----------------------------------------------------------------------------- */

/* Whether `n` contiguous integers of `typenum` are all different, by marking each in a bitmap
 * over their range: 1, 0, or -1 when the range is too wide for one. */
static int unique_in_bitmap(const char *data, npy_intp n, int typenum, size_t itemsize)
{
    /* Flipping the sign bit orders signed values as unsigned ones */
    npy_uint64 flip = PyTypeNum_ISSIGNED(typenum) ? (npy_uint64)1 << (8 * itemsize - 1) : 0;
    npy_uint64 low = NPY_MAX_UINT64, high = 0;
#define KEY(type, k) ((npy_uint64)((const type *)data)[k] ^ flip)
#define EACH(body)                                              \
    switch (itemsize) {                                         \
        case 1: { for (npy_intp k = 0; k < n; k++) { npy_uint64 x = KEY(npy_uint8, k); body } } break;  \
        case 2: { for (npy_intp k = 0; k < n; k++) { npy_uint64 x = KEY(npy_uint16, k); body } } break; \
        case 4: { for (npy_intp k = 0; k < n; k++) { npy_uint64 x = KEY(npy_uint32, k); body } } break; \
        case 8: { for (npy_intp k = 0; k < n; k++) { npy_uint64 x = KEY(npy_uint64, k); body } } break; \
        default: return -1;                                     \
    }
    EACH(low = x < low ? x : low; high = x > high ? x : high;)
    npy_uint64 span = high - low;
    /* More elements than values between the extremes cannot all differ */
    if (span < (npy_uint64)n - 1) {
        return 0;
    }
    if (span >= (npy_uint64)n * 64) {
        return -1;
    }
    unsigned char *seen = PyMem_Calloc((size_t)(span / 8) + 1, 1);
    if (seen == NULL) {
        return -1; /* GCOV_EXCL_LINE */
    }
    int unique = 1;
    EACH(npy_uint64 at = x - low; unsigned char bit = (unsigned char)(1u << (at & 7));
         if (seen[at >> 3] & bit) { unique = 0; break; }
         seen[at >> 3] |= bit;)
#undef EACH
#undef KEY
    PyMem_Free(seen);
    return unique;
}

/* Whether unique_ok decides for the array's dtype instead of falling back. */
static int unique_supported(PyArrayObject *array)
{
    return values_supported(PyArray_TYPE(array)) && PyArray_ISNOTSWAPPED(array);
}

/* check_unique: whether no two elements are equal, NaN equal to NaN with `equal_nan`. 1, 0,
 * or -1 to fall back. */
static int unique_ok(PyArrayObject *array, int equal_nan)
{
    int typenum = PyArray_TYPE(array);
    if (!unique_supported(array)) {
        return -1;
    }
    npy_intp n = PyArray_SIZE(array);
    if (n < 2) {
        return 1;
    }
    /* Strictly increasing or decreasing elements are unique, and need no copy */
    if (sorted_ok(array, 1, 1, Py_None) == 1 || sorted_ok(array, 0, 1, Py_None) == 1) {
        return 1;
    }
    size_t width = (size_t)PyArray_ITEMSIZE(array);
    int marks = PyTypeNum_ISINTEGER(typenum);
    if (marks && PyArray_ISCARRAY_RO(array)) {
        int different = unique_in_bitmap(PyArray_BYTES(array), n, typenum, width);
        if (different >= 0) {
            return different;
        }
        marks = 0;
    }
    PyObject *sorted = PyArray_Flatten(array, NPY_CORDER);
    if (sorted == NULL) {
        PyErr_Clear();
        return -1;
    }
    if (marks) {
        int different = unique_in_bitmap(PyArray_BYTES((PyArrayObject *)sorted), n, typenum, width);
        if (different >= 0) {
            Py_DECREF(sorted);
            return different;
        }
    }
    /* Sorting puts equal elements side by side, with every NaN at the end */
    if (PyArray_Sort((PyArrayObject *)sorted, 0, NPY_QUICKSORT) < 0) {
        PyErr_Clear(); /* GCOV_EXCL_LINE */
        Py_DECREF(sorted); /* GCOV_EXCL_LINE */
        return -1; /* GCOV_EXCL_LINE */
    }
    const char *p = PyArray_BYTES((PyArrayObject *)sorted);
    size_t itemsize = (size_t)PyArray_ITEMSIZE(array);
    int unique = 1;
    for (npy_intp k = 1; unique && k < n; k++) {
        const char *here = p + (size_t)k * itemsize, *before = here - itemsize;
        if (typenum == NPY_DOUBLE) {
            npy_double x = ((const npy_double *)p)[k], y = ((const npy_double *)p)[k - 1];
            unique = x != y && !(equal_nan && x != x && y != y);
        }
        else if (typenum == NPY_FLOAT) {
            npy_float x = ((const npy_float *)p)[k], y = ((const npy_float *)p)[k - 1];
            unique = x != y && !(equal_nan && x != x && y != y);
        }
        else if (typenum == NPY_HALF) {
            float x = half_to_float(((const npy_uint16 *)p)[k]);
            float y = half_to_float(((const npy_uint16 *)p)[k - 1]);
            unique = x != y && !(equal_nan && x != x && y != y);
        }
        else {
            unique = memcmp(here, before, itemsize) != 0;
        }
    }
    Py_DECREF(sorted);
    return unique;
}

/* must_be_sorted: True for the defaults or a dict of check_sorted's keywords. 1, or 0 when
 * Python would raise or the fast path does not read it. */
static int read_sorted_spec(PyObject *spec, int *ascending, int *strict, PyObject **axis)
{
    *ascending = 1;
    *strict = 0;
    *axis = NULL;
    if (PyBool_Check(spec)) {
        return 1;
    }
    if (!PyDict_Check(spec)) {
        return 0;
    }
    Py_ssize_t seen = 0;
    PyObject *item;
    if ((item = PyDict_GetItemString(spec, "ascending")) != NULL) {
        seen++;
        *ascending = truth(item, 1);
    }
    if ((item = PyDict_GetItemString(spec, "strict")) != NULL) {
        seen++;
        *strict = truth(item, 0);
    }
    if ((item = PyDict_GetItemString(spec, "axis")) != NULL) {
        seen++;
        *axis = item;
    }
    if (*ascending < 0 || *strict < 0) {
        PyErr_Clear();
        return 0;
    }
    return seen == PyDict_Size(spec);
}

/* ---- Small input ------------------------------------------------------------------------ */

#define SMALL 16

/* A float, NumPy float64, int or NumPy default integer, or a flat tuple or list of them, read
 * without an array. */
typedef struct {
    npy_intp n;         /* how many elements */
    int ndim;           /* 0 for a number, 1 for a sequence */
    int integer;        /* whether every element is an int, as NumPy types the array */
    double d[SMALL];    /* the elements as float64 */
    npy_int64 i[SMALL]; /* the elements as int64, when every one is an int */
} small;

/* The type NumPy gives an array of Python ints and whether it is 32 bits wide, set once at
 * import. */
static int default_int, default_int_is_narrow;
/* The NumPy scalar type of that array. */
static PyTypeObject *default_int_scalar;

/* Ask NumPy for the type of an array of Python ints. */
static int find_default_int(void)
{
    PyObject *zero = PyLong_FromLong(0);
    PyObject *array = zero == NULL ? NULL : PyArray_FromAny(zero, NULL, 0, 0, 0, NULL);
    Py_XDECREF(zero);
    if (array == NULL) {
        return -1; /* GCOV_EXCL_LINE */
    }
    default_int = PyArray_TYPE((PyArrayObject *)array);
    default_int_is_narrow = PyArray_ITEMSIZE((PyArrayObject *)array) == 4;
    default_int_scalar = PyArray_DESCR((PyArrayObject *)array)->typeobj;
    Py_INCREF((PyObject *)default_int_scalar);
    Py_DECREF(array);
    return 0;
}

/* Read one element. 0 for anything but a float, a NumPy float64, an int that fits int64 or a
 * NumPy integer of the default type. */
static int read_small_item(PyObject *item, small *s, npy_intp k)
{
    if (PyFloat_CheckExact(item) || Py_TYPE(item) == &PyDoubleArrType_Type) {
        s->d[k] = PyFloat_AsDouble(item);
        s->integer = 0;
        return 1;
    }
    if (!PyLong_CheckExact(item) && Py_TYPE(item) != default_int_scalar) {
        return 0;
    }
    int overflow;
    long long value = PyLong_AsLongLongAndOverflow(item, &overflow);
    if (overflow != 0 || (value == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return 0;
    }
    s->i[k] = value;
    s->d[k] = (double)value;
    return 1;
}

/* Read `obj` into `s`. 0 when it is not small input, which then goes through NumPy. */
static int read_small(PyObject *obj, small *s)
{
    s->integer = 1;
    if (PyTuple_CheckExact(obj) || PyList_CheckExact(obj)) {
        int is_tuple = PyTuple_CheckExact(obj);
        Py_ssize_t n = is_tuple ? PyTuple_Size(obj) : PyList_Size(obj);
        if (n < 1 || n > SMALL) {
            return 0;
        }
        for (Py_ssize_t k = 0; k < n; k++) {
            PyObject *item = is_tuple ? PyTuple_GetItem(obj, k) : PyList_GetItem(obj, k);
            if (!read_small_item(item, s, k)) {
                return 0;
            }
        }
        s->n = n;
        s->ndim = 1;
        return 1;
    }
    s->n = 1;
    s->ndim = 0;
    return read_small_item(obj, s, 0);
}
