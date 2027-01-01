/* validate.c: the validate_* functions. */

static const char *const ARRAY_NAMES[] = {
    "arr",
    "must_have_shape",
    "must_have_ndim",
    "must_have_dtype",
    "must_have_length",
    "must_have_min_length",
    "must_have_max_length",
    "must_be_nonnegative",
    "must_be_finite",
    "must_be_real",
    "must_be_integer",
    "must_be_sorted",
    "must_be_unique",
    "must_be_in_range",
    "strict_lower_bound",
    "strict_upper_bound",
    "reshape_to",
    "broadcast_to",
    "dtype_out",
    "as_any",
    "copy",
    "to_list",
    "to_tuple",
    "name",
};
enum {
    A_ARR,
    A_SHAPE,
    A_NDIM,
    A_DTYPE,
    A_LENGTH,
    A_MIN_LENGTH,
    A_MAX_LENGTH,
    A_NONNEGATIVE,
    A_FINITE,
    A_REAL,
    A_INTEGER,
    A_SORTED,
    A_UNIQUE,
    A_RANGE,
    A_STRICT_LOWER,
    A_STRICT_UPPER,
    A_RESHAPE,
    A_BROADCAST,
    A_DTYPE_OUT,
    A_AS_ANY,
    A_COPY,
    A_TO_LIST,
    A_TO_TUPLE,
    A_NAME,
    A_COUNT,
};
static params ARRAY_PARAMS = {ARRAY_NAMES, NULL, A_COUNT, 1, 1};
static PyObject *THREE_BY_THREE, *TRANSFORM_SHAPES;

/* The array NumPy makes of small input: a new reference, or NULL with no error set. */
static PyObject *small_array(const small *s)
{
    npy_intp n = s->n;
    int narrow = s->integer && default_int_is_narrow;
    for (npy_intp k = 0; narrow && k < n; k++) {
        /* NumPy widens the array for an int beyond the default integer */
        if (s->i[k] < NPY_MIN_INT32 || s->i[k] > NPY_MAX_INT32) { /* GCOV_EXCL_LINE */
            return NULL; /* GCOV_EXCL_LINE */
        }
    }
    PyObject *array = PyArray_SimpleNew(s->ndim, &n, s->integer ? default_int : NPY_DOUBLE);
    if (array == NULL) {
        PyErr_Clear(); /* GCOV_EXCL_LINE */
        return NULL; /* GCOV_EXCL_LINE */
    }
    void *data = PyArray_DATA((PyArrayObject *)array);
    if (!s->integer) {
        memcpy(data, s->d, (size_t)n * sizeof(double));
    }
    else if (!narrow) {
        memcpy(data, s->i, (size_t)n * sizeof(npy_int64));
    }
    else {
        for (npy_intp k = 0; k < n; k++) { /* GCOV_EXCL_LINE */
            ((npy_int32 *)data)[k] = (npy_int32)s->i[k]; /* GCOV_EXCL_LINE */
        }
    }
    return array;
}

/* Whether a list or tuple item is a float or a NumPy float64. */
static inline int float_item(PyObject *item)
{
    return PyFloat_CheckExact(item) || Py_TYPE(item) == &PyDoubleArrType_Type;
}

/* The array NumPy makes of a flat list or tuple of floats and ints that is longer than small
 * input: a new reference, or NULL with no error set for anything else. */
static PyObject *flat_array(PyObject *obj)
{
    int is_tuple = PyTuple_CheckExact(obj);
    if (!is_tuple && !PyList_CheckExact(obj)) {
        return NULL;
    }
    npy_intp n = is_tuple ? PyTuple_Size(obj) : PyList_Size(obj);
    if (n <= SMALL) {
        return NULL;
    }
    /* One float makes the array float64, as NumPy types it */
    int integer = 1;
    for (npy_intp k = 0; k < n; k++) {
        PyObject *item = is_tuple ? PyTuple_GetItem(obj, k) : PyList_GetItem(obj, k);
        if (float_item(item)) {
            integer = 0;
        }
        else if (!PyLong_CheckExact(item)) {
            return NULL;
        }
    }
    PyObject *array = PyArray_SimpleNew(1, &n, integer ? default_int : NPY_DOUBLE);
    if (array == NULL) {
        PyErr_Clear(); /* GCOV_EXCL_LINE */
        return NULL; /* GCOV_EXCL_LINE */
    }
    void *data = PyArray_DATA((PyArrayObject *)array);
    for (npy_intp k = 0; k < n; k++) {
        PyObject *item = is_tuple ? PyTuple_GetItem(obj, k) : PyList_GetItem(obj, k);
        if (!integer && float_item(item)) {
            ((npy_double *)data)[k] = PyFloat_AsDouble(item);
            continue;
        }
        int overflow;
        long long value = PyLong_AsLongLongAndOverflow(item, &overflow);
        /* NumPy widens the array, or leaves int64, for an int beyond the default integer */
        if (overflow != 0 ||
            (integer && default_int_is_narrow && (value < NPY_MIN_INT32 || value > NPY_MAX_INT32))) {
            Py_DECREF(array);
            return NULL;
        }
        if (!integer) {
            ((npy_double *)data)[k] = (npy_double)value;
        }
        else if (default_int_is_narrow) {
            ((npy_int32 *)data)[k] = (npy_int32)value; /* GCOV_EXCL_LINE */
        }
        else {
            ((npy_int64 *)data)[k] = value;
        }
    }
    return array;
}

/* must_be_in_range and the bound flags, added to `spec`. 0 to fall back. */
static int read_range(PyObject *const *a, values_spec *spec)
{
    int strict_low = truth(a[A_STRICT_LOWER], 0), strict_high = truth(a[A_STRICT_UPPER], 0);
    if (strict_low < 0 || strict_high < 0 || !range_bounds(a[A_RANGE], &spec->low, &spec->high)) {
        PyErr_Clear();
        return 0;
    }
    spec->low_set = spec->high_set = 1;
    spec->strict_low = strict_low;
    spec->strict_high = strict_high;
    return 1;
}

/* Whether a float64 array made from a list or tuple may hold integers beyond int64, which
 * Python returns exactly in a list or tuple. */
static int may_hold_huge_integers(PyObject *input, PyArrayObject *array)
{
    if (!(PyList_Check(input) || PyTuple_Check(input)) || PyArray_TYPE(array) != NPY_DOUBLE ||
        PyArray_SIZE(array) == 0) {
        return 0;
    }
    values_spec spec = {0, 0, 0, 1, 1};
    spec.low.kind = spec.high.kind = BOUND_DOUBLE;
    spec.low.d = -ldexp(1.0, 63);
    spec.high.d = ldexp(1.0, 63);
    spec.strict_low = spec.strict_high = 1;
    return values_ok(array, &spec) != 1;
}

/* x[k * step] as float32 in y[k]. */
static void narrow_run(const double *x, float *y, npy_intp n, npy_intp step)
{
    if (step == 1) {
        for (npy_intp k = 0; k < n; k++) {
            y[k] = (float)x[k];
        }
        return;
    }
    for (npy_intp k = 0; k < n; k++) {
        y[k] = (float)x[k * step];
    }
}

/* Called through a volatile pointer, which no compiler moves past the floating-point flags. */
static void (*volatile narrow)(const double *, float *, npy_intp, npy_intp) = narrow_run;

/* A plain native float64 array, contiguous or of one dimension, cast to native float32: a new
 * reference, or NULL with no error set for any other cast and when a value overflows or
 * underflows. */
static PyObject *narrowed(PyArrayObject *array, const out_dtype *dtype)
{
#if defined(FE_OVERFLOW) && defined(FE_UNDERFLOW) && defined(FE_INVALID)
    npy_intp n = PyArray_SIZE(array), step = 1;
    if (dtype->typenum != NPY_FLOAT || !dtype->native || n == 0 ||
        !PyArray_CheckExact(array) || PyArray_TYPE(array) != NPY_DOUBLE ||
        !PyArray_ISNOTSWAPPED(array) || !PyArray_ISALIGNED(array)) {
        return NULL;
    }
    if (!(PyArray_IS_C_CONTIGUOUS(array) || PyArray_IS_F_CONTIGUOUS(array))) {
        npy_intp stride = PyArray_NDIM(array) == 1 ? PyArray_STRIDE(array, 0) : 0;
        if (stride <= 0 || stride % (npy_intp)sizeof(double) != 0) {
            return NULL;
        }
        step = stride / (npy_intp)sizeof(double);
    }
    Py_INCREF((PyObject *)dtype->descr);
    PyObject *out = PyArray_NewLikeArray(array, NPY_KEEPORDER, dtype->descr, 0);
    if (out == NULL) {
        PyErr_Clear(); /* GCOV_EXCL_LINE */
        return NULL; /* GCOV_EXCL_LINE */
    }
    const double *x = (const double *)PyArray_DATA(array);
    float *y = (float *)PyArray_DATA((PyArrayObject *)out);
    PyThreadState *state = n >= RELEASE_GIL_FROM ? PyEval_SaveThread() : NULL;
    /* Left cleared, as a NumPy cast leaves them */
    feclearexcept(FE_ALL_EXCEPT);
    narrow(x, y, n, step);
    /* Reading the output orders the casts before the flags, as NumPy does */
    (void)*(const volatile float *)y;
    int bad = fetestexcept(FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID);
    feclearexcept(FE_ALL_EXCEPT);
    if (state != NULL) {
        PyEval_RestoreThread(state);
    }
    if (bad) {
        Py_CLEAR(out);
    }
    return out;
#else
    (void)array;
    (void)dtype;
    return NULL;
#endif
}

/* Whether every element of `array`, made from `input`, leaves through a cast to `dtype` as
 * NumPy casts it: 1, or 0 when an integer or float `dtype` cannot hold an element, the input
 * may hold integers that only Python keeps exact, or the check is left to Python. */
static int cast_ok(PyObject *input, PyArrayObject *array, const out_dtype *dtype)
{
    int from = PyArray_TYPE(array), to = dtype->typenum, bits = dtype->bits;
    if (PyTypeNum_ISCOMPLEX(from) || PyTypeNum_ISDATETIME(from) || from == NPY_LONGDOUBLE) {
        return 0;
    }
    if (!(PyTypeNum_ISINTEGER(from) || PyTypeNum_ISFLOAT(from)) || PyArray_SIZE(array) == 0) {
        return 1;
    }
    values_spec spec = {0, 0, 0, 1, 1};
    if (to == NPY_HALF || to == NPY_FLOAT) {
        /* Only a wider float or an integer beyond the largest float16 can overflow */
        int from_bits = 8 * (int)PyArray_ITEMSIZE(array);
        if (PyTypeNum_ISFLOAT(from) ? from_bits <= bits
                                    : to == NPY_FLOAT || from_bits < 16 ||
                                          (from_bits == 16 && PyTypeNum_ISSIGNED(from))) {
            return 1;
        }
        /* Python casts and checks a large array with gaps in one pass */
        if (PyArray_SIZE(array) > BLOCK && !PyArray_ISONESEGMENT(array)) {
            return 0;
        }
        spec.low.kind = spec.high.kind = BOUND_DOUBLE;
        spec.high.d = to == NPY_HALF ? 65504.0 : (double)FLT_MAX;
        spec.low.d = -spec.high.d;
        return values_ok(array, &spec) == 1;
    }
    if (!PyTypeNum_ISINTEGER(to) || PyArray_CanCastSafely(from, to)) {
        return 1;
    }
    int is_unsigned = PyTypeNum_ISUNSIGNED(to);
    if (PyTypeNum_ISFLOAT(from)) {
        /* A float must be a whole number strictly inside the integers one step outside */
        spec.integer = 1;
        double span = ldexp(1.0, is_unsigned ? bits : bits - 1);
        spec.low.kind = spec.high.kind = BOUND_DOUBLE;
        spec.low.d = is_unsigned ? -1.0 : (bits == 64 ? -span : -span - 1.0);
        spec.strict_low = is_unsigned || bits != 64;
        spec.high.d = span;
        spec.strict_high = 1;
        /* A float64 array made from a sequence may hold an integer that it rounded */
        if (bits == 64 && from == NPY_DOUBLE && (PyList_Check(input) || PyTuple_Check(input))) {
            spec.high.d = ldexp(1.0, 53);
            spec.low.d = is_unsigned ? -1.0 : -spec.high.d;
            spec.strict_low = 1;
        }
    }
    else {
        spec.low.kind = BOUND_INT;
        spec.low.i = is_unsigned ? 0 : -(npy_int64)(((npy_uint64)1 << (bits - 1)) - 1) - 1;
        if (is_unsigned && bits == 64) {
            spec.high.kind = BOUND_UINT;
            spec.high.u = NPY_MAX_UINT64;
        }
        else {
            spec.high.kind = BOUND_INT;
            spec.high.i = (npy_int64)(((npy_uint64)1 << (is_unsigned ? bits : bits - 1)) - 1);
        }
    }
    return values_ok(array, &spec) == 1;
}

#define SMALL_CAST 64

/* astype of a few int64 elements to float64, or of float64 ones to a 64-bit integer, in at
 * most one dimension: a new reference, or NULL with no error set for any other cast. The C
 * cast of a float is exact only for the whole numbers in range that cast_ok passes. */
static PyObject *small_cast(PyArrayObject *array, const out_dtype *dtype)
{
    int from = PyArray_TYPE(array), to = dtype->typenum, ndim = PyArray_NDIM(array);
    int from_int = PyTypeNum_ISSIGNED(from) && PyArray_ITEMSIZE(array) == 8;
    int to_int = from == NPY_DOUBLE && PyTypeNum_ISSIGNED(to) && dtype->bits == 64;
    if (!((from_int && to == NPY_DOUBLE) || to_int) || !dtype->native || ndim > 1 ||
        !PyArray_CheckExact(array) || !PyArray_ISBEHAVED_RO(array) ||
        PyArray_SIZE(array) > SMALL_CAST) {
        return NULL;
    }
    npy_intp n = PyArray_SIZE(array), stride = ndim ? PyArray_STRIDE(array, 0) : 0;
    /* A new contiguous array of the dtype itself, as astype makes */
    Py_INCREF((PyObject *)dtype->descr);
    PyObject *fresh = PyArray_NewFromDescr(&PyArray_Type, dtype->descr, ndim, &n, NULL, NULL, 0, NULL);
    if (fresh == NULL) {
        PyErr_Clear(); /* GCOV_EXCL_LINE */
        return NULL; /* GCOV_EXCL_LINE */
    }
    const char *p = PyArray_BYTES(array);
    void *data = PyArray_DATA((PyArrayObject *)fresh);
    for (npy_intp k = 0; k < n; k++, p += stride) {
        if (to_int) {
            ((npy_int64 *)data)[k] = (npy_int64)*(const npy_double *)p;
        }
        else {
            ((npy_double *)data)[k] = (npy_double)*(const npy_int64 *)p;
        }
    }
    return fresh;
}

/* The array as dtype_out: a new reference, or FALLBACK when a value would change. */
static PyObject *cast_out(PyObject *input, PyArrayObject *array, const out_dtype *dtype)
{
    PyObject *cast = narrowed(array, dtype);
    if (cast != NULL) {
        return cast;
    }
    if (!cast_ok(input, array, dtype)) {
        RETURN_FALLBACK;
    }
    /* cast_ok has passed, which the cast of floats in small_cast relies on */
    cast = small_cast(array, dtype);
    return cast != NULL ? cast : cast_to(array, dtype);
}

/* validate_array of small input as a list, tuple or number, without an array: a new
 * reference, NULL with no error set for a call that goes through NumPy instead, or NULL
 * with the error set when memory runs out. */
static PyObject *small_core(PyObject *const *a, small *s, values_spec *spec, int as_tuple,
                            int sorted_)
{
    /* Only `float` and `int` are converted here, and only as NumPy defines the conversion */
    PyObject *dtype_out = GIVEN(a[A_DTYPE_OUT]) ? a[A_DTYPE_OUT] : NULL;
    int to_float = dtype_out == (PyObject *)&PyFloat_Type;
    int to_int = dtype_out == (PyObject *)&PyLong_Type;
    if (dtype_out != NULL && !to_float && !to_int) {
        return NULL;
    }
    if (GIVEN(a[A_DTYPE])) {
        /* The dtype of the array NumPy makes, which holds wide ints where the default is narrow */
        if (s->integer && default_int_is_narrow) {
            return NULL; /* GCOV_EXCL_LINE */
        }
        PyArray_Descr *descr = PyArray_DescrFromType(s->integer ? default_int : NPY_DOUBLE);
        int match = subdtype_ok(descr, a[A_DTYPE]);
        Py_DECREF((PyObject *)descr);
        if (match != 1) {
            return NULL;
        }
    }

    if (GIVEN(a[A_SHAPE]) && dims_ok(&s->n, s->ndim, a[A_SHAPE]) != 1) {
        return NULL;
    }
    if (GIVEN(a[A_NDIM]) && number_in(s->ndim, a[A_NDIM], 0) != 1) {
        return NULL;
    }
    npy_intp dims[MAXDIMS];
    if (GIVEN(a[A_RESHAPE])) {
        /* A single element to a number, or the elements to one dimension */
        int n = read_dims(a[A_RESHAPE], dims, -1);
        if (!(n == 0 && s->n == 1) && !(n == 1 && (dims[0] == -1 || dims[0] == s->n))) {
            return NULL;
        }
        s->ndim = n;
    }
    if (GIVEN(a[A_BROADCAST])) {
        /* The shape as it is, or a single element repeated along one dimension */
        int n = read_dims(a[A_BROADCAST], dims, 0);
        if (n == 1 && s->n == 1 && dims[0] >= 1 && dims[0] <= SMALL) {
            for (npy_intp k = 1; k < dims[0]; k++) {
                s->d[k] = s->d[0];
                s->i[k] = s->i[0];
            }
            s->n = dims[0];
            s->ndim = 1;
        }
        else if (n != s->ndim || (n == 1 && dims[0] != s->n)) {
            return NULL;
        }
    }
    if ((GIVEN(a[A_LENGTH]) || GIVEN(a[A_MIN_LENGTH]) || GIVEN(a[A_MAX_LENGTH])) &&
        length_checks(s->n, GIVEN(a[A_LENGTH]) ? a[A_LENGTH] : NULL,
                      GIVEN(a[A_MIN_LENGTH]) ? a[A_MIN_LENGTH] : NULL,
                      GIVEN(a[A_MAX_LENGTH]) ? a[A_MAX_LENGTH] : NULL) != 1) {
        return NULL;
    }

    if (GIVEN(a[A_RANGE]) && !read_range(a, spec)) {
        return NULL;
    }
    if ((spec->nonnegative || spec->finite || spec->integer || spec->low_set) &&
        !(s->integer ? check_int64(s->i, s->n, 1, spec) : check_double(s->d, s->n, 1, spec))) {
        return NULL;
    }
    /* A number is sorted under True; its dict, and a named axis, go through NumPy */
    if (sorted_ && s->ndim == 0 && !PyBool_Check(a[A_SORTED])) {
        return NULL;
    }
    if (sorted_ && s->ndim == 1) {
        int ascending, strict;
        PyObject *axis;
        if (!read_sorted_spec(a[A_SORTED], &ascending, &strict, &axis) || axis != NULL) {
            return NULL;
        }
        int mode = ascending ? (strict ? 1 : 0) : (strict ? 3 : 2);
        if (!(s->integer ? sorted_int64(s->i, s->n, 1, mode) : sorted_double(s->d, s->n, 1, mode))) {
            return NULL;
        }
    }

    int integer = s->integer;
    if (to_int) {
        /* Within int32 every platform's `int` holds a whole number */
        for (npy_intp k = 0; k < s->n; k++) {
            if (!(s->d[k] > -2147483649.0 && s->d[k] < 2147483648.0)) {
                return NULL;
            }
            if (!integer) {
                s->i[k] = (npy_int64)s->d[k];
                if ((double)s->i[k] != s->d[k]) {
                    return NULL;
                }
            }
        }
        integer = 1;
    }
    else if (to_float) {
        integer = 0;
    }

    if (s->ndim == 0) {
        return integer ? PyLong_FromLongLong(s->i[0]) : PyFloat_FromDouble(s->d[0]);
    }
    PyObject *out = as_tuple ? PyTuple_New(s->n) : PyList_New(s->n);
    for (npy_intp k = 0; out != NULL && k < s->n; k++) {
        PyObject *item = integer ? PyLong_FromLongLong(s->i[k]) : PyFloat_FromDouble(s->d[k]);
        if (item == NULL) {
            Py_CLEAR(out); /* GCOV_EXCL_LINE */
        }
        else if (as_tuple) {
            PyTuple_SetItem(out, k, item);
        }
        else {
            PyList_SetItem(out, k, item);
        }
    }
    return out;
}

/* validate_array on bound arguments: a new reference, FALLBACK, or NULL. */
static PyObject *array_core(PyObject *const *a)
{
    int as_any = truth(a[A_AS_ANY], 1);
    int copy = truth(a[A_COPY], 0);
    int to_list_ = truth(a[A_TO_LIST], 0);
    int to_tuple_ = truth(a[A_TO_TUPLE], 0);
    int must_be_real = truth(a[A_REAL], 1);
    int nonnegative = truth(a[A_NONNEGATIVE], 0);
    int finite = truth(a[A_FINITE], 0);
    int integer = truth(a[A_INTEGER], 0);
    int sorted_ = truth(a[A_SORTED], 0);
    int unique = truth(a[A_UNIQUE], 0);
    if ((as_any | copy | to_list_ | to_tuple_ | must_be_real | nonnegative | finite | integer |
         sorted_ | unique) < 0) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }

    /* Small input that leaves as a list, tuple or number needs no array */
    values_spec spec = {nonnegative, finite, integer, 0, 0};
    small s;
    int is_small = read_small(a[A_ARR], &s);
    if (is_small && (to_tuple_ || to_list_) && !unique) {
        small scratch = s;
        PyObject *direct = small_core(a, &scratch, &spec, to_tuple_, sorted_);
        if (direct != NULL || PyErr_Occurred()) {
            return direct;
        }
    }

    PyObject *out = is_small ? small_array(&s) : flat_array(a[A_ARR]);
    if (out == NULL) {
        out = as_array(a[A_ARR], as_any, copy);
    }
    if (out == FALLBACK) {
        return out;
    }
    PyArrayObject *array = (PyArrayObject *)out;
    PyObject *dtype_out = GIVEN(a[A_DTYPE_OUT]) ? a[A_DTYPE_OUT] : NULL;
    out_dtype target = {0, 0, 0, NULL};
#define DECLINE                                \
    do {                                       \
        Py_XDECREF((PyObject *)target.descr);  \
        Py_DECREF(out);                        \
        RETURN_FALLBACK;                       \
    } while (0)

    if (must_be_real && !is_real_type(PyArray_TYPE(array))) {
        DECLINE;
    }
    if (GIVEN(a[A_DTYPE]) && subdtype_ok(PyArray_DESCR(array), a[A_DTYPE]) != 1) {
        DECLINE;
    }
    if (GIVEN(a[A_SHAPE]) && shape_ok(array, a[A_SHAPE]) != 1) {
        DECLINE;
    }
    if (GIVEN(a[A_NDIM]) && number_in(PyArray_NDIM(array), a[A_NDIM], 0) != 1) {
        DECLINE;
    }

    /* Reshape after checking the shape, then broadcast */
    if (GIVEN(a[A_RESHAPE])) {
        npy_intp dims[MAXDIMS];
        int n = read_dims(a[A_RESHAPE], dims, -1);
        if (n < 0) {
            DECLINE;
        }
        /* A shape the array already has, with at most one size left to infer, changes nothing */
        int same = n == PyArray_NDIM(array), inferred = 0, empty = 0;
        for (int i = 0; same && i < n; i++) {
            if (dims[i] == -1) {
                inferred++;
            }
            else {
                same = dims[i] == PyArray_DIM(array, i);
                empty |= dims[i] == 0;
            }
        }
        same = same && inferred <= 1 && !(inferred && empty);
        /* A list or tuple cannot show that a one-dimensional array was reshaped to itself */
        if ((to_tuple_ || to_list_) && PyArray_CheckExact(array) && n == 1 &&
            PyArray_NDIM(array) == 1 && (dims[0] == -1 || dims[0] == PyArray_DIM(array, 0))) {
            same = 1;
        }
        if (!same) {
            PyArray_Dims shape = {dims, n};
            PyObject *reshaped = PyArray_Newshape(array, &shape, NPY_CORDER);
            Py_DECREF(out);
            if (reshaped == NULL) {
                PyErr_Clear();
                RETURN_FALLBACK;
            }
            out = reshaped;
            array = (PyArrayObject *)out;
        }
    }
    if (GIVEN(a[A_BROADCAST])) {
        npy_intp dims[MAXDIMS];
        int n = read_dims(a[A_BROADCAST], dims, 0);
        if (n < 0) {
            DECLINE;
        }
        int same = PyTuple_Check(a[A_BROADCAST]) && n == PyArray_NDIM(array);
        for (int i = 0; same && i < n; i++) {
            same = dims[i] == PyArray_DIM(array, i);
        }
        if (!same) {
            /* A subclass goes through np.broadcast_to itself, with subok=True */
            PyObject *broadcast =
                PyArray_CheckExact(array)
                    ? broadcast_view(array, dims, n)
                    : PyObject_CallFunctionObjArgs(cache.np_broadcast_to, out, a[A_BROADCAST],
                                                   Py_True, NULL);
            Py_DECREF(out);
            if (broadcast == NULL || broadcast == FALLBACK) {
                PyErr_Clear();
                Py_XDECREF(broadcast);
                RETURN_FALLBACK;
            }
            out = broadcast;
            array = (PyArrayObject *)out;
        }
    }

    /* The length is that of the reshaped and broadcast array */
    if ((GIVEN(a[A_LENGTH]) || GIVEN(a[A_MIN_LENGTH]) || GIVEN(a[A_MAX_LENGTH])) &&
        length_ok(array, GIVEN(a[A_LENGTH]) ? a[A_LENGTH] : NULL,
                  GIVEN(a[A_MIN_LENGTH]) ? a[A_MIN_LENGTH] : NULL,
                  GIVEN(a[A_MAX_LENGTH]) ? a[A_MAX_LENGTH] : NULL) != 1) {
        DECLINE;
    }

    /* The element-wise checks, one pass */
    if (GIVEN(a[A_RANGE]) && !read_range(a, &spec)) {
        DECLINE;
    }
    /* The cast of floats to an integer dtype_out checks for whole, finite numbers itself */
    if (dtype_out != NULL && (spec.integer || (spec.finite && dtype_out == (PyObject *)&PyLong_Type)) &&
        PyTypeNum_ISFLOAT(PyArray_TYPE(array))) {
        if (!read_out(dtype_out, &target)) {
            DECLINE;
        }
        if (PyTypeNum_ISINTEGER(target.typenum)) {
            spec.integer = spec.finite = 0;
        }
    }
    if ((spec.nonnegative || spec.finite || spec.integer || spec.low_set) &&
        values_ok(array, &spec) != 1) {
        DECLINE;
    }
    if (sorted_) {
        int ascending, strict;
        PyObject *axis;
        if (!read_sorted_spec(a[A_SORTED], &ascending, &strict, &axis) ||
            sorted_ok(array, ascending, strict, axis) != 1) {
            DECLINE;
        }
        /* Elements in strict order along their one axis are unique */
        if (strict && PyArray_NDIM(array) <= 1 && unique_supported(array)) {
            unique = 0;
        }
    }

    if (unique && unique_ok(array, 1) != 1) {
        DECLINE;
    }

    /* Integers beyond int64 leave exactly, which Python does from the sequence itself */
    if (dtype_out == NULL && (to_tuple_ || to_list_) && may_hold_huge_integers(a[A_ARR], array)) {
        DECLINE;
    }
    if (dtype_out != NULL) {
        if (target.descr == NULL && !read_out(dtype_out, &target)) {
            DECLINE;
        }
        PyObject *cast = cast_out(a[A_ARR], array, &target);
        Py_XDECREF((PyObject *)target.descr);
        Py_DECREF(out);
        if (cast == FALLBACK) {
            return cast;
        }
        out = cast;
        array = (PyArrayObject *)out;
    }
    if (to_tuple_ || to_list_) {
        /* The list of a one-dimensional array holds no lists to convert in turn */
        PyObject *direct = flat_sequence(array, to_tuple_);
        if (direct != NULL) {
            Py_DECREF(out);
            return direct;
        }
        int flat = PyArray_CheckExact(array) && PyArray_NDIM(array) == 1;
        PyObject *list = to_list(array);
        Py_DECREF(out);
        if (list == NULL || !to_tuple_) {
            return list;
        }
        PyObject *tuple = flat ? PyList_AsTuple(list) : to_tuple(list);
        Py_DECREF(list);
        return tuple;
    }
    return out;
#undef DECLINE
}

static PyObject *fast_validate_array(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *a[A_COUNT];
    if (bind(&ARRAY_PARAMS, args, nargs, kwnames, a) < 0 || a[A_ARR] == NULL) {
        RETURN_FALLBACK;
    }
    return array_core(a);
}

/* ---- The specialised validators ------------------------------------------------------- */

static const char *const FAMILY_NAMES[] = {
    "arr",
    "must_have_shape",
    "must_have_ndim",
    "must_have_dtype",
    "must_have_length",
    "must_have_min_length",
    "must_have_max_length",
    "must_be_nonnegative",
    "must_be_finite",
    "must_be_real",
    "must_be_integer",
    "must_be_sorted",
    "must_be_unique",
    "must_be_in_range",
    "strict_lower_bound",
    "strict_upper_bound",
    "reshape_to",
    "broadcast_to",
    "dtype_out",
    "as_any",
    "copy",
    "to_list",
    "to_tuple",
    "name",
    "reshape",
    "broadcast",
};
enum { F_RESHAPE = A_COUNT, F_BROADCAST, F_COUNT };
static params FAMILY_PARAMS = {FAMILY_NAMES, NULL, F_COUNT, 1, 1};

/* The shape specs and defaults the families set, built once. */
static struct {
    PyObject *scalar_shapes;    /* [(), (1,)] */
    PyObject *scalar;           /* () */
    PyObject *two;              /* 2 */
    PyObject *nx3_shapes;       /* [3, (-1, 3)] */
    PyObject *nx3;              /* (-1, 3) */
    PyObject *n_shapes;         /* [(), -1, (1, -1)] */
    PyObject *flat;             /* -1 */
    PyObject *three_shapes[4];  /* by reshape + 2 * broadcast */
    PyObject *three;            /* (3,) */
    PyObject *dimensionalities; /* [0, 3] */
    PyObject *int_type;         /* int */
    PyObject *int_range;        /* [0, the largest int] */
} spec;

static int build_specs(void)
{
    spec.scalar_shapes = Py_BuildValue("[()(i)]", 1);
    spec.scalar = PyTuple_New(0);
    spec.two = PyLong_FromLong(2);
    spec.nx3_shapes = Py_BuildValue("[i(ii)]", 3, -1, 3);
    spec.nx3 = Py_BuildValue("(ii)", -1, 3);
    spec.n_shapes = Py_BuildValue("[()i(ii)]", -1, 1, -1);
    spec.flat = PyLong_FromLong(-1);
    spec.three_shapes[0] = Py_BuildValue("[(i)]", 3);
    spec.three_shapes[1] = Py_BuildValue("[(i)(ii)(ii)]", 3, 1, 3, 3, 1);
    spec.three_shapes[2] = Py_BuildValue("[(i)()(i)]", 3, 1);
    spec.three_shapes[3] = Py_BuildValue("[(i)(ii)(ii)()(i)]", 3, 1, 3, 3, 1, 1);
    spec.three = Py_BuildValue("(i)", 3);
    spec.dimensionalities = Py_BuildValue("[ii]", 0, 3);
    spec.int_type = Py_NewRef((PyObject *)&PyLong_Type);
    THREE_BY_THREE = Py_BuildValue("(ii)", 3, 3);
    TRANSFORM_SHAPES = Py_BuildValue("[(ii)(ii)]", 3, 3, 4, 4);
    if (THREE_BY_THREE == NULL || TRANSFORM_SHAPES == NULL) {
        return -1; /* GCOV_EXCL_LINE */
    }
    for (int i = 0; i < 4; i++) {
        if (spec.three_shapes[i] == NULL) {
            return -1; /* GCOV_EXCL_LINE */
        }
    }
    return spec.scalar_shapes && spec.scalar && spec.two && spec.nx3_shapes && spec.nx3 &&
                   spec.n_shapes && spec.flat && spec.three && spec.dimensionalities
               ? 0
               : -1;
}

/* Bind a family call. The keys a family sets itself, and the flags it does not take, send the
 * call to Python, which accepts the default value or raises. Returns 0, or -1 to fall back. */
static int bind_family(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, PyObject **a,
                       int takes_reshape, int takes_broadcast, const int *fixed, int nfixed)
{
    if (bind(&FAMILY_PARAMS, args, nargs, kwnames, a) < 0 || a[A_ARR] == NULL) {
        return -1;
    }
    if ((!takes_reshape && a[F_RESHAPE] != NULL) || (!takes_broadcast && a[F_BROADCAST] != NULL)) {
        return -1;
    }
    for (int i = 0; i < nfixed; i++) {
        if (a[fixed[i]] != NULL) {
            return -1;
        }
    }
    return 0;
}

static const int SHAPE_AND_RESHAPE[] = {A_SHAPE, A_RESHAPE};

/* validate_number and validate_dimensionality reshape a single element to a scalar. */
static int scalar_shape(PyObject **a)
{
    int reshape = truth(a[F_RESHAPE], 1);
    if (reshape < 0) {
        PyErr_Clear();
        return -1;
    }
    a[A_SHAPE] = reshape ? spec.scalar_shapes : spec.scalar;
    if (reshape) {
        a[A_RESHAPE] = spec.scalar;
    }
    return 0;
}

static PyObject *fast_validate_number(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *a[F_COUNT];
    if (bind_family(args, nargs, kwnames, a, 1, 0, SHAPE_AND_RESHAPE, 2) < 0 || scalar_shape(a) < 0) {
        RETURN_FALLBACK;
    }
    if (a[A_TO_LIST] == NULL) {
        a[A_TO_LIST] = Py_True;
    }
    if (a[A_FINITE] == NULL) {
        a[A_FINITE] = Py_True;
    }
    return array_core(a);
}

static const int SHAPE_AND_SORTED[] = {A_SHAPE, A_SORTED};

static PyObject *fast_validate_data_range(PyObject *const *args, Py_ssize_t nargs,
                                          PyObject *kwnames)
{
    PyObject *a[F_COUNT];
    if (bind_family(args, nargs, kwnames, a, 0, 0, SHAPE_AND_SORTED, 2) < 0) {
        RETURN_FALLBACK;
    }
    a[A_SHAPE] = spec.two;
    a[A_SORTED] = Py_True;
    int to_list_ = truth(a[A_TO_LIST], 0);
    if (to_list_ < 0) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }
    if (!to_list_ && a[A_TO_TUPLE] == NULL) {
        a[A_TO_TUPLE] = Py_True;
    }
    return array_core(a);
}

static PyObject *fast_validate_arrayNx3(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *a[F_COUNT];
    if (bind_family(args, nargs, kwnames, a, 1, 0, SHAPE_AND_RESHAPE, 2) < 0) {
        RETURN_FALLBACK;
    }
    int reshape = truth(a[F_RESHAPE], 1);
    if (reshape < 0) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }
    a[A_SHAPE] = reshape ? spec.nx3_shapes : spec.nx3;
    if (reshape) {
        a[A_RESHAPE] = spec.nx3;
    }
    return array_core(a);
}

/* The shape that validate_arrayN gives a call, shared with validate_arrayN_unsigned. */
static int flat_shape(PyObject **a)
{
    int reshape = truth(a[F_RESHAPE], 1);
    if (reshape < 0) {
        PyErr_Clear();
        return -1;
    }
    a[A_SHAPE] = reshape ? spec.n_shapes : spec.flat;
    if (reshape) {
        a[A_RESHAPE] = spec.flat;
    }
    return 0;
}

static PyObject *fast_validate_arrayN(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *a[F_COUNT];
    if (bind_family(args, nargs, kwnames, a, 1, 0, SHAPE_AND_RESHAPE, 2) < 0 || flat_shape(a) < 0) {
        RETURN_FALLBACK;
    }
    return array_core(a);
}

static const int UNSIGNED_FIXED[] = {A_SHAPE, A_RESHAPE, A_INTEGER, A_NONNEGATIVE, A_RANGE};

/* The largest value of an integer dtype as a Python int, or NULL for another dtype. */
static PyObject *integer_limit(PyObject *dtype)
{
    PyArray_Descr *descr = NULL;
    if (!PyArray_DescrConverter(dtype, &descr)) {
        PyErr_Clear();
        return NULL;
    }
    int typenum = descr->type_num;
    int bits = 8 * (int)PyDataType_ELSIZE(descr);
    Py_DECREF(descr);
    if (!PyTypeNum_ISINTEGER(typenum)) {
        return NULL;
    }
    npy_uint64 limit = PyTypeNum_ISUNSIGNED(typenum) ? (bits == 64 ? NPY_MAX_UINT64 : ((npy_uint64)1 << bits) - 1)
                                                     : ((npy_uint64)1 << (bits - 1)) - 1;
    return PyLong_FromUnsignedLongLong(limit);
}

/* The range validate_arrayN_unsigned gives the builtin `int`, built once. */
static int build_int_range(void)
{
    PyObject *limit = integer_limit(spec.int_type);
    spec.int_range = limit == NULL ? NULL : Py_BuildValue("[iN]", 0, limit);
    return spec.int_range == NULL ? -1 : 0;
}

static PyObject *fast_validate_arrayN_unsigned(PyObject *const *args, Py_ssize_t nargs,
                                               PyObject *kwnames)
{
    PyObject *a[F_COUNT];
    if (bind_family(args, nargs, kwnames, a, 1, 0, UNSIGNED_FIXED, 5) < 0 || flat_shape(a) < 0) {
        RETURN_FALLBACK;
    }
    if (a[A_DTYPE_OUT] == NULL) {
        a[A_DTYPE_OUT] = spec.int_type;
    }
    PyObject *range;
    if (a[A_DTYPE_OUT] == spec.int_type) {
        range = Py_NewRef(spec.int_range);
    }
    else {
        PyObject *limit = integer_limit(a[A_DTYPE_OUT]);
        if (limit == NULL) {
            RETURN_FALLBACK;
        }
        range = Py_BuildValue("[iN]", 0, limit);
        if (range == NULL) {
            return NULL; /* GCOV_EXCL_LINE */
        }
    }
    a[A_RANGE] = range;
    a[A_INTEGER] = Py_True;
    a[A_NONNEGATIVE] = Py_True;
    PyObject *result = array_core(a);
    Py_DECREF(range);
    return result;
}

static PyObject *fast_validate_array3(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *a[F_COUNT];
    if (bind_family(args, nargs, kwnames, a, 1, 1, NULL, 0) < 0) {
        RETURN_FALLBACK;
    }
    int reshape = truth(a[F_RESHAPE], 1), broadcast = truth(a[F_BROADCAST], 0);
    if (reshape < 0 || broadcast < 0) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }
    /* The keys the flags set: Python decides when the caller passes them too */
    if (a[A_SHAPE] != NULL || (reshape && a[A_RESHAPE] != NULL) || (broadcast && a[A_BROADCAST] != NULL)) {
        RETURN_FALLBACK;
    }
    a[A_SHAPE] = spec.three_shapes[reshape + 2 * broadcast];
    if (reshape) {
        a[A_RESHAPE] = spec.flat;
    }
    if (broadcast) {
        a[A_BROADCAST] = spec.three;
    }
    return array_core(a);
}

static const int DIMENSIONALITY_FIXED[] = {A_SHAPE, A_RESHAPE, A_INTEGER};

/* A dimensionality alias such as '2D' as its number; NULL for anything else. */
static PyObject *dimensionality_alias(PyObject *text)
{
    Py_ssize_t length = PyUnicode_GetLength(text);
    if (length < 1 || length > 2) {
        return NULL;
    }
    Py_UCS4 digit = PyUnicode_ReadChar(text, 0);
    if (digit < '0' || digit > '9' || (length == 2 && PyUnicode_ReadChar(text, 1) != 'D')) {
        return NULL;
    }
    return PyLong_FromLong(digit - '0');
}

static PyObject *fast_validate_dimensionality(PyObject *const *args, Py_ssize_t nargs,
                                              PyObject *kwnames)
{
    PyObject *a[F_COUNT];
    if (bind_family(args, nargs, kwnames, a, 1, 0, DIMENSIONALITY_FIXED, 3) < 0 || scalar_shape(a) < 0) {
        RETURN_FALLBACK;
    }
    PyObject *number = NULL;
    if (PyUnicode_Check(a[A_ARR])) {
        number = dimensionality_alias(a[A_ARR]);
        if (number == NULL) {
            RETURN_FALLBACK;
        }
        a[A_ARR] = number;
    }
    if (a[A_TO_LIST] == NULL) {
        a[A_TO_LIST] = Py_True;
    }
    if (a[A_FINITE] == NULL) {
        a[A_FINITE] = Py_True;
    }
    if (a[A_RANGE] == NULL) {
        a[A_RANGE] = spec.dimensionalities;
    }
    if (a[A_DTYPE_OUT] == NULL) {
        a[A_DTYPE_OUT] = spec.int_type;
    }
    a[A_INTEGER] = Py_True;
    PyObject *result = array_core(a);
    Py_XDECREF(number);
    return result;
}

/* ---- Transforms ------------------------------------------------------------------------ */

static const char *const TRANSFORM_NAMES[] = {"transform", "must_be_finite", "name"};
static params TRANSFORM4X4_PARAMS = {TRANSFORM_NAMES, NULL, 3, 1, 1};
static params TRANSFORM3X3_PARAMS = {TRANSFORM_NAMES, NULL, 3, 1, 1};

static PyObject *lazy_module;

/* A class from pyvista_validation._lazy_import, but only once that module has resolved it.
 * Reading the name off the module would run its __getattr__, which imports VTK or SciPy on a
 * call that may need neither; the first object of one of those types goes to Python instead. */
static PyObject *lazy_class(const char *name)
{
    if (lazy_module == NULL) {
        lazy_module = PyImport_ImportModule("pyvista_validation._lazy_import");
        if (lazy_module == NULL) {
            PyErr_Clear(); /* GCOV_EXCL_LINE */
            return NULL; /* GCOV_EXCL_LINE */
        }
    }
    PyObject *namespace = PyModule_GetDict(lazy_module);
    if (namespace == NULL) {
        return NULL; /* GCOV_EXCL_LINE */
    }
    PyObject *cls = PyDict_GetItemString(namespace, name);
    return cls == NULL ? NULL : Py_NewRef(cls);
}

static int is_lazy_instance(PyObject *obj, const char *name)
{
    PyObject *cls = lazy_class(name);
    if (cls == NULL) {
        return 0;
    }
    int result = PyObject_IsInstance(obj, cls);
    Py_DECREF(cls);
    if (result < 0) {
        PyErr_Clear();
        return 0;
    }
    return result;
}

/* What NumPy turns into a numeric array without asking the object: Python only tries the
 * VTK and SciPy types once validate_array has rejected the input as not array-like. */
static int array_like(PyObject *obj)
{
    return PyArray_Check(obj) || PyList_Check(obj) || PyTuple_Check(obj) || PyFloat_Check(obj) ||
           PyLong_Check(obj) || PyArray_IsScalar(obj, Generic);
}

/* A VTK matrix as a float64 array, read in one call through GetData(). NULL to fall back,
 * which a non-finite element is when the values must be finite. */
static PyObject *vtk_matrix(PyObject *matrix, int size, int must_be_finite)
{
    PyObject *data = PyObject_CallMethod(matrix, "GetData", NULL);
    if (data == NULL) {
        PyErr_Clear();
        return NULL;
    }
    if (!PyTuple_Check(data) || PyTuple_Size(data) != size * size) {
        Py_DECREF(data);
        return NULL;
    }
    npy_intp dims[2] = {size, size};
    PyObject *array = PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (array == NULL) {
        Py_DECREF(data); /* GCOV_EXCL_LINE */
        return NULL; /* GCOV_EXCL_LINE */
    }
    double *values = (double *)PyArray_DATA((PyArrayObject *)array);
    int finite = 1;
    for (int i = 0; i < size * size; i++) {
        values[i] = PyFloat_AsDouble(PyTuple_GetItem(data, i));
        finite &= isfinite(values[i]) != 0;
    }
    Py_DECREF(data);
    if (PyErr_Occurred() || (must_be_finite && !finite)) {
        PyErr_Clear();
        Py_DECREF(array);
        return NULL;
    }
    return array;
}

/* validate_array with a shape constraint and the finite check, as the transforms call it. */
static PyObject *shaped_array(PyObject *arr, PyObject *shape, int must_be_finite)
{
    PyObject *a[A_COUNT] = {NULL};
    a[A_ARR] = arr;
    a[A_SHAPE] = shape;
    a[A_FINITE] = must_be_finite ? Py_True : Py_False;
    return array_core(a);
}

/* validate_transform3x3 on its input: a new reference, or FALLBACK. */
static PyObject *transform3x3(PyObject *transform, int must_be_finite)
{
    if (array_like(transform)) {
        return shaped_array(transform, THREE_BY_THREE, must_be_finite);
    }
    if (is_lazy_instance(transform, "vtkMatrix3x3")) {
        PyObject *array = vtk_matrix(transform, 3, must_be_finite);
        if (array == NULL) {
            RETURN_FALLBACK;
        }
        return array;
    }
    if (is_lazy_instance(transform, "Rotation")) {
        PyObject *matrix = PyObject_CallMethod(transform, "as_matrix", NULL);
        if (matrix == NULL) {
            PyErr_Clear();
            RETURN_FALLBACK;
        }
        PyObject *result = transform3x3(matrix, must_be_finite);
        Py_DECREF(matrix);
        return result;
    }
    RETURN_FALLBACK;
}

/* A 3x3 array embedded in the 4x4 identity, keeping a floating dtype and float64 otherwise. */
static PyObject *pad_to_4x4(PyObject *matrix)
{
    PyArray_Descr *descr;
    if (PyArray_ISFLOAT((PyArrayObject *)matrix)) {
        descr = PyArray_DESCR((PyArrayObject *)matrix);
        Py_INCREF((PyObject *)descr);
    }
    else {
        descr = PyArray_DescrFromType(NPY_DOUBLE);
    }
    npy_intp dims[2] = {4, 4};
    PyObject *padded = PyArray_Zeros(2, dims, descr, 0);
    if (padded == NULL) {
        return NULL; /* GCOV_EXCL_LINE */
    }
    int type = PyArray_TYPE((PyArrayObject *)matrix);
    if ((type == NPY_DOUBLE || type == NPY_FLOAT) && PyArray_ISCARRAY_RO((PyArrayObject *)matrix)) {
        /* Rows of the common float types are copied in place */
        size_t itemsize = (size_t)PyArray_ITEMSIZE((PyArrayObject *)matrix);
        const char *from = PyArray_BYTES((PyArrayObject *)matrix);
        char *to = PyArray_BYTES((PyArrayObject *)padded);
        for (int row = 0; row < 3; row++) {
            memcpy(to + (size_t)row * 4 * itemsize, from + (size_t)row * 3 * itemsize, 3 * itemsize);
        }
        if (type == NPY_DOUBLE) {
            ((npy_double *)to)[15] = 1.0;
        }
        else {
            ((npy_float *)to)[15] = 1.0f;
        }
        return padded;
    }
    PyObject *stop = PyLong_FromLong(3);
    PyObject *corner = stop == NULL ? NULL : PySlice_New(NULL, stop, NULL);
    Py_XDECREF(stop);
    PyObject *key = corner == NULL ? NULL : PyTuple_Pack(2, corner, corner);
    PyObject *view = key == NULL ? NULL : PyObject_GetItem(padded, key);
    Py_XDECREF(key);
    Py_XDECREF(corner);
    if (view == NULL || PyArray_CopyInto((PyArrayObject *)view, (PyArrayObject *)matrix) < 0) {
        Py_XDECREF(view); /* GCOV_EXCL_LINE */
        Py_DECREF(padded); /* GCOV_EXCL_LINE */
        return NULL; /* GCOV_EXCL_LINE */
    }
    Py_DECREF(view);
    PyObject *one = PyLong_FromLong(1);
    PyObject *last = Py_BuildValue("(ii)", 3, 3);
    int failed = one == NULL || last == NULL || PyObject_SetItem(padded, last, one) < 0;
    Py_XDECREF(one);
    Py_XDECREF(last);
    if (failed) {
        Py_DECREF(padded); /* GCOV_EXCL_LINE */
        return NULL; /* GCOV_EXCL_LINE */
    }
    return padded;
}

static PyObject *fast_validate_transform3x3(PyObject *const *args, Py_ssize_t nargs,
                                            PyObject *kwnames)
{
    PyObject *a[3];
    if (bind(&TRANSFORM3X3_PARAMS, args, nargs, kwnames, a) < 0 || a[0] == NULL ||
        (a[2] != NULL && !PyUnicode_Check(a[2]))) {
        RETURN_FALLBACK;
    }
    int must_be_finite = truth(a[1], 1);
    if (must_be_finite < 0) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }
    return transform3x3(a[0], must_be_finite);
}

static PyObject *fast_validate_transform4x4(PyObject *const *args, Py_ssize_t nargs,
                                            PyObject *kwnames)
{
    PyObject *a[3];
    if (bind(&TRANSFORM4X4_PARAMS, args, nargs, kwnames, a) < 0 || a[0] == NULL ||
        (a[2] != NULL && !PyUnicode_Check(a[2]))) {
        RETURN_FALLBACK;
    }
    int must_be_finite = truth(a[1], 1);
    if (must_be_finite < 0) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }
    PyObject *transform = a[0];
    PyObject *matrix;
    if (array_like(transform)) {
        matrix = shaped_array(transform, TRANSFORM_SHAPES, must_be_finite);
    }
    else if (is_lazy_instance(transform, "vtkMatrix4x4")) {
        matrix = vtk_matrix(transform, 4, must_be_finite);
        if (matrix == NULL) {
            RETURN_FALLBACK;
        }
    }
    else if (is_lazy_instance(transform, "vtkTransform")) {
        PyObject *inner = PyObject_CallMethod(transform, "GetMatrix", NULL);
        matrix = inner == NULL ? NULL : vtk_matrix(inner, 4, must_be_finite);
        Py_XDECREF(inner);
        if (matrix == NULL) {
            PyErr_Clear();
            RETURN_FALLBACK;
        }
    }
    else {
        matrix = transform3x3(transform, must_be_finite);
    }
    if (matrix == FALLBACK || matrix == NULL) {
        return matrix;
    }
    if (PyArray_NDIM((PyArrayObject *)matrix) == 2 && PyArray_DIM((PyArrayObject *)matrix, 0) == 3) {
        PyObject *padded = pad_to_4x4(matrix);
        Py_DECREF(matrix);
        return padded;
    }
    if (!PyArray_ISFLOAT((PyArrayObject *)matrix)) {
        PyObject *doubles = PyArray_FromArray((PyArrayObject *)matrix,
                                              PyArray_DescrFromType(NPY_DOUBLE), NPY_ARRAY_FORCECAST);
        Py_DECREF(matrix);
        return doubles;
    }
    return matrix;
}

/* ---- Axes and rotations ---------------------------------------------------------------- */

static const char *const AXES_NAMES[] = {
    "normalize", "must_be_orthogonal", "must_have_orientation", "name",
};
static params AXES_PARAMS = {AXES_NAMES, NULL, 4, 0, 0};
static const char *const ROTATION_NAMES[] = {"rotation", "must_have_handedness", "tolerance", "name"};
static params ROTATION_PARAMS = {ROTATION_NAMES, NULL, 4, 2, 0};

/* np.isclose with its default tolerances. */
static inline int isclose(double a, double b)
{
    return fabs(a - b) <= 1e-8 + 1e-5 * fabs(b);
}

/* np.allclose of two 3-vectors. */
static int allclose3(const double *a, const double *b)
{
    return isclose(a[0], b[0]) && isclose(a[1], b[1]) && isclose(a[2], b[2]);
}

static void cross3(const double *a, const double *b, double *out)
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static double dot3(const double *a, const double *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/* Scale a finite 3-vector by a power of two so its largest magnitude is in [0.5, 1). 0 for a
 * zero vector, or when a nonzero element would become subnormal, where the scaling is inexact. */
static int scale3(const double *in, double *out)
{
    double largest = fmax(fabs(in[0]), fmax(fabs(in[1]), fabs(in[2])));
    if (largest == 0) {
        return 0;
    }
    int exponent;
    frexp(largest, &exponent);
    for (int j = 0; j < 3; j++) {
        out[j] = ldexp(in[j], -exponent);
        if (out[j] != 0 && fabs(out[j]) < DBL_MIN) {
            return 0;
        }
    }
    return 1;
}

/* A finite 3-vector at unit length, as scale3 gives it. 0 where scale3 gives 0. */
static int normalize3(const double *in, double *out)
{
    /* Squares of magnitudes within 2**-500 to 2**500 are exact up to the power of two */
    double row[3];
    int plain = 1;
    for (int j = 0; j < 3; j++) {
        double magnitude = fabs(in[j]);
        plain &= magnitude == 0 || (magnitude >= 0x1p-500 && magnitude <= 0x1p500);
        row[j] = in[j];
    }
    if (plain ? (row[0] == 0 && row[1] == 0 && row[2] == 0) : !scale3(in, row)) {
        return 0;
    }
    double norm = sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
    for (int j = 0; j < 3; j++) {
        out[j] = row[j] / norm;
    }
    return 1;
}

/* The values of a real array as doubles, in C order. 0 when there are not `count` of them. */
static int read_doubles(PyObject *array, double *out, int count)
{
    if (PyArray_TYPE((PyArrayObject *)array) == NPY_DOUBLE &&
        PyArray_ISCARRAY_RO((PyArrayObject *)array)) {
        /* The doubles themselves, in C order */
        int ok = PyArray_SIZE((PyArrayObject *)array) == count;
        if (ok) {
            memcpy(out, PyArray_DATA((PyArrayObject *)array), count * sizeof(double));
        }
        return ok;
    }
    PyObject *doubles = PyArray_FromArray((PyArrayObject *)array, PyArray_DescrFromType(NPY_DOUBLE),
                                          NPY_ARRAY_CARRAY_RO | NPY_ARRAY_FORCECAST);
    if (doubles == NULL) {
        PyErr_Clear(); /* GCOV_EXCL_LINE */
        return 0; /* GCOV_EXCL_LINE */
    }
    int ok = PyArray_SIZE((PyArrayObject *)doubles) == count;
    if (ok) {
        memcpy(out, PyArray_DATA((PyArrayObject *)doubles), count * sizeof(double));
    }
    Py_DECREF(doubles);
    return ok;
}

/* 'right' as 1, 'left' as -1, None as 0, and -2 for anything else. */
static int handedness(PyObject *obj, int missing)
{
    if (obj == NULL) {
        return missing;
    }
    if (obj == Py_None) {
        return 0;
    }
    if (PyUnicode_Check(obj)) {
        if (PyUnicode_CompareWithASCIIString(obj, "right") == 0) {
            return 1;
        }
        if (PyUnicode_CompareWithASCIIString(obj, "left") == 0) {
            return -1;
        }
    }
    return -2;
}

/* A fresh float64 3x3 array holding `values`. */
static PyObject *matrix_3x3(const double *values)
{
    npy_intp dims[2] = {3, 3};
    PyObject *array = PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (array != NULL) {
        memcpy(PyArray_DATA((PyArrayObject *)array), values, 9 * sizeof(double));
    }
    return array;
}

static PyObject *fast_validate_axes(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *a[4];
    if (nargs < 1 || nargs > 3 || bind(&AXES_PARAMS, args + nargs, 0, kwnames, a) < 0) {
        RETURN_FALLBACK;
    }
    int normalize = truth(a[0], 1), orthogonal = truth(a[1], 1);
    int orientation = handedness(a[2], 1);
    if (normalize < 0 || orthogonal < 0 || orientation == -2 || (orientation == 0 && nargs == 2)) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }

    PyObject *axes_array;
    if (nargs == 1) {
        axes_array = shaped_array(args[0], THREE_BY_THREE, 0);
        if (axes_array == FALLBACK) {
            return axes_array;
        }
    }
    else {
        /* Each vector through validate_array3, assigned into a float64 row */
        npy_intp dims[2] = {3, 3};
        axes_array = PyArray_ZEROS(2, dims, NPY_DOUBLE, 0);
        if (axes_array == NULL) {
            return NULL;
        }
        double *vectors = (double *)PyArray_DATA((PyArrayObject *)axes_array);
        for (Py_ssize_t i = 0; i < nargs; i++) {
            small s;
            if (read_small(args[i], &s) && s.ndim == 1 && s.n == 3) {
                /* Three numbers are the row validate_array3 makes of them */
                memcpy(vectors + 3 * i, s.d, 3 * sizeof(double));
                continue;
            }
            PyObject *b[A_COUNT] = {NULL};
            b[A_ARR] = args[i];
            b[A_SHAPE] = spec.three_shapes[1];
            b[A_RESHAPE] = spec.flat;
            PyObject *row = array_core(b);
            int ok = row != FALLBACK && row != NULL && read_doubles(row, vectors + 3 * i, 3);
            Py_XDECREF(row);
            if (!ok) {
                Py_DECREF(axes_array);
                RETURN_FALLBACK;
            }
        }
        if (nargs == 2) {
            /* The third vector: the cross product of the scaled pair, or of the pair as given */
            const double *first = orientation == 1 ? vectors : vectors + 3;
            const double *second = orientation == 1 ? vectors + 3 : vectors;
            double scaled[6], *third = vectors + 6;
            int finite_pair = 1;
            for (int j = 0; j < 6; j++) {
                finite_pair &= isfinite(vectors[j]) != 0;
            }
            if (!finite_pair || !scale3(first, scaled) || !scale3(second, scaled + 3)) {
                Py_DECREF(axes_array);
                RETURN_FALLBACK;
            }
            cross3(scaled, scaled + 3, third);
            if (third[0] == 0 && third[1] == 0 && third[2] == 0) {
                Py_DECREF(axes_array);
                RETURN_FALLBACK;
            }
            if (!normalize) {
                cross3(first, second, third);
            }
        }
    }

    values_spec finite = {0, 1, 0, 0, 0};
    double m[9];
    if (values_ok((PyArrayObject *)axes_array, &finite) != 1 || !read_doubles(axes_array, m, 9)) {
        Py_DECREF(axes_array);
        RETURN_FALLBACK;
    }
    double n[9];
    for (int i = 0; i < 3; i++) {
        if (!normalize3(m + 3 * i, n + 3 * i)) {
            Py_DECREF(axes_array);
            RETURN_FALLBACK;
        }
    }
    const double *n0 = n, *n1 = n + 3, *n2 = n + 6;
    if (isclose(fabs(dot3(n0, n1)), 1) || isclose(fabs(dot3(n0, n2)), 1) ||
        isclose(fabs(dot3(n1, n2)), 1)) {
        Py_DECREF(axes_array);
        RETURN_FALLBACK;
    }
    double cross01[3], cross12[3], minus[3];
    cross3(n0, n1, cross01);
    cross3(n1, n2, cross12);
    for (int j = 0; j < 3; j++) {
        minus[j] = -n2[j];
    }
    int is_orthogonal = (allclose3(cross01, n2) || allclose3(cross01, minus));
    for (int j = 0; j < 3; j++) {
        minus[j] = -n0[j];
    }
    is_orthogonal = is_orthogonal && (allclose3(cross12, n0) || allclose3(cross12, minus));
    if (orthogonal && !is_orthogonal) {
        Py_DECREF(axes_array);
        RETURN_FALLBACK;
    }
    if (orientation != 0) {
        double dot = dot3(cross01, n2);
        if ((orientation == 1 && dot < 0) || (orientation == -1 && dot > 0)) {
            Py_DECREF(axes_array);
            RETURN_FALLBACK;
        }
    }
    if (!normalize) {
        return axes_array;
    }
    Py_DECREF(axes_array);
    return matrix_3x3(n);
}

static PyObject *fast_validate_rotation(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *a[4];
    if (bind(&ROTATION_PARAMS, args, nargs, kwnames, a) < 0 || a[0] == NULL ||
        (a[3] != NULL && !PyUnicode_Check(a[3]))) {
        RETURN_FALLBACK;
    }
    int hand = handedness(a[1], 0);
    double tolerance = 1e-6;
    if (hand == -2 || (a[2] != NULL && !as_double(a[2], &tolerance))) {
        RETURN_FALLBACK;
    }
    PyObject *matrix = transform3x3(a[0], 1);
    if (matrix == FALLBACK || matrix == NULL) {
        return matrix;
    }
    double m[9];
    if (!read_doubles(matrix, m, 9)) {
        Py_DECREF(matrix); /* GCOV_EXCL_LINE */
        RETURN_FALLBACK; /* GCOV_EXCL_LINE */
    }
    /* The Frobenius norm of M Mᵀ - I */
    double sum = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double entry = dot3(m + 3 * i, m + 3 * j) - (i == j);
            sum += entry * entry;
        }
    }
    if (!(sqrt(sum) < tolerance)) {
        Py_DECREF(matrix);
        RETURN_FALLBACK;
    }
    if (hand != 0) {
        double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                     m[2] * (m[3] * m[7] - m[4] * m[6]);
        if ((hand == 1 && !(det > 0)) || (hand == -1 && !(det < 0))) {
            Py_DECREF(matrix);
            RETURN_FALLBACK;
        }
    }
    return matrix;
}
