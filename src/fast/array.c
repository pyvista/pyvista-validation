/* array.c: array conversion, the structural checks and the output modes. */

#define MAXDIMS 64

/* Whether NumPy always makes a new array from an object of this type; a structured scalar is a
 * view of the array it comes from. */
static int makes_new_array(PyObject *obj)
{
    return PyList_CheckExact(obj) || PyTuple_CheckExact(obj) || PyRange_Check(obj) ||
           PyFloat_CheckExact(obj) || PyLong_CheckExact(obj) || PyBool_Check(obj) ||
           PyComplex_CheckExact(obj) || PyUnicode_CheckExact(obj) || PyBytes_CheckExact(obj) ||
           (PyArray_IsScalar(obj, Generic) && !PyArray_IsScalar(obj, Void));
}

/* Whether an array is an np.ma.MaskedArray; none exists until numpy.ma is imported. */
static inline int is_masked(PyObject *array)
{
    if (PyArray_CheckExact(array)) {
        return 0;
    }
    if (cache.ma_MaskedArray == NULL) {
        PyObject *name = PyUnicode_FromString("numpy.ma");
        PyObject *module = name == NULL ? NULL : PyImport_GetModule(name);
        Py_XDECREF(name);
        if (module != NULL) {
            cache.ma_MaskedArray = PyObject_GetAttrString(module, "MaskedArray");
            Py_DECREF(module);
        }
        if (cache.ma_MaskedArray == NULL) {
            PyErr_Clear();
            return 0;
        }
    }
    return PyObject_TypeCheck(array, (PyTypeObject *)cache.ma_MaskedArray);
}

/* np.asanyarray or np.asarray, with the copy rule of _cast_to_numpy: a new reference to an
 * array of any dtype but object and that is not masked, or FALLBACK. */
static PyObject *as_array(PyObject *obj, int as_any, int copy)
{
    PyObject *array = PyArray_FromAny(obj, NULL, 0, 0, as_any ? 0 : NPY_ARRAY_ENSUREARRAY, NULL);
    if (array == NULL) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }
    if (PyArray_TYPE((PyArrayObject *)array) == NPY_OBJECT || is_masked(array)) {
        Py_DECREF(array);
        RETURN_FALLBACK;
    }
    /* An empty array shares no memory with the array it views, so _cast_to_numpy leaves it
     * alone; any other object may share its memory unless NumPy made a new array from it */
    int shares = PyArray_Check(obj) ? PyArray_SIZE((PyArrayObject *)array) > 0 : !makes_new_array(obj);
    if (copy && shares) {
        /* A subclass copies itself through its own method, in Python */
        if (!PyArray_CheckExact(array)) {
            Py_DECREF(array);
            RETURN_FALLBACK;
        }
        PyObject *copied = PyArray_NewCopy((PyArrayObject *)array, NPY_CORDER);
        Py_DECREF(array);
        if (copied == NULL) {
            PyErr_Clear();
            RETURN_FALLBACK;
        }
        return copied;
    }
    return array;
}

/* np.asanyarray of anything but object and masked arrays, for the checks that only read an
 * array. */
static PyObject *any_array(PyObject *obj)
{
    if (PyArray_Check(obj)) {
        if (PyArray_TYPE((PyArrayObject *)obj) == NPY_OBJECT || is_masked(obj)) {
            RETURN_FALLBACK;
        }
        return Py_NewRef(obj);
    }
    return as_array(obj, 1, 0);
}

static int is_real_type(int typenum)
{
    return PyTypeNum_ISINTEGER(typenum) || PyTypeNum_ISFLOAT(typenum);
}

/* A Python or NumPy integer as a double; 0 for anything else, a boolean or timedelta included. */
static int integer_as_double(PyObject *obj, double *value)
{
    if (PyBool_Check(obj) || PyArray_IsScalar(obj, Timedelta) ||
        !(PyLong_Check(obj) || PyArray_IsScalar(obj, Integer))) {
        return 0;
    }
    *value = PyFloat_AsDouble(obj);
    if (*value == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        return 0;
    }
    return 1;
}

/* A Python number as a double; 0 when it is not one Python would accept as a number. */
static int as_double(PyObject *obj, double *value)
{
    if (PyFloat_Check(obj)) {
        *value = PyFloat_AsDouble(obj);
        return 1;
    }
    if (PyLong_Check(obj) || PyArray_IsScalar(obj, Number) || PyArray_IsScalar(obj, Bool)) {
        *value = PyFloat_AsDouble(obj);
        if (*value == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            return 0;
        }
        return 1;
    }
    return 0;
}

/* ---- Shapes ----------------------------------------------------------------------------- */

/* Read an int or a tuple of ints, none a bool, into dims. Returns the count, or -1 when the
 * value is not one the fast path takes (Python then validates or rejects it). */
static int read_dims(PyObject *spec, npy_intp *dims, npy_intp lowest)
{
    if (PyBool_Check(spec)) {
        return -1;
    }
    if (PyLong_Check(spec)) {
        long d = PyLong_AsLong(spec);
        if ((d == -1 && PyErr_Occurred()) || d < lowest) {
            PyErr_Clear();
            return -1;
        }
        dims[0] = d;
        return 1;
    }
    if (!PyTuple_Check(spec)) {
        return -1;
    }
    Py_ssize_t n = PyTuple_Size(spec);
    if (n > MAXDIMS) {
        return -1;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PyTuple_GetItem(spec, i);
        if (!PyLong_Check(item) || PyBool_Check(item)) {
            return -1;
        }
        long d = PyLong_AsLong(item);
        if ((d == -1 && PyErr_Occurred()) || d < lowest) {
            PyErr_Clear();
            return -1;
        }
        dims[i] = d;
    }
    return (int)n;
}

/* Whether a shape has one shape spec, -1 standing for any size. 1, 0, or -1 to fall back. */
static int shape_matches(const npy_intp *shape, int ndim, PyObject *spec)
{
    npy_intp dims[MAXDIMS];
    int n = read_dims(spec, dims, -1);
    if (n < 0) {
        return -1;
    }
    if (n != ndim) {
        return 0;
    }
    for (int i = 0; i < n; i++) {
        if (dims[i] != -1 && dims[i] != shape[i]) {
            return 0;
        }
    }
    return 1;
}

/* check_shape on a shape: a shape spec, or a list of them of which one must match. */
static int dims_ok(const npy_intp *shape, int ndim, PyObject *spec)
{
    if (!PyList_Check(spec)) {
        return shape_matches(shape, ndim, spec);
    }
    Py_ssize_t n = PyList_Size(spec);
    for (Py_ssize_t i = 0; i < n; i++) {
        int match = shape_matches(shape, ndim, PyList_GetItem(spec, i));
        if (match != 0) {
            return match;
        }
    }
    return 0;
}

/* check_shape on an array. */
static int shape_ok(PyArrayObject *array, PyObject *spec)
{
    return dims_ok(PyArray_DIMS(array), PyArray_NDIM(array), spec);
}

/* Read the integers a NumPy integer or an integer array of at most one dimension holds as
 * doubles, for the small specs that name sizes. Returns the count, or -1 for anything else,
 * such as a masked array. */
static Py_ssize_t read_numbers(PyObject *spec, double **numbers, PyObject **holder)
{
    if (!PyArray_Check(spec) && !PyArray_IsScalar(spec, Integer)) {
        return -1;
    }
    PyArrayObject *array = (PyArrayObject *)PyArray_FromAny(spec, NULL, 0, 0, 0, NULL);
    if (array == NULL) {
        PyErr_Clear(); /* GCOV_EXCL_LINE */
        return -1; /* GCOV_EXCL_LINE */
    }
    if (!PyTypeNum_ISINTEGER(PyArray_TYPE(array)) || PyArray_NDIM(array) > 1 ||
        is_masked((PyObject *)array)) {
        Py_DECREF(array);
        return -1;
    }
    PyObject *doubles = PyArray_FromArray(array, PyArray_DescrFromType(NPY_DOUBLE),
                                          NPY_ARRAY_CARRAY_RO | NPY_ARRAY_FORCECAST);
    Py_DECREF(array);
    if (doubles == NULL) {
        PyErr_Clear();
        return -1;
    }
    *holder = doubles;
    *numbers = (double *)PyArray_DATA((PyArrayObject *)doubles);
    return PyArray_SIZE((PyArrayObject *)doubles);
}

/* Whether `value` equals a Python int. 1, 0, or -1 to fall back for anything else. */
static int equals_int(npy_intp value, PyObject *spec)
{
    if (!PyLong_CheckExact(spec) && (PyBool_Check(spec) || !PyLong_Check(spec))) {
        return -1;
    }
    long v = PyLong_AsLong(spec);
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return -1;
    }
    return v == value;
}

/* Whether `value` is the integer `spec`, or among the integers of a list, a tuple or an
 * array. 1, 0, or -1 to fall back. */
static int number_in(npy_intp value, PyObject *spec)
{
    if (PyLong_Check(spec)) {
        return equals_int(value, spec);
    }
    if (PyList_Check(spec) || PyTuple_Check(spec)) {
        Py_ssize_t n = PySequence_Size(spec);
        int found = 0;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *item = PyList_Check(spec) ? PyList_GetItem(spec, i) : PyTuple_GetItem(spec, i);
            int equal = item == NULL ? -1 : equals_int(value, item);
            if (equal < 0) {
                PyErr_Clear();
                return -1;
            }
            found |= equal;
        }
        return found;
    }
    double *numbers;
    PyObject *holder;
    Py_ssize_t n = read_numbers(spec, &numbers, &holder);
    if (n < 0) {
        return -1;
    }
    int found = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        /* Beyond 2**53 a double no longer tells neighbouring integers apart */
        if (fabs(numbers[i]) > 9007199254740992.0) {
            found = -1;
            break;
        }
        if (numbers[i] == (double)value) {
            found = 1;
        }
    }
    Py_DECREF(holder);
    return found;
}

/* check_length's constraints on a known length. 1, 0, or -1 to fall back. */
static int length_checks(npy_intp length, PyObject *exact, PyObject *minimum, PyObject *maximum)
{
    if (exact != NULL) {
        int found = number_in(length, exact);
        if (found != 1) {
            return found;
        }
    }
    double low = 0, high = 0;
    if (minimum != NULL && !integer_as_double(minimum, &low)) {
        return -1;
    }
    if (maximum != NULL && !integer_as_double(maximum, &high)) {
        return -1;
    }
    if (minimum != NULL && maximum != NULL && !(low <= high)) {
        return -1;
    }
    if (minimum != NULL && (double)length < low) {
        return 0;
    }
    if (maximum != NULL && (double)length > high) {
        return 0;
    }
    return 1;
}

/* check_length on an array with allow_scalar=True. */
static int length_ok(PyArrayObject *array, PyObject *exact, PyObject *minimum, PyObject *maximum)
{
    npy_intp length = PyArray_NDIM(array) == 0 ? 1 : PyArray_DIM(array, 0);
    return length_checks(length, exact, minimum, maximum);
}

/* _dtype_of: the dtype an object names, or the dtype of the array it becomes. A new
 * reference, or NULL with the error cleared. */
static PyArray_Descr *dtype_of(PyObject *obj)
{
    if (PyArray_Check(obj)) {
        PyArray_Descr *descr = PyArray_DESCR((PyArrayObject *)obj);
        Py_INCREF((PyObject *)descr);
        return descr;
    }
    PyArray_Descr *descr = NULL;
    if (PyArray_DescrConverter(obj, &descr)) {
        return descr;
    }
    PyErr_Clear();
    PyObject *array = as_array(obj, 1, 0);
    if (array == FALLBACK) {
        Py_DECREF(array);
        return NULL;
    }
    descr = PyArray_DESCR((PyArrayObject *)array);
    Py_INCREF((PyObject *)descr);
    Py_DECREF(array);
    return descr;
}

/* Whether an array has the dimensions given, -1 standing for any size. */
static int has_dims(PyArrayObject *array, const npy_intp *dims, int nd)
{
    if (PyArray_NDIM(array) != nd) {
        return 0;
    }
    for (int i = 0; i < nd; i++) {
        if (dims[i] != -1 && dims[i] != PyArray_DIM(array, i)) {
            return 0;
        }
    }
    return 1;
}

/* np.broadcast_to for a plain ndarray: a read-only view with zero strides where the array
 * repeats. FALLBACK when the shapes are incompatible, which Python reports. */
static PyObject *broadcast_view(PyArrayObject *array, npy_intp *dims, int nd)
{
    int ndim = PyArray_NDIM(array);
    if (nd < ndim) {
        RETURN_FALLBACK;
    }
    npy_intp strides[MAXDIMS];
    for (int i = 0; i < nd; i++) {
        int j = i - (nd - ndim);
        if (j < 0 || PyArray_DIM(array, j) == 1) {
            strides[i] = 0;
        }
        else if (PyArray_DIM(array, j) == dims[i]) {
            strides[i] = PyArray_STRIDE(array, j);
        }
        else {
            RETURN_FALLBACK;
        }
    }
    PyArray_Descr *descr = PyArray_DESCR(array);
    Py_INCREF((PyObject *)descr);
    PyObject *view = PyArray_NewFromDescr(&PyArray_Type, descr, nd, dims, strides,
                                          PyArray_DATA(array), 0, NULL);
    if (view == NULL) {
        return NULL;
    }
    Py_INCREF((PyObject *)array);
    if (PyArray_SetBaseObject((PyArrayObject *)view, (PyObject *)array) < 0) {
        Py_DECREF(view);
        return NULL; /* GCOV_EXCL_LINE */
    }
    return view;
}

/* ---- Data types ------------------------------------------------------------------------- */

/* np.issubdtype(descr, base) for a single base. 1, 0, or -1 to fall back. */
static int subdtype(PyArray_Descr *descr, PyObject *base)
{
    PyObject *cls;
    PyArray_Descr *base_descr = NULL;
    if (base == Py_None) {
        return -1;
    }
    if (PyType_Check(base) && PyType_IsSubtype((PyTypeObject *)base, (PyTypeObject *)cache.np_generic)) {
        cls = base;
    }
    else {
        if (!PyArray_DescrConverter(base, &base_descr)) {
            PyErr_Clear();
            return -1;
        }
        cls = (PyObject *)base_descr->typeobj;
    }
    int result = PyObject_IsSubclass((PyObject *)descr->typeobj, cls);
    Py_XDECREF((PyObject *)base_descr);
    if (result < 0) {
        PyErr_Clear();
        return -1;
    }
    return result;
}

/* check_subdtype: one base, or a tuple or list of bases of which one must match. */
static int subdtype_ok(PyArray_Descr *descr, PyObject *base)
{
    if (!PyTuple_Check(base) && !PyList_Check(base)) {
        return subdtype(descr, base);
    }
    Py_ssize_t n = PySequence_Size(base);
    /* None among the bases is an error whichever of them matches */
    if (PySequence_Contains(base, Py_None) != 0) {
        PyErr_Clear();
        return -1;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PySequence_GetItem(base, i);
        if (item == NULL) {
            PyErr_Clear();
            return -1;
        }
        int match = subdtype(descr, item);
        Py_DECREF(item);
        if (match != 0) {
            return match;
        }
    }
    return 0;
}

/* ---- Output ------------------------------------------------------------------------------ */

/* dtype_out as NumPy reads it. */
typedef struct {
    int typenum;
    int bits;
    int native;           /* whether its byte order is the machine's */
    PyArray_Descr *descr; /* a new reference, or NULL when there is none */
} out_dtype;

/* The dtype the builtin `int` names, set once at import. */
static PyArray_Descr *int_descr;

/* Ask NumPy which dtype the builtin `int` names. */
static int find_int_descr(void)
{
    return PyArray_DescrConverter((PyObject *)&PyLong_Type, &int_descr) ? 0 : -1;
}

/* Read dtype_out. 0 when NumPy does not read it, with the error cleared. */
static int read_out(PyObject *dtype, out_dtype *out)
{
    if (dtype == (PyObject *)&PyLong_Type) {
        out->descr = int_descr;
        Py_INCREF((PyObject *)int_descr);
    }
    else if (dtype == (PyObject *)&PyFloat_Type) {
        out->descr = PyArray_DescrFromType(NPY_DOUBLE);
    }
    else if (!PyArray_DescrConverter(dtype, &out->descr)) {
        PyErr_Clear();
        out->descr = NULL;
        return 0;
    }
    out->typenum = out->descr->type_num;
    out->bits = 8 * (int)PyDataType_ELSIZE(out->descr);
    out->native = PyArray_ISNBO(out->descr->byteorder);
    return 1;
}

/* ndarray.astype(dtype, copy=False) to a numeric or bool dtype, or the fallback for any other
 * dtype. */
static PyObject *cast_to(PyArrayObject *array, const out_dtype *dtype)
{
    int from = PyArray_TYPE(array);
    /* A number type the array has, both in the machine's byte order, leaves the array as it is */
    if (from == dtype->typenum && PyTypeNum_ISNUMBER(from) && dtype->native &&
        PyArray_ISNOTSWAPPED(array)) {
        return Py_NewRef((PyObject *)array);
    }
    if (!(PyTypeNum_ISNUMBER(dtype->typenum) || dtype->typenum == NPY_BOOL)) {
        RETURN_FALLBACK;
    }
    Py_INCREF((PyObject *)dtype->descr);
    PyObject *out = PyArray_FromArray(array, dtype->descr, NPY_ARRAY_FORCECAST);
    if (out == NULL) {
        PyErr_Clear();
        RETURN_FALLBACK;
    }
    return out;
}

/* ndarray.tolist(), through the method for subclasses that override it. */
static PyObject *to_list(PyArrayObject *array)
{
    if (PyArray_CheckExact(array)) {
        return PyArray_ToList(array);
    }
    return PyObject_CallMethod((PyObject *)array, "tolist", NULL);
}

/* A one-dimensional float64 or int64 array as a tuple or a list of Python numbers: a new
 * reference, or NULL with no error set for any other array. */
static PyObject *flat_sequence(PyArrayObject *array, int as_tuple)
{
    int type = PyArray_TYPE(array);
    int whole = PyTypeNum_ISSIGNED(type) && PyArray_ITEMSIZE(array) == 8;
    if (!PyArray_CheckExact(array) || PyArray_NDIM(array) != 1 || !(type == NPY_DOUBLE || whole) ||
        !PyArray_ISBEHAVED_RO(array)) {
        return NULL;
    }
    npy_intp n = PyArray_DIM(array, 0), stride = PyArray_STRIDE(array, 0);
    const char *p = PyArray_BYTES(array);
    PyObject *out = as_tuple ? PyTuple_New(n) : PyList_New(n);
    for (npy_intp k = 0; out != NULL && k < n; k++, p += stride) {
        PyObject *item = whole ? PyLong_FromLongLong(*(const npy_int64 *)p)
                               : PyFloat_FromDouble(*(const npy_double *)p);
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
    if (out == NULL) {
        PyErr_Clear(); /* GCOV_EXCL_LINE */
    }
    return out;
}

/* Nested lists as nested tuples. */
static PyObject *to_tuple(PyObject *obj)
{
    if (!PyList_Check(obj)) {
        return Py_NewRef(obj);
    }
    Py_ssize_t n = PyList_Size(obj);
    PyObject *tuple = PyTuple_New(n);
    if (tuple == NULL) {
        return NULL; /* GCOV_EXCL_LINE */
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = to_tuple(PyList_GetItem(obj, i));
        if (item == NULL) {
            Py_DECREF(tuple);
            return NULL; /* GCOV_EXCL_LINE */
        }
        PyTuple_SetItem(tuple, i, item);
    }
    return tuple;
}
