#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <dlfcn.h>

typedef int (*hip_launch_t)(void *, unsigned, unsigned, unsigned, unsigned,
                            unsigned, unsigned, unsigned, void *, void **, void **);

typedef struct {
    PyObject *vectors, *lengths, *owner;
    uint64_t base, page, function, stream, device_bases, wire;
    int blocks, max_batch;
    unsigned grid_x, layers, threads, shared;
    void *hip_library;
    hip_launch_t launch;
} Plan;

static const char *CAPSULE_NAME = "scnet_native_submit.Plan";

static void destroy_plan(PyObject *capsule) {
    Plan *plan = PyCapsule_GetPointer(capsule, CAPSULE_NAME);
    if (!plan) { PyErr_Clear(); return; }
    Py_XDECREF(plan->vectors);
    Py_XDECREF(plan->lengths);
    Py_XDECREF(plan->owner);
    if (plan->hip_library) dlclose(plan->hip_library);
    PyMem_Free(plan);
}

static int builtin_sequence(PyObject *value) {
    return PyList_CheckExact(value) || PyTuple_CheckExact(value);
}

static Py_ssize_t sequence_size(PyObject *value) {
    return PyList_CheckExact(value) ? PyList_GET_SIZE(value) : PyTuple_GET_SIZE(value);
}

static PyObject *sequence_item(PyObject *value, Py_ssize_t index) {
    return PyList_CheckExact(value) ? PyList_GET_ITEM(value, index) : PyTuple_GET_ITEM(value, index);
}

static PyObject *make_plan(PyObject *self, PyObject *args) {
    PyObject *vectors, *lengths, *owner;
    unsigned long long base, page, function, stream, device_bases, wire;
    int blocks, max_batch;
    unsigned grid_x, layers, threads, shared;
    if (!PyArg_ParseTuple(args, "OOOKKiiKKKKIIII", &vectors, &lengths, &owner,
                          &base, &page, &blocks, &max_batch, &function, &stream,
                          &device_bases, &wire, &grid_x, &layers, &threads, &shared)) return NULL;
    if (!PyTuple_CheckExact(vectors) || !PyTuple_CheckExact(lengths) || blocks <= 0 || blocks > 32768 ||
        max_batch <= 0 || max_batch > 16 || !layers || PyTuple_GET_SIZE(vectors) != blocks ||
        PyTuple_GET_SIZE(lengths) != layers || !base || !page || !grid_x || !threads) {
        PyErr_SetString(PyExc_ValueError, "invalid fixed plan dimensions"); return NULL;
    }
    /* Validate the immutable reference once, before it can back any kernel launch. */
    PyObject *first = PyTuple_GET_ITEM(vectors, 0);
    if (!PyTuple_CheckExact(first) || PyTuple_GET_SIZE(first) != layers) {
        PyErr_SetString(PyExc_ValueError, "invalid initial address vector"); return NULL;
    }
    for (unsigned j = 0; j < layers; ++j) {
        PyObject *a = PyTuple_GET_ITEM(first, j), *n = PyTuple_GET_ITEM(lengths, j);
        if (!PyLong_CheckExact(a) || !PyLong_CheckExact(n) || PyLong_AsUnsignedLongLong(n) != page || PyErr_Occurred()) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid page reference");
            return NULL;
        }
    }
    if (PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(first, 0)) != base || PyErr_Occurred()) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "first page base mismatch");
        return NULL;
    }
    for (int i = 0; i < blocks; ++i) {
        PyObject *row = PyTuple_GET_ITEM(vectors, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != layers) {
            PyErr_SetString(PyExc_ValueError, "invalid reference vector"); return NULL;
        }
        for (unsigned j = 0; j < layers; ++j) {
            PyObject *value = PyTuple_GET_ITEM(row, j);
            if (!PyLong_CheckExact(value)) { PyErr_SetString(PyExc_ValueError, "non-integer reference"); return NULL; }
            uint64_t a = PyLong_AsUnsignedLongLong(value);
            uint64_t b = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(first, j));
            if (PyErr_Occurred()) return NULL;
            if (a != b + (uint64_t)i * page) {
                PyErr_SetString(PyExc_ValueError, "reference vector geometry mismatch"); return NULL;
            }
        }
    }
    Plan *plan = PyMem_Calloc(1, sizeof(*plan));
    if (!plan) return PyErr_NoMemory();
    Py_INCREF(vectors); Py_INCREF(lengths); Py_INCREF(owner);
    plan->vectors = vectors; plan->lengths = lengths; plan->owner = owner;
    plan->base=base; plan->page=page; plan->blocks=blocks; plan->max_batch=max_batch;
    plan->function=function; plan->stream=stream; plan->device_bases=device_bases; plan->wire=wire;
    plan->grid_x=grid_x; plan->layers=layers; plan->threads=threads; plan->shared=shared;
    if (function) {
        plan->hip_library = dlopen("libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
        if (plan->hip_library) plan->launch = (hip_launch_t)dlsym(plan->hip_library, "hipModuleLaunchKernel");
        if (!plan->launch || !device_bases || !wire) {
            if (plan->hip_library) dlclose(plan->hip_library);
            Py_DECREF(vectors); Py_DECREF(lengths); Py_DECREF(owner); PyMem_Free(plan);
            PyErr_SetString(PyExc_RuntimeError, "HIP launcher or bound GPU pointers unavailable"); return NULL;
        }
    }
    PyObject *capsule = PyCapsule_New(plan, CAPSULE_NAME, destroy_plan);
    if (!capsule) {
        if (plan->hip_library) dlclose(plan->hip_library);
        Py_DECREF(vectors); Py_DECREF(lengths); Py_DECREF(owner); PyMem_Free(plan);
    }
    return capsule;
}

/* Returns 0 on success, 1 for non-builtin inputs that must use Python fallback,
 * and -1 on invalid data or errors. No GPU side effect occurs here. */
static int validate(Plan *plan, PyObject *all_addrs, PyObject *all_sizes,
                    Py_ssize_t start, Py_ssize_t stop, uint32_t *ids) {
    if (!builtin_sequence(all_addrs) || !builtin_sequence(all_sizes)) return 1;
    Py_ssize_t n = sequence_size(all_addrs);
    if (n != sequence_size(all_sizes) || start < 0 || stop > n || stop <= start || stop-start > plan->max_batch) {
        PyErr_SetString(PyExc_ValueError, "invalid batch bounds or arrays"); return -1;
    }
    for (Py_ssize_t i = start; i < stop; ++i) {
        PyObject *a = sequence_item(all_addrs, i), *s = sequence_item(all_sizes, i);
        if (!builtin_sequence(a) || !builtin_sequence(s)) return 1;
        if (sequence_size(a) != plan->layers || sequence_size(s) != plan->layers) {
            PyErr_SetString(PyExc_ValueError, "variable or incomplete Store object is unsupported"); return -1;
        }
        PyObject *first = sequence_item(a, 0);
        if (!PyLong_CheckExact(first)) return 1;
        int overflow = 0;
        long long signed_pointer = PyLong_AsLongLongAndOverflow(first, &overflow);
        if (PyErr_Occurred()) return -1;
        if (overflow || signed_pointer < 0) {
            PyErr_SetString(PyExc_ValueError, "Store pointer is not at a valid block page boundary"); return -1;
        }
        uint64_t pointer = (uint64_t)signed_pointer;
        if (pointer < plan->base || (pointer-plan->base) % plan->page) {
            PyErr_SetString(PyExc_ValueError, "Store pointer is not at a block page boundary"); return -1;
        }
        uint64_t block = (pointer-plan->base) / plan->page;
        if (block >= (uint64_t)plan->blocks) {
            PyErr_SetString(PyExc_ValueError, "Store pointer references an out-of-range block"); return -1;
        }
        PyObject *expected = PyTuple_GET_ITEM(plan->vectors, (Py_ssize_t)block);
        for (unsigned j = 0; j < plan->layers; ++j) {
            PyObject *addr = sequence_item(a, j), *len = sequence_item(s, j);
            if (!PyLong_CheckExact(addr) || !PyLong_CheckExact(len)) return 1;
            int addr_ok = PyObject_RichCompareBool(addr, PyTuple_GET_ITEM(expected, j), Py_EQ);
            if (addr_ok < 0) return -1;
            int len_ok = PyObject_RichCompareBool(len, PyTuple_GET_ITEM(plan->lengths, j), Py_EQ);
            if (len_ok < 0) return -1;
            if (!addr_ok || !len_ok) {
                PyErr_SetString(PyExc_ValueError, "Store vector does not exactly match one logical block"); return -1;
            }
        }
        ids[i-start] = (uint32_t)block;
    }
    return 0;
}

static int parse_call(PyObject *args, Plan **plan, PyObject **addrs, PyObject **sizes,
                      Py_ssize_t *start, Py_ssize_t *stop, uint32_t *ids) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "OOOnn", &capsule, addrs, sizes, start, stop)) return -1;
    *plan = PyCapsule_GetPointer(capsule, CAPSULE_NAME);
    if (!*plan) return -1;
    return validate(*plan, *addrs, *sizes, *start, *stop, ids);
}

static PyObject *validate_only(PyObject *self, PyObject *args) {
    Plan *plan; PyObject *addrs, *sizes; Py_ssize_t start, stop; uint32_t ids[16] = {0};
    int status = parse_call(args, &plan, &addrs, &sizes, &start, &stop, ids);
    if (status < 0) return NULL;
    if (status > 0) Py_RETURN_NOTIMPLEMENTED;
    PyObject *out = PyTuple_New(stop-start);
    if (!out) return NULL;
    for (Py_ssize_t i = 0; i < stop-start; ++i) {
        PyObject *id = PyLong_FromUnsignedLong(ids[i]);
        if (!id) { Py_DECREF(out); return NULL; }
        PyTuple_SET_ITEM(out, i, id);
    }
    return out;
}

static PyObject *encode(PyObject *self, PyObject *args) {
    Plan *plan; PyObject *addrs, *sizes; Py_ssize_t start, stop; uint32_t ids[16] = {0}, packed[8] = {0};
    int status = parse_call(args, &plan, &addrs, &sizes, &start, &stop, ids);
    if (status < 0) return NULL;
    if (status > 0) Py_RETURN_NOTIMPLEMENTED;
    if (!plan->launch) { PyErr_SetString(PyExc_RuntimeError, "plan is validation only"); return NULL; }
    PyObject *closed = PyObject_GetAttrString(plan->owner, "closed");
    if (!closed) return NULL;
    int is_closed = PyObject_IsTrue(closed);
    Py_DECREF(closed);
    if (is_closed < 0) return NULL;
    if (is_closed) { PyErr_SetString(PyExc_RuntimeError, "encoder is closed"); return NULL; }
    for (Py_ssize_t i = 0; i < stop-start; ++i) packed[i/2] |= ids[i] << ((i%2)*16);
    void *bases = (void *)(uintptr_t)plan->device_bases, *wire = (void *)(uintptr_t)plan->wire;
    void *unused0 = NULL, *unused1 = NULL;
    void *params[] = {&bases, &wire, &packed[0], &packed[1], &packed[2], &packed[3],
                      &packed[4], &packed[5], &packed[6], &packed[7], &unused0, &unused1};
    int result = plan->launch((void *)(uintptr_t)plan->function, plan->grid_x,
                              plan->layers * (unsigned)(stop-start), 1, plan->threads, 1, 1,
                              plan->shared, (void *)(uintptr_t)plan->stream, params, NULL);
    if (result) { PyErr_Format(PyExc_RuntimeError, "hipModuleLaunchKernel returned %d", result); return NULL; }
    Py_RETURN_NONE;
}


/* Registered geometry is immutable. Dynamic rows are validated once here;
 * no per-call reconstruction/comparison of layer address vectors is needed. */
static PyObject *encode_rows(PyObject *self, PyObject *args) {
    PyObject *capsule, *rows;
    if (!PyArg_ParseTuple(args, "OO", &capsule, &rows)) return NULL;
    Plan *plan = PyCapsule_GetPointer(capsule, CAPSULE_NAME);
    if (!plan) return NULL;
    if (!builtin_sequence(rows)) {
        PyErr_SetString(PyExc_TypeError, "rows must be an exact list or tuple"); return NULL;
    }
    Py_ssize_t n = sequence_size(rows);
    if (n <= 0 || n > plan->max_batch) {
        PyErr_SetString(PyExc_ValueError, "invalid registered row batch"); return NULL;
    }
    uint32_t packed[8] = {0};
    for (Py_ssize_t i=0; i<n; ++i) {
        PyObject *value=sequence_item(rows,i);
        if (!PyLong_CheckExact(value)) {
            PyErr_SetString(PyExc_TypeError, "row must be an exact integer"); return NULL;
        }
        int overflow=0;
        long long row=PyLong_AsLongLongAndOverflow(value,&overflow);
        if (PyErr_Occurred()) return NULL;
        if (overflow || row<0 || row>=plan->blocks) {
            PyErr_SetString(PyExc_ValueError, "row is outside registered pages"); return NULL;
        }
        packed[i/2] |= (uint32_t)row << ((i%2)*16);
    }
    if (!plan->launch) { PyErr_SetString(PyExc_RuntimeError,"plan is validation only"); return NULL; }
    PyObject *closed=PyObject_GetAttrString(plan->owner,"closed");
    if (!closed) return NULL;
    int is_closed=PyObject_IsTrue(closed);Py_DECREF(closed);
    if (is_closed<0) return NULL;
    if (is_closed) { PyErr_SetString(PyExc_RuntimeError,"encoder is closed"); return NULL; }
    void *bases=(void *)(uintptr_t)plan->device_bases,*wire=(void *)(uintptr_t)plan->wire;
    void *unused0=NULL,*unused1=NULL;
    void *params[]={&bases,&wire,&packed[0],&packed[1],&packed[2],&packed[3],
                   &packed[4],&packed[5],&packed[6],&packed[7],&unused0,&unused1};
    int result=plan->launch((void *)(uintptr_t)plan->function,plan->grid_x,
        plan->layers*(unsigned)n,1,plan->threads,1,1,plan->shared,
        (void *)(uintptr_t)plan->stream,params,NULL);
    if (result) { PyErr_Format(PyExc_RuntimeError,"hipModuleLaunchKernel returned %d",result); return NULL; }
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"encode_rows", encode_rows, METH_VARARGS, "Validate registered row IDs and enqueue a fused INT4 kernel."},
    {"make_plan", make_plan, METH_VARARGS, "Create a fixed validated host/GPU launch plan."},
    {"validate", validate_only, METH_VARARGS, "Validate complete vectors and return their block IDs."},
    {"encode", encode, METH_VARARGS, "Validate all vectors and enqueue one fused GPU kernel."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "scnet_native_submit", NULL, -1, methods};
PyMODINIT_FUNC PyInit_scnet_native_submit(void) { return PyModule_Create(&module); }
