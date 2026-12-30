// CPU-only LC descriptor encoder. Requires GIL and the image's Python 3.12 ABI.
// No pointers to a Python object or buffer escape this call.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>
extern "C" int lc_ids86(PyObject* src,PyObject* copy,PyObject* dst) {
    if(!PyGILState_Check() || !PyList_CheckExact(src) || !PyList_CheckExact(copy))return 0;
    const Py_ssize_t n=PyList_GET_SIZE(src);
    if(n<1 || n>131072 || PyList_GET_SIZE(copy)!=n) return 0;
    Py_buffer v{};
    if(PyObject_GetBuffer(dst,&v,PyBUF_WRITABLE|PyBUF_C_CONTIGUOUS|PyBUF_FORMAT))return -1;
    int ok=(v.ndim==1 && v.itemsize==sizeof(int32_t) && v.len==n*sizeof(int32_t)
       && v.format && std::strcmp(v.format,"i")==0 && (uintptr_t(v.buf)&3u)==0);
    int32_t *out=static_cast<int32_t*>(v.buf);
    if(ok) for(Py_ssize_t i=0;i<n;i++) {
        PyObject* x=PyList_GET_ITEM(src,i);
        PyObject* y=PyList_GET_ITEM(copy,i);
        if(!PyLong_CheckExact(x)) {ok=0; break;}
#if PY_MAJOR_VERSION==3 && PY_MINOR_VERSION==12
        if(!_PyLong_IsCompact((PyLongObject*)x)){ok=0;break;}
        Py_ssize_t a=_PyLong_CompactValue((PyLongObject*)x);
        if(x!=y&&(!PyLong_CheckExact(y)||!_PyLong_IsCompact((PyLongObject*)y)||
                a!=_PyLong_CompactValue((PyLongObject*)y))){ok=0;break;}
#else
        int overflow=0;
        long a=PyLong_AsLongAndOverflow(x,&overflow);
        if(overflow||a<INT32_MIN||a>INT32_MAX){ ok=0; break;}
        if(x!=y&&(!PyLong_CheckExact(y)||PyLong_AsLongAndOverflow(y,&overflow)!=a||overflow)){ok=0;break;}
#endif
        out[i]=static_cast<int32_t>(a);
    }
    PyBuffer_Release(&v);
    return ok;
}
