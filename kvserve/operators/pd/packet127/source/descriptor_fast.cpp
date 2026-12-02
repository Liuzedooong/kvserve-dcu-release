#include <Python.h>
#include <stdint.h>
static bool integer(PyObject* object,int64_t& out){
 PyObject* v=PyNumber_Index(object);if(!v)return false;
 out=PyLong_AsLongLong(v);Py_DECREF(v);return !PyErr_Occurred();
}
extern "C" int kv_rows(PyObject* rows,int64_t* out,int64_t blocks){
 PyObject* seq=PySequence_Fast(rows,"rows must be a sequence");if(!seq)return -1;
 Py_ssize_t n=PySequence_Fast_GET_SIZE(seq);
 if(n<1||n>32){Py_DECREF(seq);PyErr_SetString(PyExc_ValueError,"LC67 rows");return -1;}
 int64_t values[32];
 for(Py_ssize_t i=0;i<n;i++){
  if(!integer(PySequence_Fast_GET_ITEM(seq,i),values[i])){Py_DECREF(seq);return -1;}
  if(values[i]<0||values[i]>=blocks){Py_DECREF(seq);PyErr_SetString(PyExc_ValueError,"LC67 rows");return -1;}
 }
 for(Py_ssize_t i=0;i<(n+3)/4*4;i++)out[i]=values[i<n?i:n-1];
 Py_DECREF(seq);return int(n);
}
extern "C" int kv_pairs(PyObject* pairs,int64_t* out,int64_t wire_bytes,int64_t blocks,int64_t capacity){
 PyObject* seq=PySequence_Fast(pairs,"pairs must be a sequence");if(!seq)return -1;
 Py_ssize_t n=PySequence_Fast_GET_SIZE(seq);
 if(n<1||n>8192){Py_DECREF(seq);PyErr_SetString(PyExc_ValueError,"LC67 restore range");return -1;}
 // Caller waits for the prior slot user before mutation; errors submit no GPU work.
 for(Py_ssize_t i=0;i<n;i++){
  PyObject* item=PySequence_Fast(PySequence_Fast_GET_ITEM(seq,i),"pair must be a sequence");
  if(!item){Py_DECREF(seq);return -1;}
  if(PySequence_Fast_GET_SIZE(item)!=2){Py_DECREF(item);Py_DECREF(seq);PyErr_SetString(PyExc_ValueError,"pair requires offset and row");return -1;}
  int64_t offset,row;bool valid=integer(PySequence_Fast_GET_ITEM(item,0),offset)&&integer(PySequence_Fast_GET_ITEM(item,1),row);
  Py_DECREF(item);if(!valid){Py_DECREF(seq);return -1;}
  if(offset<0||capacity<1||offset%capacity||wire_bytes<capacity||offset>wire_bytes-capacity||row<0||row>=blocks){
   Py_DECREF(seq);PyErr_SetString(PyExc_ValueError,"LC67 restore range");return -1;
  }
  out[2*i]=offset;out[2*i+1]=row;
 }
 Py_DECREF(seq);return int(n);
}
