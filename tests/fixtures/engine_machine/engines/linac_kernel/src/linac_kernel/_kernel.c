/*
 * The horizontal transfer matrix of a run of linac elements.
 *
 * Each element is a (length, k1) pair: k1 = 0 is a drift, k1 > 0 a focusing
 * and k1 < 0 a defocusing thick quadrupole. The run's matrix is the product
 * of the element matrices in beam order, multiplied by GSL's BLAS.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_version.h>

static void element_matrix(gsl_matrix *m, double length, double k1)
{
    double c = 1.0, s = length, sp = 0.0;
    if (k1 > 0.0) {
        double w = sqrt(k1);
        c = cos(w * length);
        s = sin(w * length) / w;
        sp = -w * sin(w * length);
    } else if (k1 < 0.0) {
        double w = sqrt(-k1);
        c = cosh(w * length);
        s = sinh(w * length) / w;
        sp = w * sinh(w * length);
    }
    gsl_matrix_set(m, 0, 0, c);
    gsl_matrix_set(m, 0, 1, s);
    gsl_matrix_set(m, 1, 0, sp);
    gsl_matrix_set(m, 1, 1, c);
}

static PyObject *transfer(PyObject *self, PyObject *args)
{
    PyObject *elements, *seq;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &elements)) {
        return NULL;
    }
    seq = PySequence_Fast(elements, "elements must be a sequence of (length, k1) pairs");
    if (seq == NULL) {
        return NULL;
    }
    gsl_matrix *total = gsl_matrix_alloc(2, 2);
    gsl_matrix *element = gsl_matrix_alloc(2, 2);
    gsl_matrix *product = gsl_matrix_alloc(2, 2);
    gsl_matrix_set_identity(total);
    Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
    PyObject *result = NULL;
    for (Py_ssize_t i = 0; i < count; i++) {
        double length, k1;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(seq, i), "dd", &length, &k1)) {
            goto done;
        }
        element_matrix(element, length, k1);
        gsl_blas_dgemm(CblasNoTrans, CblasNoTrans, 1.0, element, total, 0.0, product);
        gsl_matrix_memcpy(total, product);
    }
    result = Py_BuildValue(
        "(dddd)",
        gsl_matrix_get(total, 0, 0),
        gsl_matrix_get(total, 0, 1),
        gsl_matrix_get(total, 1, 0),
        gsl_matrix_get(total, 1, 1));
done:
    gsl_matrix_free(product);
    gsl_matrix_free(element);
    gsl_matrix_free(total);
    Py_DECREF(seq);
    return result;
}

static PyObject *gsl_version_text(PyObject *self, PyObject *unused)
{
    (void)self;
    (void)unused;
    return PyUnicode_FromString(gsl_version);
}

static PyMethodDef methods[] = {
    {"transfer", transfer, METH_VARARGS,
     "transfer(elements) -> (m11, m12, m21, m22) of a run of (length, k1) elements."},
    {"gsl_version", gsl_version_text, METH_NOARGS,
     "The version of the GSL library the kernel is linked against at run time."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_kernel", "The linac transfer kernel.", -1, methods,
};

PyMODINIT_FUNC PyInit__kernel(void)
{
    return PyModule_Create(&module);
}
