# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# distutils: language = c++
"""Cython C++20 single-entrypoint wrapper for uniform ER-iCCSD(T)(3)-MP2(4)."""
from libc.stdint cimport int64_t
from libc.math cimport isnan
from cpython.buffer cimport Py_buffer, PyObject_GetBuffer, PyBuffer_Release, PyBUF_SIMPLE, PyBUF_ANY_CONTIGUOUS
cimport scipy.linalg.cython_lapack as lapack

cdef extern from "ifci_core.hpp" namespace "ifci":
    cdef struct BlasLapackAPI:
        void (*dsyevd)(char *jobz, char *uplo, int *n, double *a, int *lda, double *w, double *work, int *lwork, int *iwork, int *liwork, int *info) noexcept
        void (*ssyevd)(char *jobz, char *uplo, int *n, float *a, int *lda, float *w, float *work, int *lwork, int *iwork, int *liwork, int *info) noexcept

    cdef double ifci_solve_core(
        const BlasLapackAPI &api,
        int n, int ne,
        const double *S_in, const double *H_in, const double *V_in,
        int64_t &flops_out, double *stage_ms_out
    ) noexcept nogil


cdef BlasLapackAPI _API

cdef void _init_api():
    _API.dsyevd = <void (*)(char*, char*, int*, double*, int*, double*, double*, int*, int*, int*, int*) noexcept>lapack.dsyevd
    _API.ssyevd = <void (*)(char*, char*, int*, float*, int*, float*, float*, int*, int*, int*, int*) noexcept>lapack.ssyevd

_init_api()


def solve_ifci(object overlap, object one_body, object two_body, int ne):
    cdef Py_buffer b_ov, b_h, b_v
    cdef bint got_ov = 0, got_h = 0, got_v = 0
    cdef int n = <int>one_body.shape[0]
    cdef Py_ssize_t expected_2d = <Py_ssize_t>n * n * 8
    cdef Py_ssize_t expected_4d = <Py_ssize_t>n * n * n * n * 8
    cdef const double *p_ov
    cdef const double *p_h
    cdef const double *p_v
    cdef int64_t flops = 0
    cdef double e_tot
    try:
        PyObject_GetBuffer(overlap, &b_ov, PyBUF_ANY_CONTIGUOUS)
        got_ov = 1
        PyObject_GetBuffer(one_body, &b_h, PyBUF_SIMPLE)
        got_h = 1
        PyObject_GetBuffer(two_body, &b_v, PyBUF_SIMPLE)
        got_v = 1
        if b_ov.len != expected_2d or b_h.len != expected_2d or b_v.len != expected_4d:
            raise ValueError("Input array byte length mismatch")
        p_ov = <const double*>b_ov.buf
        p_h = <const double*>b_h.buf
        p_v = <const double*>b_v.buf
        with nogil:
            e_tot = ifci_solve_core(_API, n, ne, p_ov, p_h, p_v, flops, NULL)
    finally:
        if got_v:
            PyBuffer_Release(&b_v)
        if got_h:
            PyBuffer_Release(&b_h)
        if got_ov:
            PyBuffer_Release(&b_ov)
    if isnan(e_tot):
        raise ArithmeticError("Non-positive HOMO-LUMO gap")
    return e_tot, int(flops)


def solve_ifci_profile(object overlap, object one_body, object two_body, int ne):
    cdef Py_buffer b_ov, b_h, b_v
    cdef bint got_ov = 0, got_h = 0, got_v = 0
    cdef int n = <int>one_body.shape[0]
    cdef Py_ssize_t expected_2d = <Py_ssize_t>n * n * 8
    cdef Py_ssize_t expected_4d = <Py_ssize_t>n * n * n * n * 8
    cdef const double *p_ov
    cdef const double *p_h
    cdef const double *p_v
    cdef int64_t flops = 0
    cdef double stage_ms[32]
    cdef int i
    for i in range(32):
        stage_ms[i] = 0.0
    cdef double e_tot
    try:
        PyObject_GetBuffer(overlap, &b_ov, PyBUF_ANY_CONTIGUOUS)
        got_ov = 1
        PyObject_GetBuffer(one_body, &b_h, PyBUF_SIMPLE)
        got_h = 1
        PyObject_GetBuffer(two_body, &b_v, PyBUF_SIMPLE)
        got_v = 1
        if b_ov.len != expected_2d or b_h.len != expected_2d or b_v.len != expected_4d:
            raise ValueError("Input array byte length mismatch")
        p_ov = <const double*>b_ov.buf
        p_h = <const double*>b_h.buf
        p_v = <const double*>b_v.buf
        with nogil:
            e_tot = ifci_solve_core(_API, n, ne, p_ov, p_h, p_v, flops, stage_ms)
    finally:
        if got_v:
            PyBuffer_Release(&b_v)
        if got_h:
            PyBuffer_Release(&b_h)
        if got_ov:
            PyBuffer_Release(&b_ov)
    if isnan(e_tot):
        raise ArithmeticError("Non-positive HOMO-LUMO gap")
    return e_tot, int(flops), [stage_ms[i] for i in range(32)]
