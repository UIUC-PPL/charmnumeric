#!/usr/bin/env python
"""Tests for vec @ mat (a transposed MATMUL, no transposed copy) and row-stepped matvec views.

R rows is above the CPU minimum 1-D tile, so at +p4 and +p16 both the vector and the matrix
rows span several chares, with tiles that differ and ragged last tiles.
Env: CNUM_HOST, CNUM_PORT, CNUM_ODF, or CNUM_SIM=1.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import charmnumeric as cnp  # noqa: E402
from _ops_common import Checker, connect  # noqa: E402

_RNG = np.random.default_rng(11)
R, C = 600001, 8


def host(shape, dtype="float64"):
    dtype = np.dtype(dtype)
    if dtype.kind in "iu":
        return _RNG.integers(-5, 6, size=shape).astype(dtype)
    if dtype.kind == "c":
        return (_RNG.uniform(-1, 1, size=shape) + 1j * _RNG.uniform(-1, 1, size=shape)).astype(dtype)
    return _RNG.uniform(-1.0, 1.0, size=shape).astype(dtype)


def tol(dtype, k):
    dtype = np.dtype(dtype)
    if dtype.kind in "iu":
        return 0.0, 0.0
    eps = 1e-4 if dtype in (np.float32, np.complex64) else 1e-13
    return eps * 10, eps * 10 * max(1.0, np.sqrt(k))


def main():
    iface = connect()
    chk = Checker("test_vecmat", iface)

    def same(label, got, want, k):
        rt, at = tol(np.asarray(want).dtype, k)
        chk.check(label, got, want, rtol=rt, atol=at)

    hm, hu, hx = host((R, C)), host(R), host(C)
    M, u, x = cnp.array(hm), cnp.array(hu), cnp.array(hx)

    print("vecmat dtypes")
    same("u @ M", u @ M, hu @ hm, R)
    same("u.dot(M)", u.dot(M), hu @ hm, R)
    for dv, dm in (("float32", "float32"), ("float32", "float64"), ("float64", "float32"),
                   ("int64", "int64"), ("int32", "int64"), ("int64", "float64"),
                   ("complex128", "complex128"), ("float64", "complex128")):
        hv2, hm2 = host(R, dv), host((R, C), dm)
        same(f"u {dv} @ M {dm}", cnp.array(hv2) @ cnp.array(hm2), hv2 @ hm2, R)

    print("vecmat shapes")
    for shape in ((37, 5), (1, 300001), (300001, 1), (R, 1), (1, 1)):
        hm2, hv2 = host(shape), host(shape[0])
        same(f"u @ {shape}", cnp.array(hv2) @ cnp.array(hm2), hv2 @ hm2, shape[0])

    print("vecmat views")
    same("u[5:-3] @ M[5:-3, 1:7]", u[5:R - 3] @ M[5:R - 3, 1:7], hu[5:R - 3] @ hm[5:R - 3, 1:7], R)
    hb = host(3 * R + 10)
    b = cnp.array(hb)
    same("b[7::3][:R] @ M", b[7:7 + 3 * R:3] @ M, hb[7:7 + 3 * R:3] @ hm, R)
    same("b[1:2R+1:2] @ M", b[1:2 * R + 1:2] @ M, hb[1:2 * R + 1:2] @ hm, R)
    same("u[::3] @ M[::3]", u[::3] @ M[::3], hu[::3] @ hm[::3], R // 3)
    same("u[:40] @ M[:40, ::2]", u[:40] @ M[:40, ::2], hu[:40] @ hm[:40, ::2], 40)
    same("u[::-1] @ M", u[::-1] @ M, hu[::-1] @ hm, R)
    same("u @ M[::-1]", u @ M[::-1], hu @ hm[::-1], R)
    same("u @ M[:, ::-1]", u @ M[:, ::-1], hu @ hm[:, ::-1], R)

    print("row-stepped matvec")
    for sl in (slice(None, None, 3), slice(5, None, 7), slice(2, None, 70001),
               slice(R - 10, None, 4), slice(1, R - 1, 2), slice(None, None, -1),
               slice(None, None, -2), slice(R - 1, 3, -5)):
        same(f"M[{sl.start}:{sl.stop}:{sl.step}] @ x", M[sl] @ x, hm[sl] @ hx, C)
    same("M[::3, 1:7] @ x[1:7]", M[::3, 1:7] @ x[1:7], hm[::3, 1:7] @ hx[1:7], 6)
    same("M[::5] @ x[::-1]", M[::5] @ x[::-1], hm[::5] @ hx[::-1], C)
    hs = host((2000, 900))
    S = cnp.array(hs)
    hv = host(900)
    same("(2000, 900)[::3] @ v", S[::3] @ cnp.array(hv), hs[::3] @ hv, 900)
    same("(2000, 900)[7::1100] @ v", S[7::1100] @ cnp.array(hv), hs[7::1100] @ hv, 900)

    print("write between uses")
    hm3 = hm.copy()
    M3 = cnp.array(hm3)
    r1, q1 = u @ M3, M3[::4] @ x
    M3[5:9, :] = 2.0
    r2, q2 = u @ M3, M3[::4] @ x
    hm3w = hm3.copy()
    hm3w[5:9, :] = 2.0
    same("u @ M before write", r1, hu @ hm3, R)
    same("M[::4] @ x before write", q1, hm3[::4] @ hx, C)
    same("u @ M after write", r2, hu @ hm3w, R)
    same("M[::4] @ x after write", q2, hm3w[::4] @ hx, C)

    print("linreg-like steps")
    hw, ht = np.zeros(C), host(R)
    w, t = cnp.array(hw), cnp.array(ht)
    for _ in range(4):
        e, he = M.dot(w) - t, hm @ hw - ht
        w, hw = w - 1e-7 * e.dot(M), hw - 1e-7 * (he @ hm)
    chk.check("4 steps", w, hw, rtol=1e-10, atol=1e-12)

    print("errors")
    chk.raises("u[:-1] @ M", ValueError, lambda: u[:R - 1] @ M)
    chk.raises("u[::2] @ M[::3]", ValueError, lambda: u[::2] @ M[::3])
    chk.raises("M @ u", ValueError, lambda: M @ u)
    chk.finish()


if __name__ == "__main__":
    main()
