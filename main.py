import ctypes
import os
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="CertMath C99/OpenMP Certified Numerical API",
    description="High-performance certified polynomial root-finder & linear system solver with IEEE-754 interval error bounds. Author: Mohamed Ghali (ORCID: 0009-0006-3364-5341).",
    version="1.0.0",
)

lib_mbc = ctypes.CDLL(os.path.abspath("libmbc.so"))
lib_mbc.solve_aberth_c99.argtypes = [
    ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.c_int, ctypes.c_double,
]
lib_mbc.solve_aberth_c99.restype = ctypes.c_int

lib_mbc.certify_root_disks.argtypes = [
    ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
lib_mbc.certify_root_disks.restype = ctypes.c_int

class Interval(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_double), ("hi", ctypes.c_double)]

lib_lin = ctypes.CDLL(os.path.abspath("liblinear.so"))
lib_lin.solve_and_certify_linear.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(Interval),
]
lib_lin.solve_and_certify_linear.restype = ctypes.c_int

class PolyRequest(BaseModel):
    coefficients: List[float] = Field(..., min_length=2, max_length=256, example=[1.0, 0.0, -5.0, 0.0, 4.0])
    max_iter: int = Field(500, ge=10, le=5000)
    tol: float = Field(1e-14, gt=0.0, le=1e-4)

class LinearRequest(BaseModel):
    A: List[List[float]] = Field(..., min_length=1, max_length=128, example=[[4.0, 1.0], [1.0, 3.0]])
    b: List[float] = Field(..., min_length=1, max_length=128, example=[1.0, 2.0])

@app.get("/")
def health():
    return {"status": "online", "engine": "C99/OpenMP IEEE-754", "author": "Mohamed Ghali"}

@app.post("/certify/polynomial")
def certify_polynomial(req: PolyRequest):
    if abs(req.coefficients[0]) < 1e-300:
        raise HTTPException(status_code=400, detail="Leading coefficient must be non-zero.")
    deg = len(req.coefficients) - 1
    P_arr = (ctypes.c_double * (deg + 1))(*req.coefficients)
    z_re = (ctypes.c_double * deg)()
    z_im = (ctypes.c_double * deg)()
    radii = (ctypes.c_double * deg)()

    iters = lib_mbc.solve_aberth_c99(P_arr, deg, z_re, z_im, req.max_iter, req.tol)
    disjoint = lib_mbc.certify_root_disks(P_arr, deg, z_re, z_im, radii)

    return {
        "certified_disjoint": bool(disjoint == 1),
        "iterations": iters,
        "roots": [
            {"re": z_re[j], "im": z_im[j], "certified_radius": radii[j]}
            for j in range(deg)
        ],
    }

@app.post("/certify/linear")
def certify_linear(req: LinearRequest):
    n = len(req.b)
    if len(req.A) != n or any(len(row) != n for row in req.A):
        raise HTTPException(status_code=400, detail="Matrix A must be square (n x n) matching len(b).")
    flat_A = [val for row in req.A for val in row]
    A_arr = (ctypes.c_double * (n * n))(*flat_A)
    b_arr = (ctypes.c_double * n)(*req.b)
    x_cert = (Interval * n)()

    ok = lib_lin.solve_and_certify_linear(A_arr, b_arr, n, x_cert)
    return {
        "certified_unique_solution": bool(ok == 1),
        "x_intervals": [{"lo": x_cert[i].lo, "hi": x_cert[i].hi} for i in range(n)],
    }
