"""Worker for tests/test_garbage_dolfin.py: PETSc's live allocation (rank 0, run with
PETSC_OPTIONS=-malloc_debug) as objects that Python derives from a legacy-dolfin matrix
(its diagonal, a scaled copy of that, a copy of it) are made and dropped, then
collect_garbage is called; after set_default_mesh and before. Writes the growths in MB
as JSON.

    [mpirun -n k] python3 tests/garbage_dolfin_worker.py out.json
"""
import ctypes
import gc
import json
import sys

import dolfin
from petsc4py import PETSc

import feluga.backend.dolfin as B

_lib = ctypes.CDLL(PETSc.__file__)


def live():
    d = ctypes.c_double()
    _lib.PetscMallocGetCurrentUsage(ctypes.byref(d))
    return d.value / 2 ** 20


mesh = dolfin.UnitSquareMesh(64, 64)
V = dolfin.FunctionSpace(mesh, "CG", 2)
u, v = dolfin.TrialFunction(V), dolfin.TestFunction(V)
A = dolfin.as_backend_type(dolfin.assemble(u * v * dolfin.dx)).mat()


def dropped():
    """The growth after making and dropping five sets of derived objects and
    collect_garbage."""
    B.collect_garbage()
    gc.collect()
    base = live()
    for _ in range(5):
        m = A.getDiagonal()
        w = 2.0 * m
        C = A.copy()
        del m, w, C
    gc.collect()
    B.collect_garbage()
    return live() - base


res = {"before_set_default_mesh_mb": dropped()}
B.set_default_mesh(mesh)
res["after_set_default_mesh_mb"] = dropped()

if mesh.mpi_comm().rank == 0:
    with open(sys.argv[1], "w") as fh:
        json.dump(res, fh)
