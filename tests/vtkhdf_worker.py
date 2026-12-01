"""Worker for tests/test_vtkhdf.py: VTKHDF series of degree >= 3 written and read on both
backends, through the backends' TimeSeriesFile and read_series_step.

    [mpirun -n k] python3 tests/vtkhdf_worker.py write-dolfin DIR
    [mpirun -n k] python3 tests/vtkhdf_worker.py write-dolfinx DIR
    [mpirun -n k] python3 tests/vtkhdf_worker.py read-dolfin DIR out.json
    [mpirun -n k] python3 tests/vtkhdf_worker.py read-dolfinx DIR out.json

Fields (two steps, the second scaled by 2), each a file `<backend>_<name>.vtkhdf`:
  ps3  periodic P3 scalar (in x), a non-polynomial periodic function -- read back by the
       backend that wrote it, into the space it was written from
  s3   P3 scalar, v3 P3 vector, s4 P4 scalar: cubic polynomials, which every degree >= 3
       interpolant holds exactly, so either backend reads either's file to round-off
  t3   P3 scalar on tetrahedra (a periodic one on dolfin), dolfin's own read-back
DOLFINx writes from its default (GLL-warped) spaces; it also reads into an equispaced one.
"""
import json
import os
import sys

import numpy as np

LX, LY, NX, NY = 1.0, 2.0, 5, 7
TIMES = (0.0, 0.5)
POLY = {"s3": (3, False), "v3": (3, True), "s4": (4, False)}


def f(x, y):
    return x**3 - 2 * x * y**2 + 0.5 * y**3 + x * y


def g(x, y):
    return x**2 * y - y**3 / 3 + x


def p(x, y):
    return np.sin(2 * np.pi * x / LX) * y**2 + np.cos(2 * np.pi * x / LX)


F_CPP = "x[0]*x[0]*x[0] - 2*x[0]*x[1]*x[1] + 0.5*x[1]*x[1]*x[1] + x[0]*x[1]"
G_CPP = "x[0]*x[0]*x[1] - x[1]*x[1]*x[1]/3 + x[0]"
P_CPP = "sin(2*pi*x[0]/LX)*x[1]*x[1] + cos(2*pi*x[0]/LX)"
T_CPP = "sin(2*pi*x[0])*x[1]*x[2] + x[1]*x[1]*x[2] + cos(2*pi*x[0])*x[2]*x[2]*x[2]"


def _dolfin_spaces():
    import dolfin as df
    from feluga.periodic import periodic_box_from_bounds
    mesh = df.RectangleMesh(df.Point(0, 0), df.Point(LX, LY), NX, NY, "crossed")
    cube = df.BoxMesh(df.Point(0, 0, 0), df.Point(1, 1, 1), 3, 3, 3)
    out = {"ps3": (df.FunctionSpace(mesh, "CG", 3, constrained_domain=periodic_box_from_bounds(
        {0: (0.0, LX)})), df.Expression(P_CPP, LX=LX, degree=5))}
    for name, (k, vector) in POLY.items():
        V = df.VectorFunctionSpace(mesh, "CG", k) if vector else df.FunctionSpace(mesh, "CG", k)
        out[name] = (V, df.Expression((F_CPP, G_CPP) if vector else F_CPP, degree=k))
    out["t3"] = (df.FunctionSpace(cube, "CG", 3, constrained_domain=periodic_box_from_bounds(
        {0: (0.0, 1.0)})), df.Expression(T_CPP, degree=5))
    return out


def write_dolfin(folder):
    import dolfin as df
    from feluga.backend.dolfin import TimeSeriesFile
    paths = {}
    for name, (V, expr) in _dolfin_spaces().items():
        u = df.interpolate(expr, V)
        w = u.copy(deepcopy=True)
        w.rename(name, name)
        out = TimeSeriesFile(df.MPI.comm_world, os.path.join(folder, "d_" + name + ".xdmf"))
        for k, t in enumerate(TIMES):
            w.vector()[:] = (1 + k) * u.vector()
            out.write(w, t)
        out.close()
        paths[name] = os.path.basename(out.path)
    if df.MPI.rank(df.MPI.comm_world) == 0:
        with open(os.path.join(folder, "d_paths.json"), "w") as fh:
            json.dump(paths, fh)


def _dolfinx_mesh():
    from dolfinx import mesh as dmesh
    from mpi4py import MPI
    return dmesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [LX, LY]], [NX, NY],
                                  dmesh.CellType.triangle, diagonal=dmesh.DiagonalType.crossed)


def _poly(vector, scale=1.0):
    if vector:
        return lambda X: scale * np.vstack([f(X[0], X[1]), g(X[0], X[1])])
    return lambda X: scale * f(X[0], X[1])


def write_dolfinx(folder):
    from dolfinx import fem
    from mpi4py import MPI
    from feluga.backend.dolfinx import TimeSeriesFile
    msh = _dolfinx_mesh()
    paths = {}
    for name, (k, vector) in POLY.items():
        V = fem.functionspace(msh, ("Lagrange", k, (2,)) if vector else ("Lagrange", k))
        u = fem.Function(V, name=name)
        out = TimeSeriesFile(MPI.COMM_WORLD, os.path.join(folder, "x_" + name + ".xdmf"))
        for s, t in enumerate(TIMES):
            u.interpolate(_poly(vector, 1 + s))
            out.write(u, t)
        out.close()
        paths[name] = os.path.basename(out.path)
    if MPI.COMM_WORLD.rank == 0:
        with open(os.path.join(folder, "x_paths.json"), "w") as fh:
            json.dump(paths, fh)


def read_dolfin(folder, out):
    import dolfin as df
    from feluga.backend.dolfin import read_series_step
    res = {}
    spaces = _dolfin_spaces()
    for prefix, names in (("d_", list(spaces)), ("x_", list(POLY))):
        if not os.path.exists(os.path.join(folder, prefix + "paths.json")):
            continue                    # that backend wrote nothing here
        paths = json.load(open(os.path.join(folder, prefix + "paths.json")))
        for name in names:
            V, expr = spaces[name]
            ref = df.interpolate(expr, V)
            errs = []
            for k in range(len(TIMES)):
                back = df.Function(V)
                read_series_step(os.path.join(folder, paths[name]), name, k, back)
                errs.append(float(np.max(np.abs(back.vector().get_local()
                                                - (1 + k) * ref.vector().get_local()),
                                         initial=0.0)))
            res[prefix + name] = df.MPI.max(df.MPI.comm_world, max(errs))
            res[prefix + name + "_path"] = paths[name]
    if df.MPI.rank(df.MPI.comm_world) == 0:
        with open(out, "w") as fh:
            json.dump(res, fh)


def read_dolfinx(folder, out):
    import basix
    import basix.ufl
    from dolfinx import fem
    from mpi4py import MPI
    from feluga.dolfinx.vtkhdf import read_dolfinx as read
    comm = MPI.COMM_WORLD
    msh = _dolfinx_mesh()
    res = {}
    for prefix in ("d_", "x_"):
        if not os.path.exists(os.path.join(folder, prefix + "paths.json")):
            continue                    # that backend wrote nothing here
        paths = json.load(open(os.path.join(folder, prefix + "paths.json")))
        for name, (k, vector) in POLY.items():
            for variant in ("default", "equispaced"):
                if variant == "default":
                    V = fem.functionspace(msh, ("Lagrange", k, (2,)) if vector
                                          else ("Lagrange", k))
                else:
                    kw = dict(lagrange_variant=basix.LagrangeVariant.equispaced)
                    if vector:
                        kw["shape"] = (2,)
                    V = fem.functionspace(msh, basix.ufl.element("Lagrange", msh.basix_cell(),
                                                                 k, **kw))
                errs = []
                for s in range(len(TIMES)):
                    back, ref = fem.Function(V), fem.Function(V)
                    read(os.path.join(folder, paths[name]), name, s, back)
                    ref.interpolate(_poly(vector, 1 + s))
                    d = np.abs(back.x.array - ref.x.array)
                    errs.append(comm.allreduce(float(d.max()) if d.size else 0.0, op=MPI.MAX))
                res["{}{}_{}".format(prefix, name, variant)] = max(errs)
    if comm.rank == 0:
        with open(out, "w") as fh:
            json.dump(res, fh)


if __name__ == "__main__":
    mode, folder = sys.argv[1], sys.argv[2]
    if mode == "write-dolfin":
        write_dolfin(folder)
    elif mode == "write-dolfinx":
        write_dolfinx(folder)
    elif mode == "read-dolfin":
        read_dolfin(folder, sys.argv[3])
    elif mode == "read-dolfinx":
        read_dolfinx(folder, sys.argv[3])
    else:
        raise SystemExit("unknown mode " + mode)
