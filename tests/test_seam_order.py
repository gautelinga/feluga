"""dolfin's periodic dofmap pairs the dofs inside a face edge by the edge's vertex order: where an
edge and its image order their ends oppositely, a P3 field is paired swapped along it. Meshes whose
faces number their vertices in different orders -- a rectangle periodic along x whose right edge
counts down where the left counts up, and a cube periodic on all axes with its vertex rows
shuffled -- read as they are and through read_mesh_file (which numbers the face vertices in one
order), on one rank and three: as read, a periodic field interpolated into periodic P3 differs
from its interpolation without the constraint and the pairing check refuses the space; through
read_mesh_file the two are one function to round-off and the check passes. P2 pairs right either
way. A checkpoint written on the mesh as read reads back on it and is refused on the renumbered
mesh (feluga.tables.read_values: its face cells hand a dof different values). DOLFINx numbers the
faces as dolfin does, so either backend reads the other's checkpoints, on both numberings.

    python3 -m pytest tests/test_seam_order.py [-m mpi]
"""
import json
import os
import sys

import numpy as np
import pytest

from tests import support

HERE = os.path.dirname(os.path.abspath(__file__))
h5py = pytest.importorskip("h5py")
pytest.importorskip("dolfin")


def _write(path, x, cells, celltype):
    with h5py.File(path, "w") as h:
        h["mesh/coordinates"] = x
        t = h.create_dataset("mesh/topology", data=cells.astype(np.int64))
        t.attrs["celltype"] = np.bytes_(celltype)
        t.attrs["partition"] = np.zeros(1, np.uint64)
        h["mesh/cell_indices"] = np.arange(len(cells), dtype=np.int64)


def _rectangle(folder, nx=12, ny=6):
    """[0, 2] x [0, 1], right triangles; the vertex rows renumbered so that the x = 2 column
    counts down in y where the x = 0 column counts up."""
    g = np.stack(np.meshgrid(np.linspace(0, 2, nx + 1), np.linspace(0, 1, ny + 1),
                             indexing="ij"), -1).reshape(-1, 2)
    idx = np.arange(len(g)).reshape(nx + 1, ny + 1)
    cells = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i, j + 1], idx[i + 1, j + 1]
            cells += [(a, b, d), (a, c, d)]
    order = np.arange(len(g))
    order[idx[nx]] = idx[nx][::-1]          # the right column's rows reversed
    new = np.argsort(order)
    path = os.path.join(folder, "rectangle.h5")
    _write(path, g[order], new[np.asarray(cells)], "triangle")
    return path


def _cube(folder, n=3):
    """A Kuhn-split n^3 cube on [0, 1]^3, its vertex rows shuffled."""
    g = np.stack(np.meshgrid(*[np.linspace(0, 1, n + 1)] * 3, indexing="ij"),
                 axis=-1).reshape(-1, 3)
    idx = np.arange(len(g)).reshape([n + 1] * 3)
    cells = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                v = idx[i:i + 2, j:j + 2, k:k + 2].ravel()
                for t in ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7),
                          (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)):
                    cells.append(v[list(t)])
    perm = np.random.default_rng(3).permutation(len(g))
    path = os.path.join(folder, "cube.h5")
    _write(path, g[perm], np.argsort(perm)[np.asarray(cells)], "tetrahedron")
    return path


@pytest.mark.parametrize("ranks", [1, pytest.param(3, marks=pytest.mark.mpi)])
@pytest.mark.parametrize("mesh", ["rectangle", "cube"])
def test_face_vertices_in_one_order_pair_p3_right(tmp_path, mesh, ranks):
    path, axes = ((_rectangle(str(tmp_path)), "10") if mesh == "rectangle"
                  else (_cube(str(tmp_path)), "111"))
    proc = support.run([sys.executable, os.path.join(HERE, "seam_order_worker.py"), path, axes],
                       ranks, timeout=600)
    got = {(r["read"], r["degree"]): r for r in
           (json.loads(line[7:]) for line in proc.stdout.splitlines()
            if line.startswith("RESULT "))}
    assert len(got) == 5, proc.stdout + proc.stderr
    ck = got[("checkpoint", 2)]
    assert ck["err"] < 1e-14 and ck["refused"]
    raw, fixed = got[("as read", 3)], got[("read_mesh_file", 3)]
    assert raw["refused"] and raw["diff"] > 1e-2
    assert not fixed["refused"] and fixed["diff"] < 1e-12
    for read in ("as read", "read_mesh_file"):
        assert not got[(read, 2)]["refused"] and got[(read, 2)]["diff"] < 1e-12


@pytest.mark.dolfinx
@pytest.mark.parametrize("ranks", [1, pytest.param(3, marks=pytest.mark.mpi)])
@pytest.mark.parametrize("mesh", ["rectangle", "cube"])
def test_backends_read_each_others_checkpoints(tmp_path, mesh, ranks):
    """Read on the numbering they were written on (renumbered or the file's), and refused on
    the other; written on one rank and read on `ranks`, and the other way round."""
    pytest.importorskip("dolfinx")
    path, axes = ((_rectangle(str(tmp_path)), "10") if mesh == "rectangle"
                  else (_cube(str(tmp_path)), "111"))

    def worker(name, job, n):
        return support.run([sys.executable, os.path.join(HERE, "seam_backends_worker.py"), name,
                            job, path, axes], n, timeout=600).stdout
    for writer, reader, n in (("dolfin", "dolfinx", 1), ("dolfinx", "dolfin", ranks)):
        worker(writer, "write", n)
        out = worker(reader, writer, ranks + 1 - n)
        got = json.loads(next(k for k in out.splitlines() if k.startswith("RESULT "))[7:])
        assert got["True, False"] == got["False, True"] == "refused", (writer, got)
        assert max(got["True, True"], got["False, False"]) < 1e-12, (writer, got)


def test_discontinuous_and_real_components_are_not_paired():
    """Their dofs belong to a cell, or to none: a face has nothing to pair."""
    df = pytest.importorskip("dolfin")
    from feluga.backend.dolfin import check_periodic_pairing
    from feluga.periodic import periodic_box
    box = periodic_box((1, 1), periodic=(True, False))
    dg, real = (df.FiniteElement(*e) for e in (("DG", df.triangle, 3), ("R", df.triangle, 0)))
    p3 = df.FiniteElement("CG", df.triangle, 3)
    mesh = df.UnitSquareMesh(4, 4)              # its face edges pair right
    check_periodic_pairing(box, [df.FunctionSpace(mesh, e, constrained_domain=box)
                                 for e in (dg, df.MixedElement([p3, real]))])
