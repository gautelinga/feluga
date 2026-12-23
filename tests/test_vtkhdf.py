"""feluga.vtkhdf: Lagrange fields of degree >= 3 as VTKHDF series.

VTK's node order (`lagrange_lattice`) against VTK's own; `cell_order` on shuffled cells;
dolfin's series of a periodic P3 scalar, P3 and P4 polynomial fields and a periodic P3
field on tetrahedra, written through the backend's TimeSeriesFile on one rank and on
three and read back through read_series_step exactly; DOLFINx's (from its default
GLL-warped spaces) read by both backends and dolfin's by DOLFINx, into warped and
equispaced spaces, to round-off; ParaView's reader (VTK's vtkHDFReader) interpolating
both backends' files to the exact cubic between the nodes; a P2 field still XDMF.

    python3 -m pytest tests/test_vtkhdf.py -m ""
"""
import json
import os
import sys

import numpy as np
import pytest

from feluga.vtkhdf import cell_order, lagrange_lattice, n_nodes
from tests import support

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "vtkhdf_worker.py")


def _vtk_lattice(tdim, k):
    from vtkmodules.vtkCommonDataModel import vtkLagrangeTetra, vtkLagrangeTriangle
    n = n_nodes(tdim, k)
    c = (vtkLagrangeTriangle if tdim == 2 else vtkLagrangeTetra)()
    c.GetPointIds().SetNumberOfIds(n)
    c.GetPoints().SetNumberOfPoints(n)
    c.Initialize()
    pc = np.array([c.GetParametricCoords()[i] for i in range(3 * n)]).reshape(n, 3)
    return np.rint(pc[:, :tdim] * k).astype(np.int64)


@pytest.mark.parametrize("tdim", [2, 3])
def test_lattice_is_vtks(tdim):
    pytest.importorskip("vtkmodules.vtkCommonDataModel")
    for k in range(1, 8):
        assert (lagrange_lattice(tdim, k) == _vtk_lattice(tdim, k)).all(), (tdim, k)


@pytest.mark.parametrize("tdim,k", [(2, 3), (2, 5), (3, 3), (3, 4)])
def test_cell_order_finds_shuffled_dofs(tdim, k):
    rng = np.random.default_rng(1)
    cells = 50
    v = rng.random((cells, tdim + 1, tdim))
    ref = lagrange_lattice(tdim, k) / k
    nodes = v[:, :1] + np.einsum("jt,ctg->cjg", ref, v[:, 1:] - v[:, :1])
    shuffle = np.array([rng.permutation(len(ref)) for _ in range(cells)])
    dofs = np.take_along_axis(nodes, shuffle[..., None], 1)        # dof i at node shuffle[i]
    order = cell_order(v, dofs, k)
    assert np.allclose(np.take_along_axis(dofs, order[..., None], 1), nodes)
    with pytest.raises(ValueError, match="not the nodes"):
        cell_order(v, dofs + 0.01, k)


def test_series_grows_by_its_values(tmp_path):
    """A step adds its values to the file and rewrites nothing: the bytes a step costs
    stay the same however many steps came before, and each step reads back."""
    import h5py
    from feluga.vtkhdf import Layout, VTKHDFFile, read_nodes, steps
    rng = np.random.default_rng(2)
    nn, nc, k = 1000, 50, 3
    L = Layout(None, np.arange(nn), rng.random((nn, 2)),
               rng.integers(0, nn, (nc, n_nodes(2, k))), nn, nc, 2, k)
    path = str(tmp_path / "g.vtkhdf")
    f = VTKHDFFile(None, path)
    sizes, sent = [], []
    for s in range(400):
        u, p = rng.random((nn, 2)), rng.random(nn)
        sent.append((u, p))
        f.write_step(L, {"u": u, "p": p}, 0.5 * s)
        if s + 1 in (100, 200, 400):
            f._h5.flush()
            sizes.append(os.path.getsize(path))
    f.close()
    first, second = sizes[1] - sizes[0], (sizes[2] - sizes[1]) / 2
    assert second < 1.1 * first, sizes
    assert steps(path) == [0.5 * s for s in range(400)]
    for s in (0, 137, 399):
        got = read_nodes(path, "u", s, L.coords, None)
        assert np.array_equal(got[:, :2], sent[s][0]) and not got[:, 2].any()
        assert np.array_equal(read_nodes(path, "p", s, L.coords, None).reshape(-1), sent[s][1])
    with h5py.File(path, "r") as h5:
        assert list(h5) == ["VTKHDF"]
        assert h5["VTKHDF/PointData/p"].ndim == 1


def test_vtk_reads_steps_across_chunks(tmp_path, monkeypatch):
    """Steps of several chunks each, so zero rows lie between one step's values and the
    next's: VTK's reader (vtkHDFReader) gives each step's values as written."""
    pytest.importorskip("vtkmodules.vtkIOHDF")
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOHDF import vtkHDFReader
    from feluga import compress
    from feluga.vtkhdf import Layout, VTKHDFFile
    monkeypatch.setattr(compress, "CHUNK", 96)          # 32 rows of a vector, 96 of a scalar
    rng = np.random.default_rng(3)
    nn, nc, k = 250, 20, 3
    L = Layout(None, np.arange(nn), rng.random((nn, 2)),
               rng.integers(0, nn, (nc, n_nodes(2, k))), nn, nc, 2, k)
    path = str(tmp_path / "c.vtkhdf")
    f = VTKHDFFile(None, path)
    sent = [(rng.random((nn, 2)), rng.random(nn)) for _ in range(3)]
    for s, (u, p) in enumerate(sent):
        f.write_step(L, {"u": u, "p": p}, float(s))
    f.close()
    import h5py
    with h5py.File(path, "r") as h5:            # the gaps are there
        assert list(h5["VTKHDF/Steps/PointDataOffsets/u"][()]) == [0, 256, 512]
        assert list(h5["VTKHDF/Steps/PointDataOffsets/p"][()]) == [0, 288, 576]
    r = vtkHDFReader()
    r.SetFileName(path)
    r.UpdateInformation()
    assert r.GetNumberOfSteps() == 3
    for s, (u, p) in enumerate(sent):
        r.SetStep(s)
        r.Update()
        pd = r.GetOutput().GetPointData()
        got_u, got_p = vtk_to_numpy(pd.GetArray("u")), vtk_to_numpy(pd.GetArray("p"))
        assert np.array_equal(got_u[:, :2], u) and not got_u[:, 2].any(), s
        assert np.array_equal(got_p, p), s


def _run(mode, folder, ranks, out=None):
    support.run([sys.executable, WORKER, mode, str(folder)] + ([str(out)] if out else []),
                ranks)
    return json.loads(out.read_text()) if out else None


def _dolfin(folder, ranks):
    pytest.importorskip("dolfin")
    _run("write-dolfin", folder, ranks)
    res = _run("read-dolfin", folder, 1, folder / "dolfin.json")
    for name in ("ps3", "s3", "v3", "s4", "t3"):
        assert res["d_" + name] < 1e-12, (name, res["d_" + name])
        assert res["d_" + name + "_path"] == "d_" + name + ".vtkhdf"
    return res


@pytest.mark.dolfin
def test_dolfin_series(tmp_path):
    _dolfin(tmp_path, 1)


@pytest.mark.dolfin
@pytest.mark.mpi
def test_dolfin_series_three_ranks(tmp_path):
    _dolfin(tmp_path, 3)
    res = _run("read-dolfin", tmp_path, 2, tmp_path / "dolfin2.json")
    assert max(res["d_" + n] for n in ("ps3", "s3", "v3", "s4", "t3")) < 1e-12, res
    _small_values_agree(tmp_path / "d_v3.vtkhdf", "v3")


def _small_values_agree(path, name):
    """The values every rank agrees on (counts, Steps), written by rank zero alone, match
    the datasets the ranks wrote together."""
    import h5py
    from tests.vtkhdf_worker import TIMES
    with h5py.File(path, "r") as h5:
        g = h5["VTKHDF"]
        n = len(g["Points"])
        assert list(g["NumberOfPoints"][:]) == [n]
        assert list(g["NumberOfCells"][:]) == [len(g["Types"])]
        assert list(g["NumberOfConnectivityIds"][:]) == [len(g["Connectivity"])]
        s = g["Steps"]
        assert s.attrs["NSteps"] == len(TIMES)
        assert list(s["Values"][:]) == list(TIMES)
        assert list(s["NumberOfParts"][:]) == [1] * len(TIMES)
        assert list(s["PointDataOffsets/" + name][:]) == [k * n for k in range(len(TIMES))]
        assert len(g["PointData/" + name]) == n * len(TIMES)


@pytest.mark.dolfin
@pytest.mark.dolfinx
@pytest.mark.mpi
@pytest.mark.parametrize("ranks", [1, 3])
def test_both_backends_read_both(tmp_path, ranks):
    pytest.importorskip("dolfin")
    pytest.importorskip("dolfinx")
    _run("write-dolfinx", tmp_path, ranks)
    _run("write-dolfin", tmp_path, 1)
    res = _run("read-dolfin", tmp_path, 1, tmp_path / "dolfin.json")
    for name in ("s3", "v3", "s4"):
        assert res["x_" + name] < 1e-12, (name, res["x_" + name])
        assert res["x_" + name + "_path"] == "x_" + name + ".vtkhdf"
    res = _run("read-dolfinx", tmp_path, ranks, tmp_path / "dolfinx.json")
    assert max(res.values()) < 1e-12, res
    assert len(res) == 12, res          # 2 writers x 3 fields x 2 variants


def _vtk_at(path, name, points):
    """VTK's interpolation of field `name` at each step and point (vtkHDFReader)."""
    from vtkmodules.vtkCommonCore import mutable
    from vtkmodules.vtkIOHDF import vtkHDFReader
    r = vtkHDFReader()
    r.SetFileName(str(path))
    r.UpdateInformation()
    out = []
    for step in range(r.GetNumberOfSteps()):
        r.SetStep(step)
        r.Update()
        grid = r.GetOutput()
        a = grid.GetPointData().GetArray(name)
        vals = []
        for x, y in points:
            cid = grid.FindCell((x, y, 0.0), None, -1, 1e-10, mutable(0), [0.0] * 3,
                                [0.0] * 64)
            c = grid.GetCell(cid)
            w = [0.0] * c.GetNumberOfPoints()
            c.EvaluatePosition((x, y, 0.0), [0.0] * 3, mutable(0), [0.0] * 3, mutable(0.0), w)
            vals.append([sum(w[i] * a.GetComponent(c.GetPointId(i), j)
                             for i in range(len(w))) for j in range(a.GetNumberOfComponents())])
        out.append(np.array(vals))
    return out


@pytest.mark.dolfin
@pytest.mark.dolfinx
@pytest.mark.mpi
def test_paraview_reads_the_polynomial(tmp_path):
    """VTK's Lagrange cells reproduce the cubic between the nodes, in both backends'
    files: the nodes are in VTK's order and carry the field's values."""
    pytest.importorskip("vtkmodules.vtkIOHDF")
    pytest.importorskip("dolfin")
    pytest.importorskip("dolfinx")
    sys.path.insert(0, HERE)
    import vtkhdf_worker as w
    _run("write-dolfin", tmp_path, 1)
    _run("write-dolfinx", tmp_path, 3)
    pts = np.random.default_rng(7).random((60, 2)) * [w.LX, w.LY]
    exact = np.column_stack((w.f(pts[:, 0], pts[:, 1]), w.g(pts[:, 0], pts[:, 1])))
    for prefix in ("d_", "x_"):
        for name, comps in (("s3", 1), ("v3", 2), ("s4", 1)):
            got = _vtk_at(tmp_path / (prefix + name + ".vtkhdf"), name, pts)
            assert len(got) == 2
            for s, vals in enumerate(got):
                assert np.abs(vals[:, :comps] - (1 + s) * exact[:, :comps]).max() < 1e-12, \
                    (prefix, name, s)


@pytest.mark.dolfin
def test_p2_stays_xdmf(tmp_path):
    df = pytest.importorskip("dolfin")
    from feluga.backend.dolfin import TimeSeriesFile
    mesh = df.UnitSquareMesh(2, 2)
    u = df.Function(df.FunctionSpace(mesh, "CG", 2), name="u")
    out = TimeSeriesFile(mesh.mpi_comm(), str(tmp_path / "u.xdmf"))
    out.write(u, 0.0)
    out.close()
    assert out.path.endswith("u.xdmf") and os.path.exists(tmp_path / "u.xdmf")
    assert not os.path.exists(tmp_path / "u.vtkhdf")


@pytest.mark.mpi
def test_a_file_that_cannot_be_opened_ends_the_job(tmp_path):
    """Without MPI-IO rank zero alone opens the file, and the other ranks wait for it."""
    pytest.importorskip("mpi4py")
    code = ("from mpi4py import MPI; from feluga.vtkhdf import VTKHDFFile; "
            "VTKHDFFile(MPI.COMM_WORLD, {!r})._file(); MPI.COMM_WORLD.Barrier()")
    proc = support.run([sys.executable, "-c", code.format(str(tmp_path / "none" / "u.vtkhdf"))],
                       2, env={"H5PY_NEVER_USE_MPI": "1"}, timeout=60, check=False)
    assert proc.returncode and "aborting the job" in proc.stderr, proc.stderr
