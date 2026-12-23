"""Lagrange fields of degree 3 and up, as VTKHDF time series: VTK's own HDF5 format, which
ParaView reads with the field's true polynomial on every cell.

    with VTKHDFSeries(comm, "u.vtkhdf") as f:
        f.write(u, t)                        # a step: dolfin or DOLFINx Function, degree >= 3

XDMF stops at quadratic triangles and tetrahedra (`Triangle_6`, `Tetrahedron_10`), so the
P2 layout of `feluga.xdmf` has no cubic counterpart there. VTK has Lagrange triangles and
tetrahedra of any order (cell types 69 and 71), and VTKHDF stores them: here the nodes are
the field's degrees of freedom -- each dof of the plain (unconstrained) Lagrange space of
the field's degree is a node, at its own position, and a cell lists its dofs in VTK's
node order (`lagrange_lattice`). Reading back is then exact: each dof takes the value at
its node, found by position (`read_nodes`), as `feluga.xdmf` reads its P2 grids. A
periodic field is written on the whole mesh, both sides of the period, a slave node with
its master's value. ParaView shows the polynomial once "Nonlinear Subdivision Level" is
raised.

The file is `/VTKHDF`, an UnstructuredGrid (format version 2.2), written once a mesh:
`Points` (padded to three coordinates), `Connectivity`, `Offsets` and `Types`, each row
from the rank that owns it (`hdf5_rows.write_rows`, chunked and compressed, nothing
gathered), the nodes in the order of their global dof numbers. Each step's values are
appended to `/VTKHDF/PointData/<name>`, a growable dataset, written the same way; a step
starts on a chunk boundary (`hdf5_rows.write_rows`' `append`), so a few zero rows may
lie between one step's values and the next's, which VTK never reads: it reads a step
from its offset in `/VTKHDF/Steps/PointDataOffsets/<name>`. `/VTKHDF/Steps` holds the
times and offsets in growable datasets too (the mesh is the same every step, its
offsets zero), so a step adds to the file and rewrites nothing, and the file is
complete after every step. A 2D vector is padded to three components, as `feluga.xdmf`
pads it.

A series is one file a run: a restarted run writes its own file (twoasis names each by
the step it starts at), and `feluga.xdmf.merge_series`, which joins a run's XDMF series
and its restarts', does not join these.

Node numbers are the backend's global dof numbers, so the file differs between the
backends and between rank counts in the order of its nodes, not in what they hold; a
reader matches by position and does not care (as for `feluga.dolfinx.xdmf`).

dolfin and mpi4py are imported only where needed; `lagrange_lattice`, `cell_order`,
`steps` and the file core need numpy and h5py alone.
"""
import numpy as np

#: VTK's Lagrange cell types, by topological dimension
VTK_LAGRANGE = {2: 69, 3: 71}
#: the corners of each face of a tetrahedron, in the order VTK lists the faces' nodes:
#: each face's interior is a Lagrange triangle with these corners, in this order
_TET_FACES = ((0, 1, 3), (2, 3, 1), (0, 3, 2), (0, 2, 1))
_TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_TRI_EDGES = ((0, 1), (1, 2), (2, 0))


def _triangle(c, n):
    """The lattice points of a Lagrange triangle of order n with integer corners c (three
    arrays), in VTK's order: the corners, each edge's interior from its first corner to
    its second, then the interior as a triangle of order n - 3."""
    if n == 0:
        return [c[0]]
    pts = list(c)
    for a, b in _TRI_EDGES:
        pts += [c[a] + (c[b] - c[a]) * i // n for i in range(1, n)]
    if n >= 3:
        inner = [c[i] + sum((c[j] - c[i]) // n for j in range(3) if j != i) for i in range(3)]
        pts += _triangle(inner, n - 3)
    return pts


def _tetrahedron(c, n):
    """The lattice points of a Lagrange tetrahedron of order n with integer corners c, in
    VTK's order: the corners, the edges (`_TET_EDGES`), the faces' interiors (triangles of
    order n - 3, corners as `_TET_FACES` lists them), then the interior as a tetrahedron
    of order n - 4."""
    if n == 0:
        return [c[0]]
    pts = list(c)
    for a, b in _TET_EDGES:
        pts += [c[a] + (c[b] - c[a]) * i // n for i in range(1, n)]
    if n >= 3:
        for face in _TET_FACES:
            f = [c[i] for i in face]
            inner = [f[i] + sum((f[j] - f[i]) // n for j in range(3) if j != i)
                     for i in range(3)]
            pts += _triangle(inner, n - 3)
    if n >= 4:
        inner = [c[i] + sum((c[j] - c[i]) // n for j in range(4) if j != i) for i in range(4)]
        pts += _tetrahedron(inner, n - 4)
    return pts


def lagrange_lattice(tdim, k):
    """VTK's nodes of a Lagrange triangle (tdim 2) or tetrahedron (tdim 3) of degree k, as
    integer lattice points (n, tdim): node j sits at `lattice[j] / k` in the reference
    cell, whose vertices are the origin and the unit points. Checked against VTK's own
    `GetParametricCoords` in tests/test_vtkhdf.py."""
    if tdim not in (2, 3) or k < 1:
        raise ValueError("lagrange_lattice: a triangle or tetrahedron of degree >= 1")
    corners = [np.zeros(tdim, dtype=np.int64)] + [k * np.eye(tdim, dtype=np.int64)[i]
                                                   for i in range(tdim)]
    pts = (_triangle if tdim == 2 else _tetrahedron)(corners, k)
    return np.array(pts, dtype=np.int64)


def n_nodes(tdim, k):
    """The nodes of a Lagrange triangle or tetrahedron of degree k."""
    return (k + 1) * (k + 2) // 2 if tdim == 2 else (k + 1) * (k + 2) * (k + 3) // 6


#: the bytes of the largest temporary `cell_order` makes (its batch of cells' distances)
ORDER_BYTES = 1 << 25


def cell_order(vertices, dofs, k, chunk=None):
    """For each cell, which of its local dofs is at each of VTK's nodes: `vertices` the
    cells' vertex coordinates (cells, tdim + 1, gdim) in the frame the reference cell is
    mapped from, `dofs` their local dofs' coordinates (cells, n, gdim). Returns (cells, n)
    local indices, row c giving cell c's dofs in VTK's order. Matched by position, so the
    backend's dof orientation on edges and faces needs no convention of its own; refused
    when a cell's dofs are not VTK's nodes one to one (within 1e-6 of its size). Cells
    go in batches of `chunk` (by default as many as keep the batch's distances within
    `ORDER_BYTES`)."""
    vertices = np.asarray(vertices, dtype=float)
    dofs = np.asarray(dofs, dtype=float)
    tdim = vertices.shape[1] - 1
    ref = lagrange_lattice(tdim, k) / float(k)
    n = len(ref)
    if dofs.shape[1] != n:
        raise ValueError("cell_order: {} dofs a cell, a degree-{} Lagrange cell has {}"
                         .format(dofs.shape[1], k, n))
    out = np.empty((len(vertices), n), dtype=np.int64)
    if chunk is None:                       # cells a batch: its distances in ORDER_BYTES
        chunk = max(1, ORDER_BYTES // (8 * n * n * dofs.shape[2]))
    for s in range(0, len(vertices), chunk):
        v, d = vertices[s:s + chunk], dofs[s:s + chunk]
        nodes = v[:, :1] + np.einsum("jt,ctg->cjg", ref, v[:, 1:] - v[:, :1])
        d2 = ((nodes[:, :, None, :] - d[:, None, :, :]) ** 2).sum(-1)
        pick = d2.argmin(-1)
        size = np.sqrt(((v[:, 1:] - v[:, :1]) ** 2).sum(-1).max(-1))
        far = np.sqrt(np.take_along_axis(d2, pick[..., None], -1)[..., 0]).max(-1)
        bad = far > 1e-6 * size
        bad |= (np.sort(pick, -1) != np.arange(n)).any(-1)
        if bad.any():
            c = s + int(np.argmax(bad))
            raise ValueError("cell_order: the dofs of cell {} are not the nodes of a "
                             "degree-{} Lagrange cell on its vertices".format(c, k))
        out[s:s + chunk] = pick
    return out


def _pad3(values):
    """A 2D vector padded to three components (VTK's and XDMF's vectors have three)."""
    if values.ndim == 2 and values.shape[1] == 2:
        return np.column_stack((values, np.zeros(len(values))))
    return values


# --- the file ------------------------------------------------------------------------

class Layout:
    """What a write takes of a mesh at a degree, the same every step: `rows` the global
    numbers of the nodes this rank writes (its owned dofs of the plain space, read-only),
    `coords` their positions, `conn` its own cells' nodes in VTK's order, the counts
    `n_nodes` and `n_cells`, `cell_offset` (its cells' first row), `tdim`, `degree`, and
    `plans` (the rows' routing, kept for a series, `hdf5_rows.write_rows`)."""

    def __init__(self, comm, rows, coords, conn, n_nodes, n_cells, tdim, degree):
        self.rows = np.ascontiguousarray(rows, dtype=np.int64)
        self.rows.flags.writeable = False
        self.coords = np.ascontiguousarray(coords, dtype=float)
        self.conn = np.ascontiguousarray(conn, dtype=np.int64)
        self.n_nodes, self.n_cells = int(n_nodes), int(n_cells)
        self.tdim, self.degree = int(tdim), int(degree)
        offset = 0 if comm is None else comm.exscan(len(self.conn))
        self.cell_offset = 0 if offset is None else int(offset)
        self.plans = {}


def _string_attr(group, name, text):
    import h5py
    group.attrs.create(name, np.bytes_(text), dtype=h5py.string_dtype("ascii", len(text)))


class VTKHDFFile:
    """The file of a series (see the module's docstring): `write_mesh(layout)` once, then
    `write_step(layout, {name: values}, t)`; values a row per node this rank writes.
    Opened by every rank under MPI-IO, by rank zero alone otherwise (`hdf5_rows.opened`).
    Collective."""

    def __init__(self, comm, path):
        self.comm, self.path = comm, path
        self._h5, self._opened = None, False
        self._times = []
        self._names = None
        self._layout = None

    def _file(self):
        """The file, opened once: by every rank under MPI-IO (`hdf5_rows.mpio`), else by
        rank zero alone (None on the others), as `hdf5_rows.write_rows` takes it."""
        import h5py
        from feluga.abort import aborting
        from feluga.hdf5_rows import mpio
        if not self._opened:
            self._opened = True
            if mpio(self.comm):
                self._h5 = h5py.File(self.path, "w", driver="mpio", comm=self.comm)
            elif self.comm is None or self.comm.Get_rank() == 0:
                with aborting(self.comm):       # the other ranks do not see it fail
                    self._h5 = h5py.File(self.path, "w")
            if self._h5 is not None:
                g = self._h5.create_group("VTKHDF")
                g.attrs["Version"] = np.array([2, 2], dtype=np.int64)
                _string_attr(g, "Type", "UnstructuredGrid")
        return self._h5

    def _rows(self, name, rows, values, n, plans=None, append=False):
        from feluga.hdf5_rows import write_rows
        return write_rows(self._file(), name, rows, np.ascontiguousarray(values), int(n),
                          self.comm, plans=plans, append=append)

    def _first(self):
        """Whether this rank writes the values every rank agrees on: rank zero alone. Under
        MPI-IO every rank holding the file creates and resizes a dataset (collective), but
        one writes its values: the same bytes from several ranks are written as many times,
        and on NFS each such write takes a byte-range lock the others wait on (ROMIO), a
        wait that may never end."""
        return self.comm is None or self.comm.Get_rank() == 0

    def _small(self, name, array):
        """A small dataset every rank holding the file creates, rank zero writing it (they
        agree on it)."""
        h5 = self._file()
        if h5 is not None:
            if name in h5:
                del h5[name]
            a = np.asarray(array)
            d = h5.create_dataset(name, shape=a.shape, dtype=a.dtype)
            if self._first():
                d[...] = a

    def write_mesh(self, L):
        """The grid: points, cells and the counts. Collective."""
        from feluga.abort import aborting
        n = n_nodes(L.tdim, L.degree)
        coords = L.coords
        if coords.shape[1] < 3:
            coords = np.hstack((coords, np.zeros((len(coords), 3 - coords.shape[1]))))
        self._rows("VTKHDF/Points", L.rows, coords, L.n_nodes)
        own = len(L.conn)
        self._rows("VTKHDF/Connectivity", L.cell_offset * n + np.arange(own * n),
                   L.conn.reshape(-1), L.n_cells * n)
        rows = L.cell_offset + np.arange(own)
        if L.cell_offset + own == L.n_cells:      # the last cells' rank closes the offsets
            rows = np.append(rows, L.n_cells)
        self._rows("VTKHDF/Offsets", rows, rows * n, L.n_cells + 1)
        self._rows("VTKHDF/Types", L.cell_offset + np.arange(own),
                   np.full(own, VTK_LAGRANGE[L.tdim], dtype=np.uint8), L.n_cells)
        with aborting(self.comm):
            self._small("VTKHDF/NumberOfPoints", [L.n_nodes])
            self._small("VTKHDF/NumberOfCells", [L.n_cells])
            self._small("VTKHDF/NumberOfConnectivityIds", [L.n_cells * n])
        self._layout = L

    def _grow(self, name, value, dtype):
        """One more entry at the end of a small growable dataset of `Steps`: every rank
        holding the file resizes it, rank zero writes the entry."""
        h5 = self._file()
        if h5 is None:
            return
        if name not in h5:
            h5.create_dataset(name, shape=(0,), dtype=dtype, maxshape=(None,), chunks=(1024,))
        d = h5[name]
        d.resize(d.shape[0] + 1, axis=0)
        if self._first():
            d[-1] = value

    def write_step(self, L, fields, t):
        """A step at time t: `fields` {name: values}, the same names every step. Each
        field's values are appended to `PointData/<name>`, and `Steps` grows by an entry
        (its offsets: where the step's values start). Collective."""
        from feluga.abort import aborting
        if self._layout is None:
            self.write_mesh(L)
        elif L is not self._layout:
            raise ValueError("{}: a VTKHDF series is on one mesh and degree".format(self.path))
        names = sorted(fields)
        if self._names is None:
            self._names = names
        elif names != self._names:
            raise ValueError("{}: every step holds the fields {}, not {}".format(
                self.path, self._names, names))
        starts = {}
        for name in names:
            values = _pad3(np.asarray(fields[name], dtype=float))
            if values.ndim == 2 and values.shape[1] == 1:
                values = values[:, 0]                   # a scalar: one value a node
            starts[name] = self._rows("VTKHDF/PointData/" + name, L.rows, values, L.n_nodes,
                                      plans=L.plans, append=True)
        self._times.append(float(t))
        with aborting(self.comm):
            self._grow("VTKHDF/Steps/Values", float(t), "f8")
            for key in ("PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
                self._grow("VTKHDF/Steps/" + key, 0, "i8")
            self._grow("VTKHDF/Steps/NumberOfParts", 1, "i8")
            for name in names:
                self._grow("VTKHDF/Steps/PointDataOffsets/" + name, starts[name], "i8")
            h5 = self._file()
            if h5 is not None:
                h5["VTKHDF/Steps"].attrs["NSteps"] = np.int64(len(self._times))
                h5.flush()

    def close(self):
        if self._h5 is not None:
            self._h5.close()
        self._h5 = None
        if self._opened and self.comm is not None and self.comm.Get_size() > 1:
            self.comm.Barrier()           # no rank reads the file before it is closed


# --- reading -------------------------------------------------------------------------

def steps(path):
    """The times of a VTKHDF series' steps."""
    import h5py
    with h5py.File(path, "r") as h5:
        g = h5["VTKHDF"]
        if "Steps" not in g:
            return [0.0]
        return [float(v) for v in g["Steps/Values"][()]]


def read_nodes(path, name, counter, x, comm):
    """The values of field `name` at step `counter` (negative from the end) of a VTKHDF
    file at the points `x` (rows of gdim coordinates), a row a point: each point takes the
    value at the file's node within 1e-9 of the nodes' extent (at least 1) of it. Each
    rank reads one block of the nodes and of the step's values, and nodes and points meet
    by position (`hdf5_rows.match_nodes`), so nothing is read whole. Refused on every rank
    when a point has no node. Collective on comm (None for one rank)."""
    import h5py
    from feluga.hdf5_rows import agreed, as_rows, block_edges, extent, match_nodes
    x = as_rows(np.asarray(x, dtype=float))
    gdim = x.shape[1]
    size, rank = (1, 0) if comm is None else (comm.Get_size(), comm.Get_rank())
    with h5py.File(path, "r") as h5:
        g = h5["VTKHDF"]
        if name not in g["PointData"]:
            raise ValueError("no field named {!r} in {}".format(name, path))
        n = int(np.asarray(g["NumberOfPoints"][()]).reshape(-1)[0])
        nsteps = int(g["Steps"].attrs["NSteps"]) if "Steps" in g else 1
        if not -nsteps <= counter < nsteps:
            raise ValueError("{} has {} step(s); counter {} is out of range".format(
                path, nsteps, counter))
        counter %= nsteps
        offset = (int(g["Steps/PointDataOffsets/" + name][counter]) if "Steps" in g else 0)
        edges = block_edges(n, size)
        a, b = int(edges[rank]), int(edges[rank + 1])
        coords = np.asarray(g["Points"][a:b], dtype=float)
        values = as_rows(np.asarray(g["PointData/" + name][offset + a:offset + b]))
    extra = np.abs(coords[:, gdim:]).max() if len(coords) and coords.shape[1] > gdim else 0.0
    if agreed(comm, extra > 0.0):
        raise ValueError("{}: the file's nodes leave the plane of this {}D mesh, so it is "
                         "not the mesh the field was written on".format(path, gdim))
    coords = np.ascontiguousarray(coords[:, :gdim])
    lo, hi = extent(coords, comm, gdim)
    tol = 1e-9 * max(float(np.max(hi - lo)) if len(lo) else 0.0, 1.0)
    found, distance = match_nodes(comm, coords, values, x, tol, lo)
    if agreed(comm, bool(len(distance)) and float(distance.max()) > tol):
        raise ValueError("{}: a point sits farther than {:.1e} from every node, so the mesh "
                         "is not the one the field was written on".format(path, tol))
    return found


# --- dolfin --------------------------------------------------------------------------

def _dolfin_comm(mesh):
    comm = mesh.mpi_comm()
    return comm if comm.Get_size() > 1 else None


def lagrange_degree(V):
    """The degree of a dolfin space's continuous Lagrange element (scalar or vector), else
    None."""
    e = V.ufl_element()
    if e.family() not in ("Lagrange", "Q"):          # a VectorElement's family is its own
        return None
    return e.degree()


class _DolfinLayout(Layout):
    """`Layout` of a dolfin mesh at degree k, through the plain space W = CG k: the nodes
    are W's dofs, a rank writing those it owns, and each owned dof's (cell, local index)
    where a field's dofs are read (`node_dofs`). A cell's dofs are put in VTK's order by
    their own positions (`cell_order`, which refuses a cell they do not fit), those of
    dofs another rank owns asked of it."""

    def __init__(self, mesh, k):
        import dolfin as df
        from feluga.hdf5_rows import agreed, lookup
        from feluga.periodic import cell_dofs
        comm = _dolfin_comm(mesh)
        tdim, gdim = mesh.topology().dim(), mesh.geometry().dim()
        if tdim not in VTK_LAGRANGE:
            raise NotImplementedError("VTKHDF: triangles and tetrahedra only")
        W = df.FunctionSpace(mesh, "CG", k)
        dm = W.dofmap()
        n = n_nodes(tdim, k)
        n_own = mesh.topology().ghost_offset(tdim)
        cd = cell_dofs(dm, np.arange(n_own, dtype=np.int64), n, mesh.mpi_comm())
        l2g = np.asarray(dm.tabulate_local_to_global_dofs(), dtype=np.int64)
        lo, hi = dm.ownership_range()
        n_owned = hi - lo
        coords = np.asarray(W.tabulate_dof_coordinates()).reshape(-1, gdim)[:n_owned]
        starts = [0] if comm is None else comm.allgather(int(lo))
        edges = np.array(list(starts) + [W.dim()], dtype=np.int64)
        X = lookup(comm, edges, coords, l2g)            # every local dof's position
        verts = np.asarray(mesh.coordinates())[np.asarray(mesh.cells())[:n_own]]
        perm = cell_order(verts, X[cd], k)
        conn = l2g[np.take_along_axis(cd, perm, 1)]
        # each owned dof's first (cell, local index)
        flat = cd.reshape(-1)
        mine = np.nonzero(flat < n_owned)[0]
        dof, first = np.unique(flat[mine], return_index=True)
        if agreed(mesh.mpi_comm(), len(dof) != n_owned):
            raise RuntimeError("VTKHDF: an owned dof in no local cell")
        where = mine[first]
        self.cell, self.local = where // n, where % n
        super().__init__(comm, l2g[:n_owned], coords, conn, W.dim(),
                         mesh.num_entities_global(tdim), tdim, k)
        self._W = W         # kept: its dof numbering is the file's

    def node_dofs(self, V, width):
        """For a field on V (degree k Lagrange, `width` components, periodic or not): the
        local dofs at this rank's nodes, a (direct, None) pair a component as
        feluga.xdmf._node_values takes them. V numbers a cell's dofs as W does, component
        by component, so a node's dof is V's at the same (cell, local index)."""
        from feluga.periodic import cell_dofs
        n = n_nodes(self.tdim, self.degree)
        cells, inv = np.unique(self.cell, return_inverse=True)
        vd = cell_dofs(V.dofmap(), cells, n * width, V.mesh().mpi_comm())
        return [(np.ascontiguousarray(vd[inv, c * n + self.local]), None)
                for c in range(width)]


class VTKHDFSeries:
    """A time series of one or more dolfin or DOLFINx Lagrange Functions of one degree
    >= 3 on one mesh (see the module's docstring). `write(u, t)` adds a step, `write((u,
    v), t)` several fields at once. Collective."""

    def __init__(self, comm, path):
        self.comm, self.path = comm, path
        self._file = None
        self._layout = None
        self._takes = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def write(self, u, t):
        fields = list(u) if isinstance(u, (tuple, list)) else [u]
        if not fields:
            raise ValueError("VTKHDFSeries.write: no Function")
        from feluga.backend import is_dolfinx
        if is_dolfinx(fields[0]):
            from feluga.dolfinx.vtkhdf import layout_of, values_of
        else:
            layout_of, values_of = _dolfin_layout_of, _dolfin_values_of
        if self._layout is None:
            self._layout = layout_of(fields[0])
        L = self._layout
        values = {}
        for f in fields:
            values[_name(f)] = values_of(f, L, self._takes)
        if self._file is None:
            self._file = VTKHDFFile(_comm_of(fields[0]), self.path)
        self._file.write_step(L, values, t)

    def close(self):
        if self._file is not None:
            self._file.close()
        self._file = None


def vtkhdf_path(path):
    """`path` with the suffix `.vtkhdf` in place of its own."""
    import os
    return os.path.splitext(path)[0] + ".vtkhdf"


class TimeSeries:
    """A field's time series in the format its degree takes, picked at the first write:
    the backend's XDMF writer (`make_xdmf()`) for degree 2 and below, a `VTKHDFSeries` at
    `vtkhdf_path(path)` for degree 3 and up (XDMF has no cubic cells). `path` is then the
    file being written. `write(obj, t)` and `close()`, as the backends' TimeSeriesFile.
    Collective."""

    def __init__(self, comm, path, make_xdmf, degree_of):
        self.comm, self.path = comm, path
        self._make_xdmf, self._degree_of = make_xdmf, degree_of
        self._out = None

    def write(self, obj, t):
        if self._out is None:
            fields = list(obj) if isinstance(obj, (tuple, list)) else [obj]
            if max(self._degree_of(f) for f in fields) >= 3:
                self.path = vtkhdf_path(self.path)
                self._out = VTKHDFSeries(self.comm, self.path)
            else:
                self._out = self._make_xdmf()
        self._out.write(obj, t)

    def close(self):
        if self._out is not None:
            self._out.close()


def _name(f):
    name = f.name() if callable(getattr(f, "name", None)) else f.name
    return str(name)


def _comm_of(f):
    from feluga.backend import is_dolfinx
    if is_dolfinx(f):
        comm = f.function_space.mesh.comm
        return comm if comm.size > 1 else None
    return _dolfin_comm(f.function_space().mesh())


def _dolfin_check(V):
    k = lagrange_degree(V)
    if k is None or k < 3:
        raise ValueError("VTKHDF: continuous Lagrange of degree >= 3, not {}".format(
            V.ufl_element()))
    return k


def _dolfin_layout_of(f):
    V = f.function_space()
    return _DolfinLayout(V.mesh(), _dolfin_check(V))


def _dolfin_values_of(f, L, takes):
    from feluga.xdmf import _node_values
    V = f.function_space()
    if _dolfin_check(V) != L.degree:
        raise ValueError("VTKHDF: every field of a series has the degree of its first")
    width = V.ufl_element().value_size()
    key = V.id()
    if key not in takes:
        takes[key] = L.node_dofs(V, width)
    values = _node_values(f, takes[key])
    return values if np.ndim(values) == 2 else np.asarray(values).reshape(-1, 1)


def read_dolfin(path, name, counter, u):
    """Step `counter` of field `name` of a VTKHDF series into the dolfin Function u, whose
    space is continuous Lagrange of the file's degree (scalar or vector, periodic or not):
    each owned dof takes the value at its node, found by position. Collective."""
    V = u.function_space()
    mesh = V.mesh()
    lo, hi = V.dofmap().ownership_range()
    n_owned = hi - lo
    x = np.asarray(V.tabulate_dof_coordinates())[:n_owned]
    width = V.ufl_element().value_size()
    comp = np.zeros(n_owned, dtype=np.int64)
    if width > 1:
        for c in range(width):
            g = np.asarray(V.sub(c).dofmap().dofs(), dtype=np.int64)
            g = g[(g >= lo) & (g < hi)] - lo
            comp[g] = c
    found = read_nodes(path, name, counter, x, _dolfin_comm(mesh))
    local = found[np.arange(n_owned), comp] if found.ndim == 2 else found
    u.vector().set_local(np.ascontiguousarray(local, dtype=float))
    u.vector().apply("insert")
    return u
