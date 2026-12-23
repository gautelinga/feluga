"""DOLFINx Lagrange Functions of degree 3 and up in feluga.vtkhdf's VTKHDF series, as dolfin's
are written there: the nodes are the dofs of the plain *equispaced* Lagrange space of the
field's degree, each rank writing those it owns, a cell listing its dofs in VTK's order
(matched by position, `feluga.vtkhdf.cell_order`). Node numbers are DOLFINx's global dof
numbers; a reader matches nodes by position, so either backend reads either's file.

    from feluga.vtkhdf import VTKHDFSeries
    with VTKHDFSeries(comm, "u.vtkhdf") as f:
        f.write(u, t)                       # dispatches here for a DOLFINx Function

VTK's Lagrange nodes are equally spaced, as legacy dolfin's are; DOLFINx's default
Lagrange element of degree 3 and up puts its dofs at warped (GLL) points instead. Both
spaces hold the same polynomials on a cell, so a field on a warped space is carried onto
the equispaced one by interpolation, which is exact: written by a sparse matrix made once
a space, a step being one product, and read back by DOLFINx's; a field already on an
equispaced space is read off its dofs directly. A node's value is read off
the (equispaced) field's dofmap at the (cell, local index) of the plain space's dof: a
scalar or blocked space of the same degree and variant numbers a cell's dofs as the plain
one does. Its ghosts must be current (the backend's TimeSeriesFile syncs). A periodic
field (feluga.dolfinx.unique) holds its master's value at a slave, both sides of the
period written.
"""
import numpy as np

from feluga.vtkhdf import Layout, cell_order, read_nodes


def _comm(mesh):
    return mesh.comm if mesh.comm.size > 1 else None


def lagrange_degree(V):
    """The degree of V's continuous Lagrange element (scalar or blocked), else None."""
    e = V.ufl_element()
    if V.element.num_sub_elements > 0 and V.dofmap.index_map_bs == 1:
        return None                                     # mixed
    if getattr(e, "family_name", None) != "P" or getattr(e, "discontinuous", False):
        return None
    return e.embedded_superdegree


def _check(V):
    k = lagrange_degree(V)
    if k is None or k < 3:
        raise ValueError("VTKHDF: continuous Lagrange of degree >= 3, not {}".format(
            V.ufl_element()))
    return k


def _equispaced(V):
    """Whether V's dofs are VTK's nodes: its Lagrange variant is the equispaced one."""
    import basix
    return getattr(V.ufl_element(), "lagrange_variant", None) == basix.LagrangeVariant.equispaced


def equispaced_space(mesh, k, shape=None):
    """The equispaced Lagrange space of degree k on mesh (value `shape`, or scalar)."""
    import basix
    import basix.ufl
    from dolfinx import fem
    kw = dict(lagrange_variant=basix.LagrangeVariant.equispaced)
    if shape:
        kw["shape"] = tuple(shape)
    return fem.functionspace(mesh, basix.ufl.element("Lagrange", mesh.basix_cell(), k, **kw))


class _DolfinxLayout(Layout):
    """`feluga.vtkhdf.Layout` of a DOLFINx mesh at degree k, through the plain equispaced
    space W of that degree (held by the layout, which the series holds), with each owned
    dof's (cell, local index) over every local cell (an owned dof may lie in ghost cells
    alone)."""

    def __init__(self, mesh, k):
        from feluga.hdf5_rows import agreed
        tdim, gdim = mesh.topology.dim, mesh.geometry.dim
        if tdim not in (2, 3):
            raise NotImplementedError("VTKHDF: triangles and tetrahedra only")
        W = equispaced_space(mesh, k)
        imap = W.dofmap.index_map
        n_owned = imap.size_local
        cmap = mesh.topology.index_map(tdim)
        n_own = cmap.size_local
        cd = np.asarray(W.dofmap.list)
        X = W.tabulate_dof_coordinates()[:, :gdim]
        gdm = np.asarray(mesh.geometry.dofmaps[0])[:n_own, :tdim + 1]
        verts = mesh.geometry.x[gdm][:, :, :gdim]
        perm = cell_order(verts, X[cd[:n_own]], k)
        l2g = imap.local_to_global(np.arange(n_owned + imap.num_ghosts,
                                             dtype=np.int32)).astype(np.int64)
        conn = l2g[np.take_along_axis(cd[:n_own], perm, 1)]
        n = cd.shape[1]
        flat = cd.reshape(-1)
        mine = np.nonzero(flat < n_owned)[0]
        dof, first = np.unique(flat[mine], return_index=True)
        if agreed(_comm(mesh), len(dof) != n_owned):
            raise RuntimeError("VTKHDF: an owned dof in no local cell")
        where = mine[first]
        self.cell, self.local = where // n, where % n
        super().__init__(_comm(mesh), l2g[:n_owned], X[:n_owned], conn, imap.size_global,
                         cmap.size_global, tdim, k)
        self._W = W         # kept with the series: its dof numbering is the file's

    def node_dofs(self, V):
        """The local dof (block) at each of this rank's nodes, for a field on V (an
        equispaced space of the layout's degree)."""
        return np.asarray(V.dofmap.list)[self.cell, self.local]

    def node_values(self, V):
        """The matrix (scipy, CSR) that takes the local dofs (blocks) of a field on V, of
        the layout's degree on any variant, to its values at this rank's nodes: V's basis
        at the equispaced points of the node's cell, but for the entries that vanish."""
        from scipy.sparse import csr_matrix
        e = V.ufl_element()
        basis = (e.sub_elements[0] if e.block_size > 1 else e).basix_element
        phi = basis.tabulate(0, self._W.ufl_element().basix_element.points)[0, :, :, 0]
        phi[np.abs(phi) < 1e-13] = 0.0
        here, at = [], []
        for i, row in enumerate(phi):               # the nodes that are their cell's i-th
            k, j = np.flatnonzero(self.local == i), np.flatnonzero(row)
            here.append(np.repeat(k, len(j)))
            at.append((np.asarray(V.dofmap.list)[self.cell[k]][:, j].reshape(-1),
                       np.tile(row[j], len(k))))
        cols, values = (np.concatenate(a) for a in zip(*at))
        imap = V.dofmap.index_map
        return csr_matrix((values, (np.concatenate(here), cols)),
                          shape=(len(self.cell), imap.size_local + imap.num_ghosts))


def layout_of(f):
    """The layout of the first field of a series."""
    V = f.function_space
    return _DolfinxLayout(V.mesh, _check(V))


def values_of(f, L, takes):
    """f's values at the layout's nodes, a row a node (a column a component): read off its
    dofs when its space is equispaced, else interpolated there (`node_values`); what a
    space needs is made once and kept in `takes`."""
    V = f.function_space
    if _check(V) != L.degree:
        raise ValueError("VTKHDF: every field of a series has the degree of its first")
    held = takes.get(id(V))
    if held is None or held[0] is not V:        # keyed by id, the space held: not reused
        held = (V, L.node_dofs(V) if _equispaced(V) else L.node_values(V))
        takes[id(V)] = held
    x = np.asarray(f.x.array).reshape(-1, V.dofmap.index_map_bs)
    return x[held[1]] if _equispaced(V) else held[1] @ x


def _read_owned(path, name, counter, u):
    """The nodal values into u's owned dofs (u on an equispaced space), ghosts updated."""
    V = u.function_space
    bs = V.dofmap.index_map_bs
    n_owned = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n_owned, :V.mesh.geometry.dim]
    found = read_nodes(path, name, counter, x, _comm(V.mesh)).reshape(len(x), -1)
    u.x.array[:n_owned * bs] = np.asarray(found[:, :bs], dtype=float).reshape(-1)
    u.x.scatter_forward()


def read_dolfinx(path, name, counter, u):
    """Step `counter` of field `name` of a VTKHDF series into the DOLFINx Function u, whose
    space is continuous Lagrange of the file's degree (scalar or blocked): on an
    equispaced space each owned dof takes the value at its node, found by position, then
    the ghosts are updated; on another variant (DOLFINx's default) the field is read so
    into an equispaced space of u's shape and interpolated from there (exact). Collective."""
    from dolfinx import fem
    V = u.function_space
    k = _check(V)
    if _equispaced(V):
        _read_owned(path, name, counter, u)
        return u
    E = equispaced_space(V.mesh, k, V.ufl_element().reference_value_shape)
    w = fem.Function(E)
    _read_owned(path, name, counter, w)
    u.interpolate(w)
    return u
