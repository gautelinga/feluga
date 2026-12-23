"""A mesh partition dolfin 2019's parallel periodic dofmap cannot get wrong, and the
check that it did not.

**The defect.** `PeriodicBoundaryComputation::
compute_periodic_pairs` finds slave entities only among the global-exterior facets a
rank holds locally, and `DofMapBuilder::build_constrained_vertex_indices` gives a slave
its master's index only on the ranks that found it -- the step that would tell the
other ranks sharing it is a comment with no code under it. A rank holding a vertex (or
an edge) of an upper periodic face only through cells that touch the face at a point
or along an edge never learns it is a slave: it numbers it as an ordinary shared vertex
(an extra, unconstrained dof) or keeps -1 plus its offset (**another vertex's dof**).
Most face vertices have such cells, on any tetrahedral mesh, and on a triangle mesh a
vertex of a periodic edge does too, so whether it fires is up to where the partition
happens to cut. Everything here takes triangle and tetrahedron meshes.

The box is given by its upper corner `L`, which is all the repair needs (it looks at
the upper faces); the check also needs the lower corner, `lower`, the origin unless
given.

**The fix is the partition.** `read_mesh` reads the mesh in blocks and partitions it
with ParMETIS, and `repaired` moves cells until every rank holding a slave entity holds
an exterior facet there -- a handful of cells per partition. Only the cells touching an
upper face take part: every facet that matters contains an upper-face vertex, so all of
its cells are among them, which makes the restriction exact. They are not gathered
anywhere: each entity is judged at the rank it hashes to (`_repair_rows`), every move
goes to a lower rank, so the rounds end. When nothing moves -- most partitions --
the mesh is used as read. Otherwise it is built again in memory with those cells on
their new ranks (`rebuild`: dolfin's `build_distributed_mesh` from the mesh's own
arrays, as it builds a mesh it reads). No rank reads or holds the whole mesh.

**The check** (`check_pairing`) runs after every space is built: every face node of the
mixed space -- vertices and edge midpoints, velocity and pressure -- must carry the one
global dof of its periodic class. It raises otherwise; nothing here falls back.
"""
import os

import numpy as np

from feluga.hdf5_rows import _mesh_datasets, extent, find_rows, unique_rows  # noqa: F401
from feluga.ufc import UFC_EDGES

EDGES = UFC_EDGES[3]                               # dolfin's local edge order
TRIANGLE_CELL_EDGES = UFC_EDGES[2]                 # ... and a triangle's
TRIANGLE_EDGES = ((0, 1), (0, 2), (1, 2))          # a tetrahedron facet's, as a set

#: "on a face" for the repair and the check when the caller gives no tolerance: this
#: times the box's largest side (its extent, wherever the box is). A caller whose
#: constraint has its own tolerance passes that, so the three judge the same nodes alike
FACE_RTOL = 1e-8


def _face_tol(side, tol):
    """`tol`, or `FACE_RTOL` times `side`, the box's largest side."""
    return FACE_RTOL * float(side) if tol is None else float(tol)


def _owned(mesh):
    """How many of the mesh's local cells this rank owns: the rest, past dolfin's ghost
    offset, are ghosts (`ghost_mode` other than "none"), each owned by another rank."""
    return mesh.topology().ghost_offset(mesh.topology().dim())


def _as3(v, fill=0.0):
    """An axis-wise sequence (L, lower, periodic) padded to three axes with `fill`."""
    v = list(v)
    return v + [fill] * (3 - len(v))


def _cell_edges(nv):
    """(the edges of a cell of `nv` vertices that can be slaves, the edges of a facet) in
    dolfin's local numbering. On a triangle mesh an edge on a periodic face is a facet,
    held with the cell that has it, so only vertices can be slaves there."""
    return (EDGES, TRIANGLE_EDGES) if nv == 4 else ((), ())


def upper_mask(x, L, periodic, tol):
    """Per vertex, bit `a` set when it lies on the upper face of periodic axis `a`."""
    m = np.zeros(len(x), np.uint8)
    for a in range(min(np.shape(x)[1], len(periodic))):
        if periodic[a]:
            m |= (np.abs(x[:, a] - L[a]) < tol).astype(np.uint8) << a
    return m



def _held(topo, owner, mask, edges):
    """The slave entities each element of `topo` holds, with its rank, distinct, as rows
    (kind, a, b, rank): a vertex (0, v, -1) on an upper face, an edge (1, lo, hi) whose
    ends lie on one upper face (`_entity_rows`)."""
    topo = np.asarray(topo, np.int64)
    return unique_rows(_entity_rows(topo, mask[topo], edges, np.asarray(owner, np.int64)))


def _endangered(mask, topo, owner):
    """`endangered` on vertex masks (`upper_mask`) rather than coordinates: `(bad,
    (keys, low))`, `bad` the rows (kind, a, b, rank) of slave entities a rank holds
    without an exterior facet there, `keys` every entity some rank has such a facet at
    and `low` the lowest of those ranks. Arrays throughout."""
    nv = topo.shape[1]
    faces = np.sort(np.stack([np.delete(topo, k, axis=1) for k in range(nv)], 1), axis=2)
    fcell = np.repeat(np.arange(len(topo)), nv)
    ff = faces.reshape(-1, nv - 1)
    order = np.lexsort(ff.T[::-1])
    fs = ff[order]
    dup = np.all(fs[1:] == fs[:-1], axis=1)
    single = np.ones(len(fs), bool)
    single[1:] &= ~dup
    single[:-1] &= ~dup
    ext = order[single]
    ext = ext[(mask[ff[ext]] > 0).any(1)]   # only facets at an upper-face vertex matter
    cell_edges, facet_edges = _cell_edges(nv)
    held = _held(topo, owner, mask, cell_edges)
    seen = _held(ff[ext], owner[fcell[ext]], mask, facet_edges)
    bad = held[find_rows(held, seen) < 0]
    # seen is sorted: the first row of each entity has its lowest rank
    if len(seen):
        first = np.r_[True, np.any(seen[1:, :3] != seen[:-1, :3], axis=1)]
        return bad, (seen[first, :3], seen[first, 3])
    return bad, (seen[:, :3], seen[:, 3])


def endangered(x, topo, owner, L, periodic, tol):
    """Slave entities some rank holds without an exterior facet containing them.

    `topo` and `owner` may be any set of cells containing every cell that touches an
    upper periodic face. Returns `(bad, facets)`: `bad` the rows (kind, a, b, rank) --
    kind 0 a vertex a, kind 1 the edge (a, b) -- and `facets` as `_endangered`'s.
    """
    return _endangered(upper_mask(x, L, periodic, tol), np.asarray(topo, np.int64),
                       np.asarray(owner, np.int64))


def _entity_rows(topo, cmask, edges, cell):
    """The slave entities of cells (or facets) `topo` with their vertices' upper-face
    masks `cmask`, as rows (kind, a, b, cell): a vertex (0, v, -1) on an upper face, an
    edge (1, lo, hi) of `edges` whose ends lie on one upper face; `cell` each element's
    label."""
    rows = []
    for c in range(topo.shape[1]):
        m = cmask[:, c] > 0
        n = int(m.sum())
        rows.append(np.stack([np.zeros(n, np.int64), topo[m, c],
                              np.full(n, -1, np.int64), cell[m]], 1))
    for a, b in edges:
        m = (cmask[:, a] & cmask[:, b]) > 0
        va, vb = topo[m, a], topo[m, b]
        rows.append(np.stack([np.ones(len(va), np.int64), np.minimum(va, vb),
                              np.maximum(va, vb), cell[m]], 1))
    return np.concatenate(rows).astype(np.int64)


def _send(comm, dest, *arrays):
    """`hdf5_rows.route`'s received arrays; the arrays themselves on one rank (`comm`
    None). Collective."""
    if comm is None:
        return [np.asarray(a) for a in arrays]
    from feluga.hdf5_rows import route
    return route(comm, dest, *arrays).received


def _exterior_entities(comm, gcells, cmask):
    """The slave entities of the exterior facets of cells `gcells` (global vertex ids;
    this rank's share of the layer of cells at an upper face), as rows (kind, a, b,
    cell), each at the rank holding the facet's cell. Exterior is a facet no other cell of the layer
    has: a facet at an upper-face vertex has all its cells in the layer. Each such facet
    is judged at the rank its vertices hash to. Collective."""
    from feluga.hdf5_rows import rank_of
    n, nv = gcells.shape
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    _, facet_edges = _cell_edges(nv)
    keys, masks, cells = [], [], []
    for k in range(nv):
        f = np.delete(gcells, k, axis=1)
        m = np.delete(cmask, k, axis=1)
        on = (m > 0).any(1)
        order = np.argsort(f[on], axis=1)
        keys.append(np.take_along_axis(f[on], order, axis=1))
        masks.append(np.take_along_axis(m[on], order, axis=1).astype(np.int64))
        cells.append(np.nonzero(on)[0])
    keys, masks = np.concatenate(keys), np.concatenate(masks)
    cells = np.concatenate(cells).astype(np.int64)
    home = np.full(len(cells), rank, np.int64)
    keys, masks, home, cells = _send(comm, rank_of(keys, size), keys, masks, home, cells)
    order = np.lexsort(keys.T[::-1])
    keys, masks, home, cells = keys[order], masks[order], home[order], cells[order]
    dup = np.all(keys[1:] == keys[:-1], axis=1)
    single = np.ones(len(keys), bool)
    single[1:] &= ~dup
    single[:-1] &= ~dup
    rows = _entity_rows(keys[single], masks[single], facet_edges,
                        np.arange(int(single.sum()), dtype=np.int64))
    dest = home[single][rows[:, 3]]
    rows[:, 3] = cells[single][rows[:, 3]]
    (rows,) = _send(comm, dest, rows)
    return rows


def _judge(rows):
    """The moves the rows of slave entities at this rank call for: `rows` (kind, a, b,
    rank, home, cell, role), role 0 a cell holding the entity, 1 the cell of an exterior
    facet there, `rank` the cell's current part. Returns `(moves, bad, orphan)`: moves
    (home, cell, to rank), how many (entity, rank) holders lack an exterior facet, and an
    entity no exterior facet holds (None for none).

    A rank p holding an entity without an exterior facet there, q the lowest rank with
    one: p's cells at the entity go to q when q < p; when q > p, q's cells with an
    exterior facet there come to the lowest such p instead. Every move goes to a lower
    rank."""
    held, seen = rows[rows[:, 6] == 0], rows[rows[:, 6] == 1]
    pairs = unique_rows(seen[:, :4])                   # (entity, rank) with a facet
    first = np.r_[True, np.any(pairs[1:, :3] != pairs[:-1, :3], axis=1)] if len(pairs) \
        else np.zeros(0, bool)
    keys, low = pairs[first, :3], pairs[first, 3]      # each entity's lowest such rank
    at = find_rows(held[:, :3], keys)
    if (at < 0).any():
        k = held[at < 0][0]
        return None, 0, 'a slave {} {} has no exterior facet on any rank'.format(
            'vertex' if k[0] == 0 else 'edge',
            int(k[1]) if k[0] == 0 else (int(k[1]), int(k[2])))
    bad = find_rows(held[:, :4], pairs) < 0
    q = low[at]
    down = bad & (held[:, 3] > q)
    moves = [np.stack([held[down, 4], held[down, 5], q[down]], 1)]
    up = bad & (held[:, 3] < q)
    if up.any():
        target = np.full(len(keys), np.iinfo(np.int64).max)
        np.minimum.at(target, at[up], held[up, 3])
        s_at = find_rows(seen[:, :3], keys)
        bring = (target[s_at] < seen[:, 3]) & (seen[:, 3] == low[s_at])
        moves.append(np.stack([seen[bring, 4], seen[bring, 5], target[s_at[bring]]], 1))
    n_bad = len(unique_rows(held[bad, :4]))
    return np.concatenate(moves), n_bad, None


def _repair_rows(comm, gcells, cmask, owner, max_rounds=50):
    """`(owner, moved)`: the parts of the layer cells `gcells` (global vertex ids, on
    every rank its own) with their vertices' upper-face masks `cmask`, moved until no
    rank holds a slave entity without an exterior facet there, and how many moves that
    took. Each round every rank sends its cells' slave entities, and those of their
    exterior facets, with the cells' parts to the rank each entity hashes to, which
    decides the moves (`_judge`); a cell given several moves takes the lowest rank. Every
    move lowers a cell's part, so the rounds end. Errors are raised on every rank.
    Collective on `comm` (None for one rank)."""
    from feluga.hdf5_rows import agreed, rank_of
    gcells = np.asarray(gcells, np.int64)
    cmask = np.asarray(cmask, np.uint8).reshape(gcells.shape)
    owner = np.asarray(owner, np.int64).copy()
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    cell_edges, _ = _cell_edges(gcells.shape[1])
    held = _entity_rows(gcells, cmask, cell_edges, np.arange(len(gcells), dtype=np.int64))
    seen = _exterior_entities(comm, gcells, cmask)
    entity = np.concatenate([held, seen])
    role = np.r_[np.zeros(len(held), np.int64), np.ones(len(seen), np.int64)]
    held = seen = None
    dest = rank_of(entity[:, :3], size)
    moved = 0
    for _ in range(max_rounds):
        rows = np.concatenate([entity[:, :3], owner[entity[:, 3]][:, None],
                               np.full((len(entity), 1), rank, np.int64),
                               entity[:, 3:4], role[:, None]], axis=1)
        (rows,) = _send(comm, dest, rows)
        moves, bad, orphan = _judge(rows)
        if agreed(comm, orphan is not None):
            found = [orphan] if comm is None else [o for o in comm.allgather(orphan) if o]
            raise RuntimeError(found[0] if found else 'a slave entity has no exterior facet '
                               'on any rank')
        if not (bad if comm is None else comm.allreduce(bad)):
            return owner, moved
        moves, = _send(comm, moves[:, 0], moves[:, 1:])
        cell, to = moves[:, 0], moves[:, 1]
        new = owner.copy()
        np.minimum.at(new, cell, to)
        moved += int((new != owner).sum())
        owner = new
    raise RuntimeError('the partition repair did not converge in {} rounds'.format(max_rounds))


def _repair(mask, topo, owner, max_rounds=50):
    """`repair` on vertex masks, on one rank (`_repair_rows`)."""
    topo = np.asarray(topo, np.int64)
    return _repair_rows(None, topo, np.asarray(mask)[topo], owner, max_rounds)


def repair(x, topo, owner, L, periodic, tol, max_rounds=50):
    """Move cells until no slave entity is endangered; returns (owner, cells moved)."""
    return _repair(upper_mask(x, L, periodic, tol), topo, owner, max_rounds)


class PairingError(RuntimeError):
    """A periodic space whose pairing dolfin broke on this partition."""


_CODE = r"""
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <dolfin/mesh/Mesh.h>
#include <dolfin/mesh/LocalMeshData.h>
#include <dolfin/mesh/MeshPartitioning.h>
#include <dolfin/mesh/MeshOrdering.h>
#include <pybind11/numpy.h>
#include <dolfin/mesh/CellType.h>
#include <stdexcept>
namespace py = pybind11;
using namespace dolfin;
typedef Eigen::Matrix<std::int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> IMat;
typedef Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1> IVec;
typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> DMat;

// The distributed mesh `cells` (global vertex ids; triangles or tetrahedra, by the number
// of columns) with global ids `cell_ids`, the
// vertices this rank holds being the block [vertex_offset, vertex_offset + rows(x)) of
// the global numbering, as dolfin's own data for a mesh read from a file: with
// `partition`, each local cell's destination rank. Filled first and built after
// (`build`), so the caller's arrays can go before the build runs beside this copy.
std::shared_ptr<LocalMeshData> local_data(
    const Mesh& like, Eigen::Ref<const IMat> cells, Eigen::Ref<const IVec> cell_ids,
    Eigen::Ref<const DMat> x, std::int64_t vertex_offset, std::int64_t n_global_vertices,
    std::int64_t n_global_cells, Eigen::Ref<const Eigen::VectorXi> partition)
{
  auto data = std::make_shared<LocalMeshData>(like.mpi_comm());
  const int nv = cells.cols(), gdim = x.cols();
  if (nv != 3 && nv != 4)
    throw std::runtime_error("local_data: triangles or tetrahedra only");
  data->topology.dim = nv - 1;
  data->topology.cell_type = nv == 4 ? CellType::Type::tetrahedron
                                     : CellType::Type::triangle;
  data->topology.num_vertices_per_cell = nv;
  data->topology.num_global_cells = n_global_cells;
  const std::size_t n = cells.rows();
  data->topology.cell_vertices.resize(boost::extents[n][nv]);
  data->topology.global_cell_indices.resize(n);
  for (std::size_t i = 0; i < n; ++i)
  {
    for (int j = 0; j < nv; ++j)
      data->topology.cell_vertices[i][j] = cells(i, j);
    data->topology.global_cell_indices[i] = cell_ids(i);
  }
  data->topology.cell_partition.assign(partition.data(), partition.data() + partition.size());
  data->geometry.dim = gdim;
  data->geometry.num_global_vertices = n_global_vertices;
  const std::size_t m = x.rows();
  data->geometry.vertex_coordinates.resize(boost::extents[m][gdim]);
  data->geometry.vertex_indices.resize(m);
  for (std::size_t i = 0; i < m; ++i)
  {
    for (int j = 0; j < gdim; ++j)
      data->geometry.vertex_coordinates[i][j] = x(i, j);
    data->geometry.vertex_indices[i] = vertex_offset + i;
  }
  return data;
}

// The mesh `local_data` describes, built by dolfin as it builds a mesh read from a file.
// No ghosts.
void build(Mesh& out, const LocalMeshData& data)
{
  MeshPartitioning::build_distributed_mesh(out, data, "none");
}

// The local vertices `local` given the global ids `global`, then every cell's entities
// ordered by them again, as dolfin orders a mesh it builds (MeshOrdering): `Mesh::order`
// does nothing on a mesh it once ordered.
void reorder(Mesh& mesh, py::array_t<std::int64_t> local, py::array_t<std::int64_t> global)
{
  auto l = local.unchecked<1>();
  auto g = global.unchecked<1>();
  for (py::ssize_t i = 0; i < l.shape(0); ++i)
    mesh.topology().set_global_index(0, l(i), g(i));
  MeshOrdering::order(mesh);
}

PYBIND11_MODULE(SIGNATURE, m)
{
  py::class_<LocalMeshData, std::shared_ptr<LocalMeshData>>(m, "LocalMeshData");
  m.def("local_data", &local_data);
  m.def("build", &build);
  m.def("reorder", &reorder);
}
"""

_MODULE = [None]


def _cpp(comm=None):
    """The compiled rebuild, once, built on rank 0 of `comm` (None: dolfin's world;
    `jit.dolfin_module`, collective then); it raises without a compiler, like every JIT
    helper here."""
    if _MODULE[0] is None:
        from feluga.jit import dolfin_module
        _MODULE[0] = dolfin_module(_CODE, comm, "feluga.periodic_partition rebuild")
    return _MODULE[0]


class Rebuild:
    """A mesh's new partition, decided and not yet built: everything the build and the
    arrays' move need (`build`, `carry`), the mesh itself not among them, so a caller can
    let it go before the new one is built. Each local cell this rank owns goes to
    `partition`'s rank (ghost cells, past the owned ones, are left to their owners and
    their entries ignored); cells keep their global ids,
    vertices their global ids and coordinates, bit for bit, the vertices first sent to the
    rank holding their block of the global numbering (`hdf5_rows.to_owners`), as dolfin
    builds a mesh it reads. Collective."""

    def __init__(self, mesh, partition):
        import dolfin as df
        from feluga.hdf5_rows import agreed, block_edges, to_owners
        comm = mesh.mpi_comm()
        # an empty mesh holds the communicator: a mesh's own is freed with it, and the
        # build runs after the caller has let `mesh` go
        self.like = df.Mesh(comm)
        tdim = mesh.topology().dim()
        own = _owned(mesh)          # a ghost cell is built by the rank owning it
        gv = np.asarray(mesh.topology().global_indices(0), dtype=np.int64)
        gc = np.asarray(mesh.topology().global_indices(tdim), dtype=np.int64)[:own]
        self.n = (mesh.num_entities_global(tdim), mesh.num_entities_global(0))
        self.ids = (gc, gv)
        cells = np.ascontiguousarray(gv[mesh.cells()[:own]])
        partition = np.asarray(partition)[:own]
        edges = block_edges(self.n[1], comm.size)
        got_i, got_x = to_owners(comm, edges, gv, mesh.coordinates())
        lo, hi = int(edges[comm.rank]), int(edges[comm.rank + 1])
        x = np.empty((hi - lo, mesh.geometry().dim()))
        seen = np.zeros(hi - lo, bool)
        x[got_i - lo], seen[got_i - lo] = got_x, True
        got_i = got_x = None
        if agreed(comm, not seen.all()):
            raise RuntimeError('rebuild: the global vertex numbering has gaps; no rank '
                               'goes on')
        self.data = _cpp(comm).local_data(self.like, cells, gc, x, lo, self.n[1], self.n[0],
                                      np.asarray(partition, dtype=np.int32))

    def build(self):
        """The mesh, built; once."""
        import dolfin as df
        out = df.Mesh(self.like.mpi_comm())
        _cpp(out.mpi_comm()).build(out, self.data)
        self.data = None
        return out

    def carry(self, new, cells=(), vertices=()):
        """`carry_by_id` from the mesh this was decided on to `new`, its build."""
        return _carry(new.mpi_comm(), self.n, self.ids, new, cells, vertices)


def rebuild(mesh, partition):
    """`mesh` built again from its own arrays in memory, nothing written: each local cell
    to `partition`'s rank (`Rebuild`). Any rank-local map onto `mesh` -- a parent-cell
    chain -- does not survive it; global ids do (`carry_by_id`). Collective."""
    return Rebuild(mesh, partition).build()


def seam_order(ids, x, periodic, comm, tol=None):
    """The vertices' new global ids that make every pair of identified periodic faces
    number their vertices in one order: `(old, new)`, the ids of the face vertices,
    increasing, and what each becomes (`renumbered`); None when the numbering already
    does. `ids` and `x` are this rank's vertices' global ids and coordinates, every vertex
    on some rank.

    dolfin's periodic dofmap gives a slave entity its master's dofs, but lays the dofs
    inside an edge out by the edge's own vertex order, which is by global vertex id: where
    a face edge and its image order their ends oppositely, the edge's interior dofs are
    paired swapped. Degree 1 and 2 have at most one dof an edge and cannot tell; from
    degree 3 on (two an edge) the field is wrong along every such edge, and most edges of
    an unstructured mesh's face are. Here the vertices on any periodic face (either side)
    take the ids they already hold, handed out again in the order of their positions
    with every periodic coordinate taken to the lower face: a vertex and its images share
    that position, so any two face vertices and their images come in one order, on every
    face. The other vertices keep theirs. `periodic` gives the identified axes; the box is
    the coordinates' extent; `tol` as `check_pairing`'s. DOLFINx needs none of this, but
    its read_mesh_file numbers the faces so too: a checkpoint's cells lay their dofs out by
    the vertex numbers, and either backend reads the other's. Collective: the face vertices'
    ids and positions are gathered on every rank, about n^((d-1)/d) of a mesh's n."""
    from feluga.hdf5_rows import extent
    x, gv = np.asarray(x, float), np.asarray(ids, dtype=np.int64)
    gdim = x.shape[1]
    axes = [a for a in range(gdim) if a < len(periodic) and periodic[a]]
    if not axes:
        return None
    lo, hi = extent(x, comm, gdim)
    tol = _face_tol(np.max(hi - lo), tol)
    w = x.copy()
    on = np.zeros(len(x), bool)
    for a in axes:
        low, up = np.abs(x[:, a] - lo[a]) <= tol, np.abs(x[:, a] - hi[a]) <= tol
        on |= low | up
        w[:, a] = np.where(low | up, lo[a], w[:, a])
    key = np.round((w[on] - lo) / tol).astype(np.int64)
    rows = np.concatenate([gv[on, None], key], 1)
    rows = np.concatenate(comm.allgather(rows)) if comm.Get_size() > 1 else rows
    rows = unique_rows(rows)
    # by position (the first coordinate varying slowest), then id: a vertex and its
    # images are adjacent, in id order
    order = np.lexsort(np.concatenate([rows[:, :1], rows[:, :0:-1]], 1).T)
    old = np.sort(rows[:, 0])
    new_of = rows[order, 0]
    if np.array_equal(old, new_of):
        return None
    return old, old[np.argsort(new_of)]         # id new_of[i] becomes old[i]


def renumbered(ids, old, new):
    """`ids`, those in `old` (increasing) replaced by their `new`."""
    ids = np.asarray(ids, dtype=np.int64)
    i = np.minimum(np.searchsorted(old, ids), len(old) - 1)
    return np.where(old[i] == ids, new[i], ids)


def seam_ordered(mesh, periodic, comm=None, tol=None, log=None):
    """`mesh`, its vertices renumbered in place (`seam_order`) so that dolfin's periodic
    dofmap pairs the dofs inside every face edge right, at any degree: the face vertices
    take their new global ids and every cell orders its entities by them again
    (dolfin's MeshOrdering), before any space is built on it. Unchanged when its
    numbering already does. Collective."""
    comm = mesh.mpi_comm() if comm is None else comm
    gv = np.asarray(mesh.topology().global_indices(0), dtype=np.int64)
    order = seam_order(gv, mesh.coordinates(), periodic, comm, tol)
    if order is None:
        return mesh
    new = renumbered(gv, *order)
    local = np.flatnonzero(new != gv).astype(np.int64)
    _cpp(comm).reorder(mesh, local, new[local])
    if log is not None:
        log('mesh: periodic face vertices renumbered in one order on every face')
    return mesh


def dual_graph_of(cells, comm):
    """`(rows, cols, offset)`: the dual graph of this rank's cells `cells` (n, 4) or (n, 3)
    of global vertex ids -- two cells adjacent when they share a facet, periodic images
    not --
    in ParMETIS's numbering (local cell i is offset + i, offsets in rank order), as an
    edge list (rows local, cols global). Faces are named by their sorted global vertex ids
    and paired within the rank first (`local_dual`, C++: a sort of one 64-bit key a face,
    the triples compared wherever keys meet), then the rest -- the faces on rank
    boundaries and the domain's -- through the rank a face hashes to. Collective."""
    from feluga.hdf5_rows import agreed, rank_of, route
    size, n = comm.size, len(cells)
    nf = np.shape(cells)[1] - 1                      # a facet's vertices
    offset = comm.exscan(n) or 0
    rows, cols, f, o = _graph_module(comm).local_dual(np.ascontiguousarray(cells, np.int64),
                                                  offset)
    rows, cols = [np.asarray(rows)], [np.asarray(cols)]
    f, o = np.asarray(f).reshape(-1, nf), np.asarray(o)
    # on one rank too: faces whose keys collided within it are paired here
    routed = route(comm, rank_of(f, size), np.concatenate([f, o[:, None]], 1))
    got, src = routed.received[0], np.repeat(np.arange(size), routed.recv_counts)
    k = np.lexsort(got[:, nf - 1::-1].T)
    g, s_ = got[k], src[k]
    same = np.all(g[1:, :nf] == g[:-1, :nf], axis=1)
    if agreed(comm, (same[1:] & same[:-1]).any()):
        raise RuntimeError('dual graph: a facet of three or more cells; the mesh is not a '
                           'manifold, and no rank goes on')
    m = np.nonzero(same)[0]
    # each pair's two cells told of each other, at their own ranks
    back = np.concatenate([np.stack([g[m, nf], g[m + 1, nf]], 1),
                           np.stack([g[m + 1, nf], g[m, nf]], 1)])
    e, = route(comm, np.concatenate([s_[m], s_[m + 1]]), back).received
    rows.append(e[:, 0] - offset)
    cols.append(e[:, 1])
    return np.concatenate(rows), np.concatenate(cols), offset


_PARMETIS_CODE = r"""
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <dolfin/mesh/Mesh.h>
#include <parmetis.h>
#include <dlfcn.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <vector>
namespace py = pybind11;
using namespace dolfin;
typedef Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1> IVec;
typedef Eigen::Matrix<std::int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> IMat;

// ParMETIS, opened here with RTLD_DEEPBIND rather than linked: libdolfin loads PT-SCOTCH's
// ParMETIS compatibility layer, whose ParMETIS_V3_PartKway (and the METIS it calls) would
// otherwise take the calls.
// DEEPBIND binds ParMETIS and its METIS to themselves, whatever was loaded first.
typedef int (*repart_fn)(idx_t*, idx_t*, idx_t*, idx_t*, idx_t*, idx_t*, idx_t*, idx_t*,
                         idx_t*, idx_t*, real_t*, real_t*, real_t*, idx_t*, idx_t*, idx_t*,
                         MPI_Comm*);
typedef int (*kway_fn)(idx_t*, idx_t*, idx_t*, idx_t*, idx_t*, idx_t*, idx_t*, idx_t*,
                       idx_t*, real_t*, real_t*, idx_t*, idx_t*, idx_t*, MPI_Comm*);
// PETSc's own build first ($PETSC_DIR/$PETSC_ARCH/lib, the images' --download-parmetis,
// not on the loader's path there), then the system's.
static void* lib()
{
  static void* h = nullptr;
  std::vector<std::string> names;
  const char* dir = getenv("PETSC_DIR");
  const char* arch = getenv("PETSC_ARCH");
  if (dir && arch)
    names.push_back(std::string(dir) + "/" + arch + "/lib/libparmetis.so");
  for (const char* name : {"libparmetis.so", "libparmetis.so.4.0", "libparmetis.so.4"})
    names.push_back(name);
  if (!h)
    for (const std::string& name : names)
      if ((h = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND)))
        break;
  if (!h)
    throw std::runtime_error(std::string("ParMETIS: cannot open libparmetis: ") + dlerror());
  return h;
}

// Each local vertex's rank from ParMETIS on a graph (CSR, rows local, columns in the
// rank-offset numbering `vtxdist`): AdaptiveRepart from the current partition, weighing the
// communication a cut costs against a vertex's move by `itr`; or PartKway from scratch.
// `weighted`: `vwgt` is each vertex's weight, and its size when it moves. The current
// partition is each rank's own vertices (ParMETIS's coupled default), or with `uncoupled`
// `current`, each vertex's part wherever the graph has put it.
std::vector<int> partition(const Mesh& mesh, Eigen::Ref<const IVec> vtxdist,
                           Eigen::Ref<const IVec> xadj, Eigen::Ref<const IVec> adjncy,
                           bool weighted, Eigen::Ref<const IVec> vwgt, bool uncoupled,
                           Eigen::Ref<const IVec> current, bool adaptive, double itr,
                           double imbalance)
{
  MPI_Comm comm = mesh.mpi_comm();
  int size; MPI_Comm_size(comm, &size);
  // a cell's number in the graph (vtxdist, adjncy) is global: past idx_t's range it would
  // wrap silently. Every rank holds the same vtxdist, so every rank throws together
  if (vtxdist(vtxdist.size() - 1) > (std::int64_t)std::numeric_limits<idx_t>::max())
    throw std::runtime_error("ParMETIS: " + std::to_string(vtxdist(vtxdist.size() - 1))
                             + " cells, past this ParMETIS's " + std::to_string(8 * sizeof(idx_t))
                             + "-bit idx_t: build it (and METIS) with IDXTYPEWIDTH 64");
  std::vector<idx_t> vd(vtxdist.data(), vtxdist.data() + vtxdist.size());
  std::vector<idx_t> xa(xadj.data(), xadj.data() + xadj.size());
  std::vector<idx_t> ad(adjncy.data(), adjncy.data() + adjncy.size());
  if (ad.empty()) ad.push_back(0);                // a valid pointer for a rank with no edges
  const std::size_t n = xa.size() - 1;
  std::vector<idx_t> vw(vwgt.data(), vwgt.data() + vwgt.size());
  if (weighted && vw.size() != n)
    throw std::runtime_error("ParMETIS: a weight a vertex, not " + std::to_string(vw.size()));
  if (weighted)
  {
    // the weights' total is held in idx_t too: a coarse graph weighed by its descendants
    // (Families) can pass it with few vertices. Summed over every rank, so all throw
    std::int64_t mine = 0, total = 0;          // from the 64-bit input, before idx_t
    for (Eigen::Index k = 0; k < vwgt.size(); ++k)
      mine += vwgt(k);
    MPI_Allreduce(&mine, &total, 1, MPI_INT64_T, MPI_SUM, comm);
    if (total > (std::int64_t)std::numeric_limits<idx_t>::max())
      throw std::runtime_error("ParMETIS: vertex weights summing to " + std::to_string(total)
                               + ", past this ParMETIS's " + std::to_string(8 * sizeof(idx_t))
                               + "-bit idx_t: build it (and METIS) with IDXTYPEWIDTH 64");
  }
  if (vw.empty()) vw.push_back(1);                // likewise, for a rank with no vertices
  idx_t* w = weighted ? vw.data() : nullptr;
  idx_t wgtflag = weighted ? 2 : 0, numflag = 0, ncon = 1, nparts = size, edgecut = 0;
  std::vector<real_t> tpwgts(nparts, 1.0 / nparts);
  real_t ubvec = imbalance, ritr = itr;
  idx_t options[4] = {0, 0, 0, 0};
  std::vector<idx_t> part(n > 0 ? n : 1);
  if (uncoupled)
  {
    if ((std::size_t) current.size() != n)
      throw std::runtime_error("ParMETIS: a current part a vertex, not "
                               + std::to_string(current.size()));
    std::copy(current.data(), current.data() + n, part.begin());
    options[0] = 1;
    options[3] = PARMETIS_PSR_UNCOUPLED;
  }
  int rc;
  if (adaptive)
  {
    auto f = (repart_fn)dlsym(lib(), "ParMETIS_V3_AdaptiveRepart");
    if (!f)
      throw std::runtime_error("ParMETIS: no ParMETIS_V3_AdaptiveRepart in the library");
    rc = f(vd.data(), xa.data(), ad.data(), w, w, nullptr, &wgtflag, &numflag,
           &ncon, &nparts, tpwgts.data(), &ubvec, &ritr, options, &edgecut, part.data(),
           &comm);
  }
  else
  {
    auto f = (kway_fn)dlsym(lib(), "ParMETIS_V3_PartKway");
    if (!f)
      throw std::runtime_error("ParMETIS: no ParMETIS_V3_PartKway in the library");
    rc = f(vd.data(), xa.data(), ad.data(), w, nullptr, &wgtflag, &numflag, &ncon,
           &nparts, tpwgts.data(), &ubvec, options, &edgecut, part.data(), &comm);
  }
  if (rc != METIS_OK)
    throw std::runtime_error("ParMETIS failed");
  return std::vector<int>(part.begin(), part.begin() + n);
}

static inline std::uint64_t mix(std::uint64_t x)
{
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// `a` sorted as std::sort sorts it, when the second members are distinct and ascending:
// a stable radix sort on the first, 16 bits a pass, the four histograms counted in one
// sweep.
static void radix_sort(std::vector<std::pair<std::uint64_t, std::int64_t>>& a)
{
  const std::size_t n = a.size();
  if (n < 4096)
  {
    std::sort(a.begin(), a.end());
    return;
  }
  std::vector<std::size_t> count(4 << 16, 0);
  for (const auto& p : a)
    for (int d = 0; d < 4; ++d)
      ++count[(d << 16) + ((p.first >> (16 * d)) & 0xffff)];
  std::vector<std::pair<std::uint64_t, std::int64_t>> b(n);
  for (int d = 0; d < 4; ++d)
  {
    std::size_t* c = &count[d << 16];
    std::size_t sum = 0;
    for (std::size_t k = 0; k < (1 << 16); ++k)
    {
      const std::size_t m = c[k];
      c[k] = sum;
      sum += m;
    }
    for (const auto& p : a)
      b[c[(p.first >> (16 * d)) & 0xffff]++] = p;
    a.swap(b);
  }
}

// The rank's own half of the dual graph: its faces (sorted global vertex ids) keyed by a
// 64-bit hash and sorted, faces with equal keys compared by their vertices. Returns
// (rows, cols) for the pairs within the rank -- rows local, cols offset + local -- and
// the faces left alone, (vertices, cell offset + local), for the exchange across ranks;
// faces whose keys collide are left alone too, and the exchange pairs them.
py::tuple local_dual(Eigen::Ref<const IMat> cells, std::int64_t offset)
{
  const std::int64_t n = cells.rows();
  const int nv = cells.cols(), nf = nv - 1;     // a cell's facets, and a facet's vertices
  if (nv != 3 && nv != 4)
    throw std::runtime_error("local_dual: triangles or tetrahedra only");
  static const int drop4[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
  static const int drop3[3][3] = {{1, 2, 0}, {0, 2, 0}, {0, 1, 0}};
  auto tri = [&](std::int64_t f, std::int64_t* t) {
    const std::int64_t c = f / nv;
    for (int j = 0; j < nf; ++j)
      t[j] = cells(c, nv == 4 ? drop4[f % nv][j] : drop3[f % nv][j]);
    std::sort(t, t + nf);
  };
  auto same = [&](const std::int64_t* t, const std::int64_t* u) {
    for (int j = 0; j < nf; ++j)
      if (t[j] != u[j]) return false;
    return true;
  };
  std::vector<std::pair<std::uint64_t, std::int64_t>> key(nv * n);
  std::int64_t t[3], u[3];
  for (std::int64_t f = 0; f < nv * n; ++f)
  {
    tri(f, t);
    std::uint64_t k = mix(t[0]);
    for (int j = 1; j < nf; ++j) k = mix(k ^ t[j]);
    key[f] = {k, f};
  }
  radix_sort(key);
  std::vector<std::int64_t> rows, cols, lone_t, lone_c;
  rows.reserve(4 * n); cols.reserve(4 * n);
  for (std::size_t a = 0; a < key.size();)
  {
    std::size_t b = a + 1;
    while (b < key.size() && key[b].first == key[a].first) ++b;
    if (b - a == 2)
    {
      tri(key[a].second, t); tri(key[a + 1].second, u);
      if (same(t, u))
      {
        const std::int64_t p = key[a].second / nv, q = key[a + 1].second / nv;
        rows.push_back(p); cols.push_back(offset + q);
        rows.push_back(q); cols.push_back(offset + p);
        a = b;
        continue;
      }
    }
    // otherwise -- one face, or faces whose keys collide -- they go to the exchange,
    // which pairs faces by their vertices and nothing else
    for (std::size_t k = a; k < b; ++k)
    {
      tri(key[k].second, t);
      lone_t.insert(lone_t.end(), t, t + nf);
      lone_c.push_back(offset + key[k].second / nv);
    }
    a = b;
  }
  auto arr = [](const std::vector<std::int64_t>& v) {
    return py::array_t<std::int64_t>(v.size(), v.data()); };
  return py::make_tuple(arr(rows), arr(cols), arr(lone_t), arr(lone_c));
}

PYBIND11_MODULE(SIGNATURE, m)
{
  m.def("partition", &partition);
  m.def("local_dual", &local_dual);
  m.attr("IDX_BITS") = 8 * sizeof(idx_t);
}
"""

_PARMETIS = [None]


def _graph_module(comm=None):
    """The compiled ParMETIS and dual-graph helper, once, built on rank 0 of `comm`
    (None: dolfin's world; `jit.dolfin_module`, collective then)."""
    if _PARMETIS[0] is None:
        from feluga.jit import dolfin_module
        _PARMETIS[0] = dolfin_module(_PARMETIS_CODE, comm, "feluga.periodic_partition "
                                     "ParMETIS", libraries=['dl'])
    return _PARMETIS[0]

#: ParMETIS's balance tolerance: the busiest rank's cells at most this times the mean
IMBALANCE = 1.02
#: AdaptiveRepart's ratio of a cut's communication to a cell's move (ParMETIS recommends
#: 1000: one repartition per many solver iterations)
ITR = 1000.0


def parmetis_partition(mesh, adaptive=True):
    """Each owned local cell's rank from ParMETIS on its dual graph: `AdaptiveRepart` from
    the current partition, or `PartKway` from scratch. Collective."""
    gv = np.asarray(mesh.topology().global_indices(0), dtype=np.int64)
    cells = mesh.cells()[:_owned(mesh)]
    return _parmetis(mesh, dual_csr(np.ascontiguousarray(gv[cells]), mesh.mpi_comm()),
                     adaptive)


def dual_csr(cells, comm):
    """`dual_graph_of` as ParMETIS takes it, `(xadj, adjncy)`: each local cell's
    neighbours in the rank-offset numbering, in order. Each edge packed into one int64
    (row, column) that sorts in the edges' order, so the edge list goes before the CSR is
    made and the sort is of one key, not two; a lexsort where the two do not fit 63 bits.
    Collective."""
    from mpi4py import MPI
    rows, cols, _ = dual_graph_of(cells, comm)
    n = len(cells)
    bits = int(comm.allreduce(int(cols.max(initial=0)), op=MPI.MAX)).bit_length()
    if int(n).bit_length() + bits > 63:
        order = np.lexsort((cols, rows))
        xadj = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))].astype(np.int64)
        return xadj, np.ascontiguousarray(cols[order], dtype=np.int64)
    key = (rows.astype(np.int64) << bits) | cols
    rows = cols = None
    key.sort()
    xadj = np.r_[0, np.cumsum(np.bincount(key >> bits, minlength=n))].astype(np.int64)
    np.bitwise_and(key, (1 << bits) - 1, out=key)
    return xadj, key


def _parmetis(like, csr, adaptive):
    """ParMETIS on a dual graph `(xadj, adjncy)` (`dual_csr`); `like` any dolfin Mesh on
    the communicator (its `mpi_comm` is what the C++ side takes)."""
    comm = like.mpi_comm()
    xadj, adjncy = csr
    vtxdist = np.r_[0, np.cumsum(comm.allgather(len(xadj) - 1))].astype(np.int64)
    none = np.zeros(0, np.int64)
    return np.asarray(_graph_module(comm).partition(like, vtxdist, xadj, adjncy, False, none,
                                                False, none, bool(adaptive), ITR, IMBALANCE),
                      dtype=np.int64)


class Families:
    """A coarse mesh's dual graph, to partition a mesh refined from it by family: ParMETIS
    `AdaptiveRepart` on the coarse cells, each weighed by its descendants, and every
    refined cell to its coarse ancestor's part (`partition`). The graph is the coarse
    mesh's size whatever the refinement has made of it, and the same every pass: built once,
    its vertices the coarse file's rows in blocks. Collective."""

    def __init__(self, mesh_file, comm):
        import h5py
        from feluga.hdf5_rows import block_edges
        path, topo, _, ids = _mesh_datasets(mesh_file)
        self.path, self.ids = path, ids
        with h5py.File(path, 'r') as h:
            self.edges = block_edges(h[topo].shape[0], comm.size)
            a, b = int(self.edges[comm.rank]), int(self.edges[comm.rank + 1])
            cells = np.asarray(h[topo][a:b], dtype=np.int64)
        self.xadj, self.adjncy = dual_csr(cells, comm)

    def partition(self, like, ancestors):
        """Each local cell's rank, `ancestors` its coarse cell (a row of the coarse file):
        the coarse cells' parts from ParMETIS, each weighed by its descendants and starting
        from the rank holding most of them; `like` any mesh on the communicator.
        Collective."""
        from feluga.hdf5_rows import lookup, to_owners
        comm = like.mpi_comm()
        lo, hi = int(self.edges[comm.rank]), int(self.edges[comm.rank + 1])
        anc, count = np.unique(np.asarray(ancestors, dtype=np.int64), return_counts=True)
        idx, held = to_owners(comm, self.edges, anc,
                              np.stack([count, np.full(len(anc), comm.rank)], 1))
        weight = np.bincount(idx - lo, held[:, 0], minlength=hi - lo).astype(np.int64)
        # each coarse cell starts where most of its descendants are (all of them, once a
        # family partition has placed them): ties to the lowest rank
        current = np.full(hi - lo, comm.rank, np.int64)
        k = np.lexsort((held[:, 1], -held[:, 0], idx))
        first = np.r_[True, idx[k][1:] != idx[k][:-1]]
        current[idx[k][first] - lo] = held[k][first, 1]
        part = np.asarray(_graph_module(comm).partition(
            like, self.edges, self.xadj, self.adjncy, True, weight, True, current, True, ITR,
            IMBALANCE), dtype=np.int64)
        return lookup(comm, self.edges, part, np.asarray(ancestors, dtype=np.int64))

    def partition_by_id(self, like, ancestors):
        """`partition` with `ancestors` the coarse cells' global ids, found as rows of the
        coarse file (a file written under MPI need not hold its cells in id order).
        Collective."""
        from feluga.hdf5_rows import rows_of_labels
        anc = np.asarray(ancestors, dtype=np.int64)
        rows = anc if self.ids is None else rows_of_labels(self.path, self.ids, anc,
                                                           like.mpi_comm())
        return self.partition(like, rows)


def _box(x, L, comm, gdim):
    """`(L, side)`: the box's upper corner as an array -- None means the coordinates'
    largest values (the repair looks at the upper faces alone) -- and the largest side of
    the coordinates' extent, which scales the face tolerance wherever the box is."""
    lo, hi = extent(x, comm, gdim)
    return (hi if L is None else np.asarray(L, float)), float(np.max(hi - lo))


def _moves(mesh, L, periodic, comm, log, owner, tol=None):
    """`(moves, moved)`: the cells of this rank the repair moves, as rows (global cell
    id, from rank, to rank), from `owner` (each owned local cell's proposed rank), and
    how many it moves over all ranks."""
    x = mesh.coordinates()
    L, side = _box(x, L, comm, mesh.geometry().dim())
    vmask = upper_mask(x, L, periodic, _face_tol(side, tol))
    tdim = mesh.topology().dim()
    own = _owned(mesh)
    cells = np.asarray(mesh.cells(), np.int64).reshape(-1, tdim + 1)[:own]
    cmask = vmask[cells]
    gv = np.asarray(mesh.topology().global_indices(0), dtype=np.int64)
    gc = np.asarray(mesh.topology().global_indices(tdim), dtype=np.int64)[:own]
    return _layer_moves(comm, gc, gv[cells], cmask, owner, log)


def _layer_moves(comm, gc, gcells, cmask, owner, log):
    """`_moves` from arrays: each local cell's global id, its global vertex ids (four, or
    three on a triangle mesh), their upper-face masks (`upper_mask`) and its proposed
    rank.

    Only the layer -- the cells with a vertex on an upper periodic face, ~1 % of the
    mesh -- takes part: every facet that matters contains an upper-face vertex, so all
    of its cells are in the layer, and the repair on the layer alone is exact. Vertices
    are named by their global index, which every rank agrees on. The repair is
    distributed (`_repair_rows`): no rank holds more than its share of the layer.
    """
    from mpi4py import MPI
    nv = np.shape(gcells)[1]
    cmask = np.asarray(cmask, np.uint8).reshape(-1, nv)
    layer = np.nonzero((cmask > 0).any(1))[0]
    owner = np.asarray(owner, np.int64)[layer]
    fixed, _ = _repair_rows(comm, np.asarray(gcells, np.int64).reshape(-1, nv)[layer],
                            cmask[layer], owner)
    m = np.nonzero(fixed != owner)[0]
    moves = np.stack([np.asarray(gc, np.int64)[layer][m], owner[m], fixed[m]], 1)
    n_moved = comm.allreduce(len(m), op=MPI.SUM)
    n_layer = comm.allreduce(len(layer), op=MPI.SUM)
    if comm.rank == 0:
        log('periodic partition: {} cells moved of {} touching an upper face'
            .format(n_moved, n_layer))
    return moves, n_moved


def _apply_moves(gc, part, moves):
    """`part` (each local cell's rank) with the moves `(global id, from, to)` of the
    cells this rank holds."""
    part = np.array(part, dtype=np.int64)
    if len(moves):
        by_id = moves[np.argsort(moves[:, 0])]
        mine = np.isin(gc, by_id[:, 0])
        part[mine] = by_id[np.searchsorted(by_id[:, 0], gc[mine]), 2]
    return part


def repaired_partition(mesh, part, L, periodic, comm, log=print, tol=None):
    """`part` (each owned local cell's rank) with the repair's moves applied: a partition
    the periodic dofmap cannot get wrong, decided before anything is built. `tol`: how
    near an upper face a vertex is on it, the constraint's own tolerance (default
    `FACE_RTOL` times the box's largest side). Collective."""
    own = _owned(mesh)
    part = np.asarray(part)[:own]
    moves, moved = _moves(mesh, L, periodic, comm, log, part, tol)
    gc = np.asarray(mesh.topology().global_indices(mesh.topology().dim()),
                    dtype=np.int64)[:own]
    return _apply_moves(gc, part, moves), moved


def repaired(mesh, L, periodic, comm, log=print, tol=None):
    """A distributed mesh whose partition the periodic dofmap cannot get wrong.

    Returned as it is when no cell needs moving, which is the usual case. Otherwise it
    is built again in memory with the moved cells on their new ranks (`rebuild`). No rank
    ever holds the whole mesh. Any rank-local map onto `mesh` -- a parent-cell chain --
    does not survive a move; global cell ids do. `tol` as `repaired_partition`'s.
    """
    if comm.size == 1:
        return mesh
    part, moved = repaired_partition(mesh, np.full(_owned(mesh), comm.rank), L,
                                     periodic, comm, log, tol)
    return rebuild(mesh, part) if moved else mesh


def read_partitioned(mesh_file, L, periodic, comm, log=print, tol=None, families=None):
    """A mesh file read in blocks and distributed by ParMETIS, dolfin's partitioner never
    run: each rank reads a contiguous block of the cells and of the vertex rows (h5py),
    the dual graph is built from the cells (`dual_graph_of`), ParMETIS `PartKway`
    partitions it from scratch, the periodic repair moves what it must in that partition
    (the layer's upper-face masks fetched from the vertex blocks, `_layer_moves`), and
    dolfin builds the mesh once with it (`build_distributed_mesh`, as `rebuild`). A
    cell's global id is the file's (its `cell_indices`, or its row), a vertex's its row,
    as dolfin's own readers give them. `L` None is the coordinates' extent. Collective;
    under MPI only.

    `families(like, ids, comm)`, given, partitions it instead: each of this rank's cells
    `ids` (global cell ids) to the rank it returns, e.g. its coarse ancestor's part from
    `Families`, which spares ParMETIS a refined mesh's own dual graph."""
    import dolfin as df
    import h5py
    from feluga.hdf5_rows import block_edges, lookup
    path, topo_name, coords_name, ids_name = _mesh_datasets(mesh_file)
    with h5py.File(path, 'r') as h:
        n_c, n_v = h[topo_name].shape[0], h[coords_name].shape[0]
        ce, ve = block_edges(n_c, comm.size), block_edges(n_v, comm.size)
        a, b = int(ce[comm.rank]), int(ce[comm.rank + 1])
        cells = np.asarray(h[topo_name][a:b], dtype=np.int64)
        ids = (np.arange(a, b, dtype=np.int64) if ids_name is None
               else np.asarray(h[ids_name][a:b], dtype=np.int64))
        lo, hi = int(ve[comm.rank]), int(ve[comm.rank + 1])
        x = np.ascontiguousarray(h[coords_name][lo:hi], dtype=np.float64)
        gdim = h[coords_name].shape[1]
    like = df.Mesh(comm)
    if families is None:
        part = _parmetis(like, dual_csr(cells, comm), adaptive=False)
    else:
        part = np.asarray(families(like, ids, comm), dtype=np.int64)
    L, side = _box(x, L, comm, gdim)
    vmask = upper_mask(x, L, periodic, _face_tol(side, tol))
    cmask = lookup(comm, ve, vmask, cells.reshape(-1)).reshape(cells.shape)
    part = _apply_moves(ids, part, _layer_moves(comm, ids, cells, cmask, part, log)[0])
    data = _cpp(comm).local_data(like, cells, ids, x, lo, n_v, n_c, part.astype(np.int32))
    cells = ids = x = cmask = vmask = part = None       # dolfin's copy alone through the build
    out = df.Mesh(comm)
    _cpp(comm).build(out, data)
    data = None
    log('mesh: partitioned by ParMETIS for {} ranks{}'.format(
        comm.size, "" if families is None else ", by family"))
    return out


def read_mesh(mesh_file, L, periodic, comm, log=print, tol=None, families=None):
    """The mesh, distributed so that the periodic dofmap pairs every face entity.

    `mesh_file` is an XDMF mesh (the meshers') or a dolfin HDF5 mesh (`mesh.h5`,
    `refined_mesh.h5`), whose global cell ids are kept. `L` is the box's upper corner;
    None takes the coordinates' largest values.
    Under MPI read in blocks, partitioned by ParMETIS and repaired before the one build
    (`read_partitioned`, by `families` if given); serially
    dolfin's plain read, the defect needing more than one rank.
    """
    import dolfin as df
    periodic = tuple(bool(p) for p in periodic)
    if comm.size > 1:
        return read_partitioned(mesh_file, L, periodic, comm, log, tol, families)
    mesh = df.Mesh(comm)                       # comm's, not the world's
    if mesh_file.endswith('.xdmf'):
        with df.XDMFFile(comm, mesh_file) as f:
            f.read(mesh)
    else:
        with df.HDF5File(comm, mesh_file, 'r') as h:
            h.read(mesh, 'mesh', False)
    return mesh


def carry_by_id(old, new, cells=(), vertices=()):
    """Arrays that follow a mesh through `rebuild` / `repartition`: `cells` one row per
    local cell of `old`, `vertices` one per local vertex (None passes through), returned
    on `new`'s local cells and vertices, matched by global id -- which a rebuild keeps.
    Each kind is packed into one int64 table (float64 and uint64 bit for bit, bools as
    0/1) and moved in one exchange (`hdf5_rows.move_rows`). Collective."""
    top = old.topology()
    tdim = top.dim()
    return _carry(old.mpi_comm(), (old.num_entities_global(tdim), old.num_entities_global(0)),
                  (np.asarray(top.global_indices(tdim), dtype=np.int64),
                   np.asarray(top.global_indices(0), dtype=np.int64)), new, cells, vertices)


def _carry(comm, n, ids, new, cells, vertices):
    """`carry_by_id` from the global counts `n` and ids `ids` (cells, vertices) of the
    mesh the arrays were on."""
    from feluga.hdf5_rows import as_rows, move_rows

    def move(k, dim, arrays):
        after = np.asarray(new.topology().global_indices(dim), dtype=np.int64)
        keep = [a for a in arrays if a is not None]
        if not keep:
            return tuple(arrays)
        cols = [np.ascontiguousarray(as_rows(a)) for a in keep]
        for c in cols:
            # a column a value: anything narrower than int64 would shift the columns after it
            if c.dtype != bool and c.dtype.itemsize != 8:
                raise TypeError("carry_by_id: a {} array; only 8-byte dtypes and bools are "
                                "carried".format(c.dtype))
        table = np.concatenate([c.astype(np.int64) if c.dtype == bool else c.view(np.int64)
                                for c in cols], axis=1)
        got = move_rows(comm, n[k], ids[k], table, after)
        out, at = [], 0
        for a, c in zip(keep, cols):
            w = c.shape[1]
            part = np.ascontiguousarray(got[:, at:at + w])
            at += w
            part = part.astype(bool) if c.dtype == bool else part.view(c.dtype)
            out.append(part.reshape((len(after),) + np.asarray(a).shape[1:]))
        it = iter(out)
        return tuple(None if a is None else next(it) for a in arrays)
    return move(0, new.topology().dim(), tuple(cells)), move(1, 0, tuple(vertices))


def repartition(mesh, L, periodic, comm, log=print):
    """The mesh rebalanced in memory, nothing written: `repartition_plan`, built -- or
    `mesh` itself when there is nothing to move. Global cell and vertex ids are kept; any
    rank-local map onto `mesh` -- a parent-cell chain -- does not survive it. Collective."""
    plan = repartition_plan(mesh, L, periodic, comm, log)
    return mesh if plan is None else plan.build()


def repartition_plan(mesh, L, periodic, comm, log=print, propose=None):
    """The mesh's rebalance decided, not built (`Rebuild`): ParMETIS `AdaptiveRepart` from
    its current partition, or `propose(mesh)` (each local cell's rank: `Families.partition`),
    and the periodic repair applied to that partition -- or None, when the busiest rank is
    already within ParMETIS's tolerance (`IMBALANCE`) or no cell moves. Collective."""
    from mpi4py import MPI
    if comm.size == 1:
        return None
    # within ParMETIS's own tolerance there is nothing to rebalance: it would still move a
    # few hundred cells to polish the cut, and that costs a whole build
    n = _owned(mesh)
    if comm.allreduce(n, op=MPI.MAX) <= IMBALANCE * comm.allreduce(n, op=MPI.SUM) / comm.size:
        return None
    part = parmetis_partition(mesh) if propose is None else propose(mesh)
    part, _ = repaired_partition(mesh, part, L, periodic, comm, log)
    if not comm.allreduce(bool((part != comm.rank).any()), op=MPI.LOR):
        return None                       # balanced already: nothing to build
    return Rebuild(mesh, part)


def _nodes_a_cell(tdim, degree):
    """A Lagrange cell's nodes: its vertices, and for degree 2 its edge midpoints too."""
    return tdim + 1 if degree == 1 else (tdim + 1) * (tdim + 2) // 2


def check_pairing(W, L, periodic, comm, tol=None, lower=None):
    """Raise unless every face node of W carries its periodic class's one global dof.

    W is the Taylor-Hood mixed space; its velocity's first component and its pressure
    are checked, at vertices and edge midpoints on every periodic face. The box runs
    from `lower` (default the origin) to `L`.
    """
    tdim = W.mesh().topology().dim()
    _check(W.mesh(), [(W.sub(0).sub(0).dofmap(), _nodes_a_cell(tdim, 2)),
                      (W.sub(1).dofmap(), _nodes_a_cell(tdim, 1))],
           L, periodic, comm, 'the Stokes space', tol=tol, lower=lower)


def check_space_pairing(V, L, periodic, comm, what='the space', exempt=None, lower=None,
                        tol=None):
    """`check_pairing` for a Lagrange space, scalar or vector (its first component stands
    for the rest: the components share one dofmap layout), or a mixed space of such, each
    of its components checked (Taylor-Hood as [P2, P2, P2, P1] or [P2^3, P1]: the
    velocity's first component and the pressure). Degree 1 and 2 at vertices and edge
    midpoints; from degree 3 on at every node of the cells touching a face, where the
    element puts it (its dofs inside an edge are where dolfin can pair them swapped:
    `seam_order`).

    `exempt`, an (m, 3) array of this rank's node positions, is the cut exception: a class of identified face nodes may hold more than one dof when
    every node in it is exempt -- on a cut mesh's inlet or outlet, where the node the
    constraint maps them to is not in the mesh (a corner line's (L, L) and (L, 0) both
    map to (0, 0)), so dolfin leaves each its own dof."""
    tdim = V.mesh().topology().dim()
    low, high = [], []
    for dm, degree, element in _component_dofmaps(V):
        if degree <= 2:
            low.append((dm, _nodes_a_cell(tdim, degree)))
        else:
            high.append((dm, element))
    _check(V.mesh(), low, L, periodic, comm, what, exempt, tol=tol, lower=lower, high=high)


def _component_dofmaps(V):
    """(dofmap, degree, element) of each Lagrange component V's pairing is checked on: a
    scalar space's own, a vector space's first component's, a mixed space's components'
    (each by the same rule); none of a discontinuous or Real one, whose dofs a face does
    not share."""
    element = V.ufl_element()
    if element.family() in ('Discontinuous Lagrange', 'Real'):
        return []
    if element.family() == 'Mixed':
        return [d for i in range(V.num_sub_spaces()) for d in _component_dofmaps(V.sub(i))]
    W = V.sub(0) if V.num_sub_spaces() else V
    return [(W.dofmap(), element.degree(), W.element())]


def _pad3(x):
    """Points (rows) with three coordinates, a 2D mesh's with a zero third."""
    x = np.asarray(x, float)
    return np.hstack([x, np.zeros((len(x), 3 - x.shape[1]))])


def _check(mesh, dofmaps, L, periodic, comm, what, exempt=None, tol=None, lower=None,
           high=()):
    """Every face node, in every (dofmap, nodes a cell) given (degree 1 or 2) and every
    (dofmap, element) in `high` (any degree, its nodes where the element puts them), one
    dof per periodic class. Triangle and tetrahedron meshes; the box runs from `lower`
    (default the origin) to `L`."""
    from feluga.periodic import cell_dofs, on_planes
    x = _pad3(mesh.coordinates())
    nv = mesh.topology().dim() + 1
    cells = np.asarray(mesh.cells(), np.int64).reshape(-1, nv)
    L = np.array(_as3(L), float)
    lo = np.zeros(3) if lower is None else np.array(_as3(lower), float)
    periodic = _as3(periodic, False)
    tol = _face_tol(np.max(L - lo), tol)
    axes = [a for a in range(3) if periodic[a]]
    if not axes:
        return
    touching = np.nonzero(on_planes(x, lo, L, axes, tol)[cells].any(1))[0]
    # the nodes of every touching cell -- vertices, then edge midpoints in dolfin's
    # local edge order -- and which of them lie on a periodic face. Vectorised, with
    # the cells' dofs fetched in one compiled call (dolfin's Python has no bulk
    # accessor)
    xv = x[cells[touching]]
    edges = EDGES if nv == 4 else TRIANGLE_CELL_EDGES
    nodes = np.concatenate(
        [xv, np.stack([(xv[:, a] + xv[:, b]) / 2 for a, b in edges], 1)], 1)
    face = on_planes(nodes, lo, L, axes, tol)
    pos = nodes[face]
    dofs = []
    for dm, n in dofmaps:
        l2g = np.asarray(dm.tabulate_local_to_global_dofs(), dtype=np.int64)
        cd = cell_dofs(dm, touching, n, comm)
        g = np.full(face.shape, -1, np.int64)       # -1: no dof at this node (P1's edges)
        g[:, :n] = l2g[cd]
        dofs.append(g[face])
    dofs = np.stack(dofs, 1) if dofs else np.zeros((len(pos), 0), np.int64)
    if exempt is not None:
        exempt = _pad3(exempt)
    split = _split_classes(comm, pos, dofs, L, axes, tol, exempt, lower=lo) if dofmaps else 0
    for dm, element in high:
        # every node of every touching cell, where the element puts it: its nodes'
        # barycentric coordinates in the cells' local vertex order, which are the same in
        # every cell, read off the first one
        l2g = np.asarray(dm.tabulate_local_to_global_dofs(), dtype=np.int64)
        n = element.space_dimension()
        cd = cell_dofs(dm, touching, n, comm)
        hx = np.zeros((0, n, 3))
        if len(touching):
            import dolfin as df
            xn = _pad3(element.tabulate_dof_coordinates(df.Cell(mesh, int(touching[0]))))
            b = np.linalg.lstsq(np.c_[xv[0], np.ones(nv)].T, np.c_[xn, np.ones(n)].T,
                                rcond=None)[0].T          # (n, nv): xn = b @ xv[0]
            hx = np.einsum("nv,cvd->cnd", b, xv)
        hface = on_planes(hx.reshape(-1, 3), lo, L, axes, tol).reshape(hx.shape[:2])
        split += _split_classes(comm, hx[hface], l2g[cd][hface][:, None], L, axes, tol,
                                exempt, lower=lo)
    if split:
        raise PairingError(
            'the periodic constraint left {} face node classes of {} with more than one '
            "dof: dolfin's periodic dofmap broke the pairing, on this partition (degree 1 "
            'or 2 under MPI) or along face edges whose ends the two faces number in '
            'opposite orders (degree 3 and up: read the mesh with feluga.backend.dolfin.'
            'read_mesh_file, or `seam_ordered`). The solve would be wrong at those nodes; '
            'it is refused.'.format(split, what))


def _keys(pos, tol):
    """A node position as an integer key (rounded to the tolerance), the same on every
    rank for the same node."""
    return np.round(np.asarray(pos, float) / tol).astype(np.int64)


def _split_classes(comm, pos, dofs, L, axes, tol, exempt, lower=None):
    """How many periodic classes of face nodes carry more than one dof of some dofmap,
    and are not forgiven (every node of the class an exempt position), on every rank.

    No rank holds the face nodes: each rank's rows -- (the node's own key, its class's
    key, one dof a dofmap) -- are deduplicated, then judged where their class's key
    hashes to (`hdf5_rows.route`). With `exempt`, a row is first marked at the rank its
    own position's key hashes to, where the exempt positions are sent too."""
    from mpi4py import MPI
    from feluga.hdf5_rows import as_rows, rank_of, route
    size = comm.Get_size()
    img = np.array(pos, float).reshape(-1, 3)
    lo = np.zeros(3) if lower is None else np.asarray(lower, float)
    for a in axes:
        # a node on an upper face, taken down to its image on the lower one
        img[:, a] = np.where(np.abs(img[:, a] - L[a]) < tol, img[:, a] - (L[a] - lo[a]),
                             img[:, a])
    # every class key a node's image may round to (`near_keys`): partners whose images
    # differ by rounding share one, where a single rounding could part them across a
    # rounding boundary and hide their split; distinct nodes are far more than tol apart
    from feluga.hdf5_rows import near_keys
    cls, idx = near_keys(img / tol, 0.25)
    rows = np.concatenate([_keys(pos, tol).reshape(-1, 3)[idx], cls, as_rows(dofs)[idx]], 1)
    rows = rows[(rows[:, 6:] >= 0).any(1)] if rows.shape[1] > 6 else rows
    rows = unique_rows(rows)
    if exempt is None:
        ex = np.zeros(len(rows), np.int64)
    else:
        mine = _keys(exempt, tol).reshape(-1, 3)
        r_rows = route(comm, rank_of(rows[:, :3], size), rows)
        r_ex = route(comm, rank_of(mine, size), mine)
        got, ex_keys = r_rows.received[0], r_ex.received[0]
        flag = find_rows(got[:, :3], unique_rows(ex_keys)) >= 0
        rows, ex = got, flag.astype(np.int64)
    r = route(comm, rank_of(rows[:, 3:6], size), rows[:, 3:], ex)
    got, ex = r.received
    split = 0
    if len(got):
        order = np.lexsort(got[:, 2::-1].T)
        got, ex = got[order], ex[order]
        start = np.r_[True, np.any(got[1:, :3] != got[:-1, :3], axis=1)]
        cls = np.cumsum(start) - 1
        n_cls = int(cls[-1]) + 1
        forgiven = np.bincount(cls, weights=1 - ex, minlength=n_cls) == 0
        many = np.zeros(n_cls, bool)
        for j in range(got.shape[1] - 3):
            d = got[:, 3 + j]
            m = d >= 0
            pairs = unique_rows(np.stack([cls[m], d[m]], 1))
            many |= np.bincount(pairs[:, 0], minlength=n_cls) > 1
        split = int(np.count_nonzero(many & ~forgiven))
    return comm.allreduce(split, op=MPI.SUM)
