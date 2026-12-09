"""Run by tests/test_seam_order.py, serially or under `mpirun -n 3`; prints one RESULT line (JSON)
a mesh and degree.

`argv[1]` is a mesh file periodic along `argv[2]` (axes, e.g. "10" or "111") whose faces number
their vertices in different orders. Read as it is (feluga.periodic_partition.read_mesh), a
periodic CG space of the degree is checked (`check_periodic_pairing`) and a smooth periodic field
interpolated into it and into the same space without the constraint: paired right, the two are
one function (interpolation sets each node's value, and a periodic field's agree on partners), so
their largest difference at random points is round-off; then the same through `read_mesh_file`,
which numbers the face vertices in one order. Last, a periodic P2 field written (dolfin's layout)
on the mesh as read reads back on it, and is refused on the renumbered one: its face cells lay
their dofs out in another local order.
"""
import json
import sys

import numpy as np
import dolfin as df
from mpi4py import MPI

from feluga.backend.dolfin import check_periodic_pairing, read_mesh_file
from feluga.dolfin_layout import read_function, write_function
from feluga.periodic import periodic_box_from_bounds
from feluga.periodic_partition import PairingError, read_mesh

comm = MPI.COMM_WORLD
path, axes = sys.argv[1], tuple(c == "1" for c in sys.argv[2])


def bounds(mesh):
    x = mesh.coordinates()
    lo = np.min([v for v in comm.allgather(x.min(0) if len(x) else None) if v is not None], 0)
    hi = np.max([v for v in comm.allgather(x.max(0) if len(x) else None) if v is not None], 0)
    return lo, hi


def case(mesh, degree):
    lo, hi = bounds(mesh)
    d = len(lo)
    box = periodic_box_from_bounds({a: (lo[a], hi[a]) for a in range(d) if axes[a]})
    V = df.FunctionSpace(mesh, "CG", degree, constrained_domain=box)
    try:
        check_periodic_pairing(box, [V])
        refused = False
    except PairingError:
        refused = True
    k = ["2*pi*(x[%d]-%r)/%r" % (a, lo[a], hi[a] - lo[a]) for a in range(d)]
    expr = " + ".join("sin(%s + %d)*cos(%s)" % (k[a], a, k[(a + 1) % d]) for a in range(d))
    f = df.Expression(expr, degree=degree + 3)
    fh = df.interpolate(f, V)
    plain = df.interpolate(f, df.FunctionSpace(mesh, "CG", degree))
    rng = np.random.default_rng(1)
    pts = lo + (hi - lo) * rng.uniform(0.001, 0.999, (4000, d))
    tree = mesh.bounding_box_tree()
    e = np.full(len(pts), -1.0)
    for i, p in enumerate(pts):
        P = df.Point(*p)
        if tree.compute_first_entity_collision(P) < mesh.num_cells():
            e[i] = abs(fh(P) - plain(P))
    return dict(refused=refused, diff=float(np.max(comm.allgather(e))))


def checkpoint(raw, ordered, ckpt):
    """A periodic P2 field written on the mesh as read (dolfin's layout), read back on it and
    on the renumbered mesh: (largest error read back, whether the renumbered read refused)."""
    out = []
    for mesh in (raw, ordered):
        lo, hi = bounds(mesh)
        d = len(lo)
        box = periodic_box_from_bounds({a: (lo[a], hi[a]) for a in range(d) if axes[a]})
        V = df.FunctionSpace(mesh, "CG", 2, constrained_domain=box)
        f = df.Expression(" + ".join("sin(2*pi*(x[%d]-%r)/%r + %d)" % (a, lo[a], hi[a] - lo[a], a)
                                     for a in range(d)), degree=5)
        out.append((V, f))
    (V, f), (Vo, _) = out
    write_function(ckpt, df.interpolate(f, V), "u", mode="w")
    back = read_function(ckpt, df.Function(V), "u")
    err = comm.allreduce(float(np.abs(back.vector().get_local()
                                      - df.interpolate(f, V).vector().get_local()).max()), MPI.MAX)
    try:
        read_function(ckpt, df.Function(Vo), "u")
        refused = False
    except ValueError:
        refused = True
    return dict(err=err, refused=refused)


raw, ordered = read_mesh(path, None, axes, comm), read_mesh_file(path, periodic=axes)
for name, mesh in (("as read", raw), ("read_mesh_file", ordered)):
    for degree in (2, 3):
        r = case(mesh, degree)
        if comm.rank == 0:
            print("RESULT " + json.dumps(dict(read=name, degree=degree, **r)), flush=True)
r = checkpoint(raw, ordered, path + ".u.h5")
if comm.rank == 0:
    print("RESULT " + json.dumps(dict(read="checkpoint", degree=2, **r)), flush=True)
