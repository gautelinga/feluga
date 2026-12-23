"""Run by tests/test_seam_order.py, serially or under `mpirun -n k`: a periodic P2 field on a mesh
file whose faces number their vertices in different orders, read by backend `argv[1]` with the
faces renumbered and without, written to (`argv[2]` "write") or read back from (a backend's
name, whose file it is) checkpoints in the mesh's folder.

    [mpirun -n k] python3 tests/seam_backends_worker.py dolfin|dolfinx write|dolfin|dolfinx MESH AXES

Reading prints one RESULT line (JSON): by "read on, written on", the largest error or "refused".
"""
import json
import sys

import numpy as np

import feluga.backend

name, job, path, axes = sys.argv[1], sys.argv[2], sys.argv[3], tuple(c == "1" for c in sys.argv[4])
B = feluga.backend.load(name)       # before mpi4py, which would finalize MPI before dolfin's
from mpi4py import MPI  # noqa: E402    objects are freed

comm = MPI.COMM_WORLD
upper = (2.0, 1.0) if len(axes) == 2 else (1.0, 1.0, 1.0)
out = {}
for renumber in (True, False):
    mesh = B.read_mesh_file(path, periodic=axes, renumber=renumber)
    V = B.FunctionSpace(mesh, "CG", 2, constrained_domain=B.PeriodicBox(
        {a: (0.0, upper[a]) for a in range(len(axes)) if axes[a]}))
    f = " + ".join("sin(2*pi*x[{0}]/{1} + {0})".format(a, upper[a]) for a in range(len(axes)))
    u = B.interpolate(B.Expression(f + " + x[1]*(1 - x[1])", degree=2), V)
    if job == "write":
        B.write_function_h5("{}.{}.{}.h5".format(path, name, renumber), u, "u", "w")
        continue
    for written in (True, False):
        v = B.Function(V)
        try:
            B.read_function_h5("{}.{}.{}.h5".format(path, job, written), v, "u")
            d = np.abs(v.vector().get_local() - u.vector().get_local()).max(initial=0.0)
            res = comm.allreduce(float(d), MPI.MAX)
        except ValueError:
            res = "refused"
        out["{}, {}".format(renumber, written)] = res
if comm.rank == 0 and job != "write":
    print("RESULT " + json.dumps(out), flush=True)
