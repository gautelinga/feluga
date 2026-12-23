"""feluga.garbage on legacy dolfin: the PETSc objects Python derives from dolfin's (a
matrix's diagonal, a copy) are on the mesh's communicator, not COMM_WORLD; petsc4py
3.19 keeps them when dropped, on one rank as on two, until PETSc.garbage_cleanup on that
communicator. set_default_mesh records it, and collect_garbage then destroys them.

    python3 -m pytest tests/test_garbage_dolfin.py [-m mpi]
"""
import json
import os
import sys

import pytest

pytest.importorskip("dolfin")
pytestmark = [pytest.mark.dolfin]

from tests import support  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _run(tmp_path, ranks):
    out = tmp_path / "garbage.{}.json".format(ranks)
    support.run([sys.executable, os.path.join(HERE, "garbage_dolfin_worker.py"), str(out)],
                ranks, env={"PETSC_OPTIONS": "-malloc_debug"})
    return json.loads(out.read_text())


@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=pytest.mark.mpi)])
def test_dolfin_derived_objects_collected(tmp_path, ranks):
    r = _run(tmp_path, ranks)
    assert r["before_set_default_mesh_mb"] > 5.0, r    # kept...
    assert r["after_set_default_mesh_mb"] < 0.05, r    # ...until recorded


DROPPED = """
import gc
import dolfin
import feluga.backend.dolfin as B
for n in (8, 9, 10):
    mesh = dolfin.UnitSquareMesh(n, n)
    B.set_default_mesh(mesh)
    B.set_default_mesh(mesh)
    del mesh
    gc.collect()
    B.collect_garbage()
from feluga.garbage import _HELD
assert len(_HELD) == 3, len(_HELD)
"""


@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=pytest.mark.mpi)])
def test_a_mesh_dropped_after_it_was_recorded(ranks):
    """dolfin frees a mesh's communicator with it: collect_garbage must not touch that."""
    support.run([sys.executable, "-c", DROPPED], ranks)
