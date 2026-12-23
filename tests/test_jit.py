"""`feluga.jit`: dolfin's compile_cpp_code on a communicator smaller than MPI's world,
built on its rank 0 and loaded on every rank of it, and a build that fails raising on
every rank of it (dolfin's own waits for the whole world, and hangs there); dijitso's
cache written by several jobs at once.

    python3 -m pytest tests/test_jit.py
"""
import sys

import pytest

from tests import support

pytestmark = [pytest.mark.dolfin]

SUBSET = r"""
import os
from mpi4py import MPI
from feluga.jit import dolfin_module
comm = MPI.COMM_WORLD
sub = comm.Split(int(comm.rank < 2), comm.rank)
CODE = '''
#include <pybind11/pybind11.h>
int answer() { return %d; }
PYBIND11_MODULE(SIGNATURE, m) { m.def("answer", &answer); }
'''
if comm.rank < 2:
    print("ANSWER", comm.rank, dolfin_module(CODE % 42, sub, "test").answer(), flush=True)
    try:
        dolfin_module("this is not C++ SIGNATURE", sub, "a bad build")
    except RuntimeError as e:
        print("FAILED", comm.rank, "a bad build" in str(e), flush=True)
else:
    print("ANSWER", comm.rank, dolfin_module(CODE % 7, MPI.COMM_SELF, "test").answer(),
          flush=True)
comm.Barrier()
"""


@pytest.mark.mpi
def test_a_dolfin_module_built_on_part_of_the_ranks(tmp_path):
    """On three ranks, two compile one module on their own communicator and the third
    another alone, from an empty cache: each gets its module; a build that fails raises
    on both ranks of the two, naming what was built."""
    pytest.importorskip("dolfin")
    # in a folder of its own: dijitso leaves a failed build's sources in the working one
    proc = support.run([sys.executable, "-c", SUBSET], 3, timeout=600,
                       env={"DIJITSO_CACHE_DIR": str(tmp_path / "dijitso")},
                       cwd=str(tmp_path))
    lines = sorted(l for l in proc.stdout.splitlines() if l.startswith(("ANSWER", "FAILED")))
    assert lines == ["ANSWER 0 42", "ANSWER 1 42", "ANSWER 2 7", "FAILED 0 True",
                     "FAILED 1 True"], proc.stdout[-3000:] + proc.stderr[-3000:]


WRITERS = r"""
import multiprocessing as mp
import os
import sys
import feluga.backend.dolfin        # makes dijitso's cache safe
from dijitso.build import lockfree_move_file

def write(i, n, together, failed):
    for k in range(n):
        src, dst = "{}.src{}".format(k, i), "{}.so".format(k)
        with open(src, "w") as f:
            f.write(str(i) * 2000)
        together.wait()
        try:
            lockfree_move_file(src, dst)
            with open(dst) as f:
                first = f.read()
            together.wait()
            with open(dst) as f:    # whole, and never replaced
                assert f.read() == first == first[0] * 2000
        except Exception as e:
            failed.put("{}: {!r}".format(k, e))
            together.abort()
            return

if __name__ == "__main__":
    ctx = mp.get_context("fork")
    together, failed = ctx.Barrier(4), ctx.SimpleQueue()
    jobs = [ctx.Process(target=write, args=(i, 3000, together, failed)) for i in range(4)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    print("FAILED" if not failed.empty() else "STORED",
          failed.get() if not failed.empty() else len(os.listdir(".")))
"""


def test_jobs_storing_one_file_in_dijitsos_cache(tmp_path):
    """Four processes storing the same files at the same moment: none fails, the first
    file stays, whole, and nothing else is left (dijitso's own move fails a few times in
    a thousand)."""
    pytest.importorskip("dolfin")
    proc = support.run([sys.executable, "-c", WRITERS], timeout=300, cwd=str(tmp_path))
    assert proc.stdout.split() == ["STORED", "3000"], proc.stdout + proc.stderr[-3000:]


def test_a_file_system_without_hard_links(tmp_path, monkeypatch):
    """`install_file` renames instead, and still keeps a file that is there."""
    from feluga import jit

    def no_link(src, dst):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(jit.os, "link", no_link)
    for content in ("first", "second"):
        (tmp_path / "src").write_text(content)
        jit.install_file(str(tmp_path / "src"), str(tmp_path / "dst"))
    assert [p.name for p in tmp_path.iterdir()] == ["dst"]
    assert (tmp_path / "dst").read_text() == "first"
