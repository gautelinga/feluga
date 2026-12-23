"""Building a compiled extension once under MPI, without the ways that hang a job.

    path = on_rank0(comm, build, "what")    build() on rank 0, its result on every rank
    lib = on_every_rank(comm, load, "what") load() on every rank, all raising if one did
    path = install_dir(tmp, final)          a finished build moved into the cache
    mod = dolfin_module(code, comm, "what") dolfin.compile_cpp_code, built on rank 0
    mod = cppimport_module(path, name, comm) cppimport's build, on rank 0
    safe_dijitso_cache()                    dijitso's cache safe for jobs started at once

A rank-local `raise` before a collective is the shape that hangs: rank 0 fails to build
(no compiler on PATH, a cache folder it may not write) and leaves, while the others wait
in the broadcast for ever. Here whatever rank 0 raises is caught, broadcast as text and
raised on every rank; a load that fails on some rank (a file system that shows the new
library late) is agreed on, so every rank raises with it.

The cache is shared by concurrent jobs: a build goes into a fresh temporary folder next
to its final place and is renamed there when complete (atomic on one file system), so no
job loads a half-built library; a job that loses the race to the same folder uses the
winner's. Nothing is ever deleted. dijitso's cache, of dolfin's forms and modules, gets
the same from `safe_dijitso_cache`, which feluga.backend.dolfin and `dolfin_module` call.

Every rank loads what rank 0 built, so the caches must be on a file system all ranks
see (a home or project folder on a cluster, not a node's /tmp): feluga' own
(FELUGA_JIT_DIR), dijitso's for dolfin's JIT (DIJITSO_CACHE_DIR, else
~/.cache/dijitso) and, for cppimport, the folder of the C++ source. A rank that does not
see the build builds it again, which costs time, not correctness.

Used by feluga.dolfinx.refine (CMake), feluga.dolfinx.expression (the compiler), the
dolfin modules' `compile_cpp_code` (`dolfin_module`) and feluga.gradient
(`cppimport_module`).
"""
import os
import shutil
import time
import uuid


def on_rank0(comm, build, what):
    """`build()` on rank 0 of `comm` (every caller when `comm` is None or of one rank),
    its (picklable) result returned on every rank. If it raises, every rank raises the
    same kind of error (a builtin one; else RuntimeError), naming `what`. Collective."""
    result, error = None, None
    if comm is None or comm.rank == 0:
        try:
            result = build()
        except Exception as e:         # every rank must hear of it, not rank 0 alone
            kind = type(e) if type(e).__module__ == "builtins" else RuntimeError
            error = (kind, "{}: {}: {}".format(what, type(e).__name__, e))
    if comm is not None and comm.size > 1:
        result, error = comm.bcast((result, error), root=0)
    if error is not None:
        raise error[0](error[1])
    return result


def on_every_rank(comm, load, what, wait_for=None, timeout=30.0):
    """`load()` on every rank of `comm`; if any rank fails, every rank raises (the
    failing ranks with their error). `wait_for`: a path to wait up to `timeout` seconds
    for first, which a shared file system may show a moment after rank 0 wrote it.
    Collective."""
    from feluga.hdf5_rows import agreed
    if wait_for is not None:
        deadline = time.monotonic() + timeout
        while not os.path.exists(wait_for) and time.monotonic() < deadline:
            time.sleep(0.2)
    result, error = None, None
    try:
        result = load()
    except Exception as e:
        error = "{}: {}".format(type(e).__name__, e)
    if agreed(comm, error is not None):
        raise RuntimeError("{}: {}".format(
            what, error or "it failed on another rank (see that rank's error)"))
    return result


def install_dir(tmp, final):
    """Rename the finished build folder `tmp` to `final`, atomically; returns where the
    build now is: `final`, or -- when another job got there first, or a folder left by
    an older layout is in the way -- `final` if it holds a finished build (its `done`
    file) and else `tmp`, used where it is."""
    try:
        os.rename(tmp, final)
        return final
    except OSError:
        if os.path.exists(os.path.join(final, "done")):
            return final
        return tmp


def install_file(src, dst):
    """Move the finished file `src` to `dst`, atomically, unless `dst` is there already:
    then the first one stays (another job may have it loaded, and on NFS a replaced
    library is lost to the other nodes) and `src` is removed."""
    tmp = "{}.priv.{}".format(dst, uuid.uuid4().hex)
    shutil.move(src, tmp)              # onto dst's file system, under a name of its own
    try:
        os.link(tmp, dst)              # atomic, and refused where dst exists
    except FileExistsError:
        pass
    except OSError:                    # a file system without hard links
        if not os.path.exists(dst):
            os.replace(tmp, dst)
            return
    os.remove(tmp)


def safe_dijitso_cache():
    """Have dijitso store its files by `install_file`. Its own lockfree_move_file takes
    several steps, between which jobs that compile the same form at once can delete each
    other's file: one then stops with "Destination file should exist at this point!".
    For this process; again is harmless."""
    import dijitso.build
    import dijitso.system
    dijitso.system.lockfree_move_file = install_file
    dijitso.build.lockfree_move_file = install_file    # imported there by name


def dolfin_module(code, comm=None, what="dolfin.compile_cpp_code", **kwargs):
    """`dolfin.compile_cpp_code(code, **kwargs)`, built on rank 0 of `comm` and then
    loaded from the cache on every rank of it. dolfin's own compiles on rank 0 of its
    world and waits for the others there, whatever communicator the caller works on:
    on a smaller one it hangs. Here dolfin's compile runs without that wait (the
    function its MPI wrapper wraps), on `comm`'s rank 0 (`on_rank0`), and the load on
    every rank (`on_every_rank`). `comm` None is dolfin's world. Collective on `comm`."""
    import dolfin
    import dolfin.jit.pybind11jit as pybind11jit
    safe_dijitso_cache()
    wrapper = pybind11jit.dijitso_jit
    compile_alone = getattr(wrapper, "__wrapped__", None)
    if compile_alone is None:          # a dolfin without the wrapper: its own way
        return dolfin.compile_cpp_code(code, **kwargs)
    if comm is None:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD

    def compiled():
        pybind11jit.dijitso_jit = compile_alone
        try:
            return dolfin.compile_cpp_code(code, **kwargs)
        finally:
            pybind11jit.dijitso_jit = wrapper
    on_rank0(comm, lambda: compiled() and None, what)
    return on_every_rank(comm, compiled, what)


def cppimport_module(path, name, comm=None):
    """`cppimport.imp_from_filepath(path, name)`, built on rank 0 of `comm` and then
    loaded on every rank of it: cppimport builds beside the source under a lock file,
    which every rank otherwise polls, and on a folder no rank may write every rank
    fails its own way. `comm` None is MPI's world. Collective on `comm`."""
    import cppimport
    if comm is None:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    on_rank0(comm, lambda: cppimport.imp_from_filepath(path, name) and None, name)
    return on_every_rank(comm, lambda: cppimport.imp_from_filepath(path, name), name)
