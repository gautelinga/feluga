"""PETSc objects that Python has dropped, destroyed.

petsc4py does not destroy an object on a parallel communicator when Python frees it:
destruction is collective, and the ranks need not free their objects in the same order.
It keeps the object instead until `PETSc.garbage_cleanup` is called on that
communicator, on every rank of it. Until then a dropped matrix keeps all its memory.
(PETSc objects made in C++, such as dolfin's, are destroyed directly.)

`register(comm)` records a communicator objects are made on; `cleanup()` destroys the
dropped objects on every recorded one and on COMM_WORLD, `cleanup(comm)` on one.
All are collective over the communicators concerned, which the ranks must record in
the same order (as collective constructions, such as spaces, do).

A mesh frees its communicator with itself, and a freed one can be neither cleaned nor
compared. What is recorded is therefore PETSc's own duplicate of it, the one the objects
are on, held by an empty Vec: it outlives the mesh, at the cost of one communicator kept
for each mesh recorded.
"""

_HELD = []          # an empty Vec on each recorded communicator


def register(comm):
    """Record `comm` (an mpi4py communicator) for `cleanup`, once. Collective."""
    from petsc4py import PETSc
    held = PETSc.Vec().create(comm)
    # as mpi4py's: petsc4py's own == holds for any two communicators of the same ranks
    own = held.getComm().tompi4py()
    if any(own == h.getComm().tompi4py() for h in _HELD):
        held.destroy()
    else:
        _HELD.append(held)


def cleanup(comm=None):
    """Destroy the PETSc objects Python has dropped, on `comm`, or on every recorded
    communicator and COMM_WORLD. Collective."""
    from petsc4py import PETSc

    if not hasattr(PETSc, "garbage_cleanup"):     # petsc4py before 3.18 destroys at once
        return
    if comm is not None:
        PETSc.garbage_cleanup(comm)
        return
    for held in _HELD:
        PETSc.garbage_cleanup(held.getComm())
    PETSc.garbage_cleanup()
