"""Distributed MPI domain decomposition, weighted Morton SFC partitioning, and FR solvers."""

from .comm import SingleRankComm, StarForestComm, get_mpi_comm, select_local_gpu
from .distributed_fr import DistributedHPACFRSolver
from .distributed_overset import (
    DistributedOversetExchange,
    LocalOversetSlice,
    distribute_overset_zones,
)
from .domain_mesh import DistributedSubdomain, decompose_cutcell_mesh, decompose_ibm_mesh
from .io_pvtu import write_distributed_pvtu
from .partition import PartitionResult, compute_cell_weights, weighted_sfc_partition

__all__ = [
    "SingleRankComm",
    "StarForestComm",
    "get_mpi_comm",
    "select_local_gpu",
    "PartitionResult",
    "compute_cell_weights",
    "weighted_sfc_partition",
    "DistributedSubdomain",
    "decompose_ibm_mesh",
    "decompose_cutcell_mesh",
    "DistributedHPACFRSolver",
    "LocalOversetSlice",
    "DistributedOversetExchange",
    "distribute_overset_zones",
    "write_distributed_pvtu",
]
