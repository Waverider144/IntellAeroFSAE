"""Distributed MPI domain decomposition, weighted Morton SFC partitioning, and PetscSF halo comms."""

from .comm import SingleRankComm, StarForestComm, get_mpi_comm
from .distributed_solver import DistributedCutCellACSolver, DistributedIBMACSolver
from .domain_mesh import DistributedSubdomain, decompose_cutcell_mesh, decompose_ibm_mesh
from .partition import PartitionResult, compute_cell_weights, weighted_sfc_partition

__all__ = [
    "SingleRankComm",
    "StarForestComm",
    "get_mpi_comm",
    "PartitionResult",
    "compute_cell_weights",
    "weighted_sfc_partition",
    "DistributedSubdomain",
    "decompose_ibm_mesh",
    "decompose_cutcell_mesh",
    "DistributedIBMACSolver",
    "DistributedCutCellACSolver",
]
