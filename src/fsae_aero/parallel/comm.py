"""PetscSF-style unified forward bcast & adjoint reverse scatter-add MPI communicator."""

from __future__ import annotations

from typing import Any

import numpy as np


class SingleRankComm:
    """Drop-in single-rank shim when mpi4py is absent or world size is 1."""

    def Get_rank(self) -> int:
        return 0

    def Get_size(self) -> int:
        return 1

    def allreduce(self, obj: Any, op: Any = None) -> Any:  # noqa: ARG002
        return obj

    def allgather(self, obj: Any) -> list[Any]:
        return [obj]

    def bcast(self, obj: Any, root: int = 0) -> Any:  # noqa: ARG002
        return obj

    def barrier(self) -> None:
        return


def get_mpi_comm() -> Any:
    """Return mpi4py.MPI.COMM_WORLD if available, else a single-rank shim."""
    try:
        from mpi4py import MPI  # type: ignore

        return MPI.COMM_WORLD
    except ImportError:
        return SingleRankComm()


class StarForestComm:
    """Unified forward halo gather (bcast) and adjoint reverse scatter-add (reduce_add)."""

    def __init__(
        self,
        comm: Any,
        send_map: dict[int, np.ndarray],
        recv_map: dict[int, np.ndarray],
        n_owned: int,
        n_ghost: int,
        *,
        tag_base: int = 700,
    ) -> None:
        self.comm = comm
        self.rank = int(comm.Get_rank())
        self.size = int(comm.Get_size())
        self.send_map = {int(k): np.asarray(v, dtype=np.int32) for k, v in send_map.items()}
        self.recv_map = {int(k): np.asarray(v, dtype=np.int32) for k, v in recv_map.items()}
        self.n_owned = int(n_owned)
        self.n_ghost = int(n_ghost)
        self.tag_base = int(tag_base)

    def bcast(self, arr: np.ndarray) -> np.ndarray:
        """Forward owner -> ghost overwrite using non-blocking Isend/Irecv."""
        out = np.ascontiguousarray(arr, dtype=np.float64)
        if self.size <= 1:
            return out
        from mpi4py import MPI  # type: ignore

        shape_tail = out.shape[1:]
        reqs = []
        recv_bufs: list[tuple[np.ndarray, np.ndarray]] = []
        for peer, r_slots in sorted(self.recv_map.items()):
            if not len(r_slots):
                continue
            buf = np.empty((len(r_slots), *shape_tail), dtype=np.float64)
            req = self.comm.Irecv([buf, MPI.DOUBLE], source=peer, tag=self.tag_base)
            reqs.append(req)
            recv_bufs.append((r_slots, buf))
        send_bufs = []
        for peer, s_idx in sorted(self.send_map.items()):
            if not len(s_idx):
                continue
            sbuf = np.ascontiguousarray(out[s_idx], dtype=np.float64)
            send_bufs.append(sbuf)
            reqs.append(self.comm.Isend([sbuf, MPI.DOUBLE], dest=peer, tag=self.tag_base))
        if reqs:
            MPI.Request.Waitall(reqs)
        for r_slots, buf in recv_bufs:
            out[r_slots] = buf
        return out

    def reduce_add(self, ghost_bar: np.ndarray, owned_bar: np.ndarray) -> np.ndarray:
        """Adjoint transpose P^T: pack ghost sensitivities and scatter-add into owned_bar."""
        out_owned = np.asarray(owned_bar, dtype=np.float64).copy()
        if self.size <= 1:
            return out_owned
        from mpi4py import MPI  # type: ignore

        g_arr = np.ascontiguousarray(ghost_bar, dtype=np.float64)
        shape_tail = out_owned.shape[1:]
        reqs = []
        recv_bufs: list[tuple[np.ndarray, np.ndarray]] = []
        for peer, s_idx in sorted(self.send_map.items()):
            if not len(s_idx):
                continue
            buf = np.empty((len(s_idx), *shape_tail), dtype=np.float64)
            req = self.comm.Irecv([buf, MPI.DOUBLE], source=peer, tag=self.tag_base + 1)
            reqs.append(req)
            recv_bufs.append((s_idx, buf))
        send_bufs = []
        for peer, r_slots in sorted(self.recv_map.items()):
            if not len(r_slots):
                continue
            # r_slots are global local-indices in [n_owned .. n_owned + n_ghost)
            local_g = r_slots - self.n_owned
            sbuf = np.ascontiguousarray(g_arr[local_g], dtype=np.float64)
            send_bufs.append(sbuf)
            reqs.append(self.comm.Isend([sbuf, MPI.DOUBLE], dest=peer, tag=self.tag_base + 1))
        if reqs:
            MPI.Request.Waitall(reqs)
        for s_idx, buf in recv_bufs:
            np.add.at(out_owned, s_idx, buf)
        return out_owned

    def allreduce_sum(self, value: float | np.ndarray) -> float | np.ndarray:
        """Global sum reduction across MPI ranks."""
        if self.size <= 1:
            return value
        from mpi4py import MPI  # type: ignore

        if np.isscalar(value):
            return float(self.comm.allreduce(float(value), op=MPI.SUM))
        arr = np.ascontiguousarray(value, dtype=np.float64)
        out = np.empty_like(arr)
        self.comm.Allreduce([arr, MPI.DOUBLE], [out, MPI.DOUBLE], op=MPI.SUM)
        return out
