"""PetscSF-style unified forward bcast & adjoint reverse scatter-add MPI communicator."""

from __future__ import annotations

from typing import Any

import ctypes
import os

import numpy as np


def select_local_gpu(comm: Any = None) -> int:
    """Bind the calling MPI rank to its node-local CUDA device (CuPy + libcudart)."""
    local_rank: int | None = None
    if comm is not None and hasattr(comm, "Split_type") and int(comm.Get_size()) > 1:
        try:
            from mpi4py import MPI  # type: ignore

            shm = comm.Split_type(MPI.COMM_TYPE_SHARED)
            local_rank = int(shm.Get_rank())
            shm.Free()
        except Exception:
            local_rank = None

    if local_rank is None:
        for var in (
            "OMPI_COMM_WORLD_LOCAL_RANK",
            "MPI_LOCALRANKID",
            "PMI_LOCAL_RANK",
            "MV2_COMM_WORLD_LOCAL_RANK",
            "SLURM_LOCALID",
        ):
            val = os.environ.get(var)
            if val is not None and val.strip():
                try:
                    local_rank = int(val)
                    break
                except ValueError:
                    pass
    if local_rank is None:
        local_rank = int(comm.Get_rank()) if comm is not None else 0

    dev = local_rank
    try:
        import cupy as cp  # type: ignore

        n_dev = int(cp.cuda.runtime.getDeviceCount())
        if n_dev > 0:
            dev = local_rank % n_dev
            cp.cuda.Device(dev).use()
            return dev
    except Exception:
        pass

    for libname in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            cudart = ctypes.CDLL(libname)
            cnt = ctypes.c_int(0)
            if cudart.cudaGetDeviceCount(ctypes.byref(cnt)) == 0 and cnt.value > 0:
                dev = local_rank % cnt.value
                cudart.cudaSetDevice(ctypes.c_int(dev))
                return dev
        except OSError:
            continue
    return dev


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
        self._gpu_cache: dict[tuple[int, ...], dict[str, Any]] = {}

    def bcast_begin(self, arr: np.ndarray) -> tuple[np.ndarray, list[Any], list[tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
        """Post non-blocking owner -> ghost MPI Irecv/Isend; call bcast_end to complete."""
        out = np.ascontiguousarray(arr, dtype=np.float64)
        if self.size <= 1:
            return out, [], [], []
        from mpi4py import MPI  # type: ignore

        shape_tail = out.shape[1:]
        reqs: list[Any] = []
        recv_bufs: list[tuple[np.ndarray, np.ndarray]] = []
        for peer, r_slots in sorted(self.recv_map.items()):
            if not len(r_slots):
                continue
            buf = np.empty((len(r_slots), *shape_tail), dtype=np.float64)
            reqs.append(self.comm.Irecv([buf, MPI.DOUBLE], source=peer, tag=self.tag_base))
            recv_bufs.append((r_slots, buf))
        send_bufs: list[np.ndarray] = []
        for peer, s_idx in sorted(self.send_map.items()):
            if not len(s_idx):
                continue
            sbuf = np.ascontiguousarray(out[s_idx], dtype=np.float64)
            send_bufs.append(sbuf)
            reqs.append(self.comm.Isend([sbuf, MPI.DOUBLE], dest=peer, tag=self.tag_base))
        return out, reqs, recv_bufs, send_bufs

    def bcast_end(
        self,
        handle: tuple[np.ndarray, list[Any], list[tuple[np.ndarray, np.ndarray]], list[np.ndarray]],
    ) -> np.ndarray:
        """Complete non-blocking bcast_begin and unpack ghost slices."""
        out, reqs, recv_bufs, _ = handle
        if self.size <= 1:
            return out
        if reqs:
            from mpi4py import MPI  # type: ignore

            MPI.Request.Waitall(reqs)
        for r_slots, buf in recv_bufs:
            out[r_slots] = buf
        return out

    def bcast(self, arr: np.ndarray) -> np.ndarray:
        """Forward owner -> ghost overwrite using non-blocking Isend/Irecv."""
        return self.bcast_end(self.bcast_begin(arr))

    def _get_gpu_cache(self, shape_tail: tuple[int, ...]) -> dict[str, Any]:
        entry = self._gpu_cache.get(shape_tail)
        if entry is not None:
            return entry
        import cupy as cp  # type: ignore

        send_parts = []
        send_slices: list[tuple[int, int, int]] = []
        s_off = 0
        for peer, s_idx in sorted(self.send_map.items()):
            cnt = int(len(s_idx))
            if cnt:
                send_parts.append(s_idx)
                send_slices.append((peer, s_off, cnt))
                s_off += cnt

        recv_parts = []
        recv_slices: list[tuple[int, int, int]] = []
        r_off = 0
        for peer, r_slots in sorted(self.recv_map.items()):
            cnt = int(len(r_slots))
            if cnt:
                recv_parts.append(r_slots)
                recv_slices.append((peer, r_off, cnt))
                r_off += cnt

        elem_tail = int(np.prod(shape_tail)) if shape_tail else 1
        d_send_idx = cp.asarray(np.concatenate(send_parts), dtype=cp.int32) if s_off else cp.empty(0, dtype=cp.int32)
        d_recv_slots = cp.asarray(np.concatenate(recv_parts), dtype=cp.int32) if r_off else cp.empty(0, dtype=cp.int32)
        d_send_tmp = cp.empty((s_off, *shape_tail), dtype=cp.float64) if s_off else cp.empty((0, *shape_tail), dtype=cp.float64)
        d_recv_tmp = cp.empty((r_off, *shape_tail), dtype=cp.float64) if r_off else cp.empty((0, *shape_tail), dtype=cp.float64)

        def _alloc_pinned(nrows: int) -> tuple[Any, np.ndarray]:
            if nrows == 0:
                return None, np.empty((0, *shape_tail), dtype=np.float64)
            nbytes = nrows * elem_tail * 8
            mem = cp.cuda.alloc_pinned_memory(nbytes)
            arr = np.frombuffer(mem, dtype=np.float64, count=nrows * elem_tail).reshape((nrows, *shape_tail))
            return mem, arr

        pin_s, h_send = _alloc_pinned(s_off)
        pin_r, h_recv = _alloc_pinned(r_off)
        entry = {
            "d_send_idx": d_send_idx,
            "d_recv_slots": d_recv_slots,
            "d_send_tmp": d_send_tmp,
            "d_recv_tmp": d_recv_tmp,
            "pin_s": pin_s,
            "pin_r": pin_r,
            "h_send": h_send,
            "h_recv": h_recv,
            "send_slices": send_slices,
            "recv_slices": recv_slices,
        }
        self._gpu_cache[shape_tail] = entry
        return entry

    def bcast_device_begin(
        self, d_arr: Any, comm_stream: Any, after_event: Any = None
    ) -> list[Any] | None:
        """Pack owned halo boundaries to pinned host and post non-blocking MPI Isend/Irecv."""
        if self.size <= 1:
            return None
        from mpi4py import MPI  # type: ignore
        import cupy as cp  # type: ignore

        c = self._get_gpu_cache(tuple(int(x) for x in d_arr.shape[1:]))
        with comm_stream:
            if after_event is not None:
                comm_stream.wait_event(after_event)
            if len(c["d_send_idx"]):
                cp.take(d_arr, c["d_send_idx"], axis=0, out=c["d_send_tmp"])
                c["d_send_tmp"].get(stream=comm_stream, out=c["h_send"])
        # Only wait for the compact boundary pack + DMA on comm_stream before MPI Isend
        comm_stream.synchronize()

        reqs: list[Any] = []
        h_recv = c["h_recv"]
        h_send = c["h_send"]
        for peer, off, cnt in c["recv_slices"]:
            reqs.append(self.comm.Irecv([h_recv[off : off + cnt], MPI.DOUBLE], source=peer, tag=self.tag_base))
        for peer, off, cnt in c["send_slices"]:
            reqs.append(self.comm.Isend([h_send[off : off + cnt], MPI.DOUBLE], dest=peer, tag=self.tag_base))
        return reqs

    def bcast_device_end(
        self, handle: list[Any] | None, d_arr: Any, comm_stream: Any
    ) -> Any:
        """Wait for MPI halo transfers, H2D scatter into ghost slots on comm_stream, return event."""
        if self.size <= 1:
            return None
        if handle:
            from mpi4py import MPI  # type: ignore

            MPI.Request.Waitall(handle)
        c = self._get_gpu_cache(tuple(int(x) for x in d_arr.shape[1:]))
        with comm_stream:
            if len(c["d_recv_slots"]):
                c["d_recv_tmp"].set(c["h_recv"], stream=comm_stream)
                d_arr[c["d_recv_slots"]] = c["d_recv_tmp"]
            return comm_stream.record()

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
