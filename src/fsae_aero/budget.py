"""Conservative preflight for the extruded Gate 0 section."""

import ctypes
import math
import os
import sys
from . import compat

BASE_CELLS = 48 * 20


class BudgetExceededError(ValueError):
    pass


def positive(value, name, integer=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value <= 0
        or (integer and type(value) is not int)
    ):
        raise ValueError(
            f"{name} must be a positive {'integer' if integer else 'number'}"
        )
    return value


def _windows_available_memory_bytes() -> int:
    """Query available physical memory in bytes via GlobalMemoryStatusEx on Windows."""

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("sullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel32 is not None and kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return int(stat.ullAvailPhys)
    return 4 * (1024**3)


def host_memory():
    if sys.platform == "win32" or not hasattr(os, "sysconf"):
        return _windows_available_memory_bytes() / 2**20
    available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        with (
            open("/sys/fs/cgroup/memory.max") as limit,
            open("/sys/fs/cgroup/memory.current") as used,
        ):
            available = min(available, int(limit.read()) - int(used.read()))
    except (OSError, ValueError):
        pass
    return available / 2**20


class BudgetManager:
    def __init__(self, profile="auto", *, total_vram_mib=None, ram_budget_mib=None):
        self.scheduler = None
        if isinstance(profile, str) and profile == "auto":
            bp = compat.blind_probe.calibrate_blind(use_cache=True)
            self.scheduler = compat.blind_probe.BlindRuntimeScheduler(bp)
            name = bp.gpu_name if bp.gpu_available else "CPU"
            ratio = float(bp.gpu_fp64_to_fp32_ratio)
            explicit, precision = self.scheduler.precision_decision()
            if total_vram_mib is None:
                total_vram_mib = bp.gpu_vram_mib
            ram = 0.8 * host_memory()
            if ram_budget_mib is not None:
                ram = min(ram, positive(ram_budget_mib, "ram_budget_mib"))
            self.policy = dict(
                device=name,
                precision=precision,
                extension_precision=explicit,
                ac_precision="f64",
                total_vram_mib=total_vram_mib,
                vram_budget_mib=(
                    None
                    if total_vram_mib is None
                    else 0.80 * positive(total_vram_mib, "total_vram_mib")
                ),
                ram_budget_mib=ram,
                scheduler_source="blind_test",
                fp64_to_fp32_ratio=ratio,
                gpu_triad_gb_s=bp.gpu_triad_gb_s,
                cpu_triad_gb_s=bp.cpu_triad_gb_s,
            )
            return

        hw = compat.hw_probe.probe_hardware()
        gpu = hw["gpu"] or {}
        if isinstance(profile, dict):
            gpu = profile.get("hardware", profile)
            gpu = gpu.get("gpu", gpu) or {}
        elif profile.lower() in ("t4", "colab_t4", "tesla t4"):
            gpu = compat.profiles.load_profile("colab_t4")["hardware"]["gpu"]
        elif profile.lower().replace(" ", "") in ("rtx3060", "rtx4060"):
            gpu = {"name": profile}
        elif profile == "cpu":
            gpu = {}
        else:
            raise ValueError("Unknown hardware profile")
        name = gpu.get("name", "CPU")
        model = name.upper().replace(" ", "")
        known = next((key for key in ("T4", "3060", "4060") if key in model), None)
        ratio = gpu.get("fp64_to_fp32_ratio", 0.5)
        if known:
            ratio = min(ratio, 1 / 32)
        if not math.isfinite(ratio) or ratio < 0:
            raise ValueError("Invalid FP64 throughput ratio")
        explicit, precision = compat.cost_model.precision_policy(ratio)
        if total_vram_mib is None:
            total_vram_mib = gpu.get(
                "total_vram_mib",
                gpu.get(
                    "vram_mb", {"T4": 15360, "3060": 12288, "4060": 8192}.get(known)
                ),
            )
        if gpu and total_vram_mib is None:
            raise ValueError("GPU profile requires total_vram_mib")
        ram = 0.8 * host_memory()
        if ram_budget_mib is not None:
            ram = min(ram, positive(ram_budget_mib, "ram_budget_mib"))
        self.policy = dict(
            device=name,
            precision=precision,
            extension_precision=explicit,
            ac_precision="f64",
            total_vram_mib=total_vram_mib,
            vram_budget_mib=(
                None
                if total_vram_mib is None
                else 0.80 * positive(total_vram_mib, "total_vram_mib")
            ),
            ram_budget_mib=ram,
            scheduler_source="explicit_profile",
        )

    def plan(
        self,
        n_cells=BASE_CELLS,
        p=1,
        level=0,
        steps=12,
        *,
        dofs=None,
        max_wall_sec=None,
        auto_downgrade=False,
        dimension=3,
    ):
        for key, value in (("n_cells", n_cells), ("p", p), ("steps", steps)):
            positive(value, key, True)
        if (
            p > 4
            or type(level) is not int
            or not 0 <= level <= 20
            or dimension not in (2, 3)
        ):
            raise ValueError("Expected p=1..4, level=0..20 and dimension 2 or 3")
        if dofs is not None:
            positive(dofs, "dofs", True)
        if max_wall_sec is not None:
            positive(max_wall_sec, "max_wall_sec")
        original = (p, level)
        while True:
            cells = n_cells * 2 ** (dimension * level)
            # A user-specified DOF floor cannot disappear during coarsening.
            cells = max(cells, math.ceil((dofs or 0) / (4 * (p + 1) ** 3)))
            count, base = compat._estimate_submesh_dofs_vram(
                "fluid", "FR", p, cells, "hex8", "f64", "incompressible_ac"
            )
            # v3 viscous scratch has 48 volume and 32 per-face doubles per node.
            scratch = 8 * cells * (48 * (p + 1) ** 3 + 192 * (p + 1) ** 2) / 2**20
            memory = base + scratch + cells * 1024 / 2**20
            ram = memory + cells * 4096 / 2**20
            seconds = 0.1 + count * 4 * steps / 3e6
            reasons = []
            cap = self.policy["vram_budget_mib"]
            if cap is not None and memory > cap:
                reasons.append(f"VRAM {memory:.2f} MiB exceeds 80% cap {cap:.2f} MiB")
            if ram > self.policy["ram_budget_mib"]:
                reasons.append(f"CPU RAM {ram:.2f} MiB exceeds budget")
            if max_wall_sec is not None and seconds > max_wall_sec:
                reasons.append(f"estimated {seconds:.3f}s exceeds --max-wall-sec")
            if not reasons:
                return dict(
                    self.policy,
                    p=p,
                    level=level,
                    cells=cells,
                    dofs=count,
                    estimated_vram_mib=memory,
                    estimated_ram_mib=ram,
                    estimated_wall_sec=seconds,
                    downgraded=(p, level) != original,
                )
            if not auto_downgrade or (p, level) == (1, 0):
                raise BudgetExceededError(", ".join(reasons))
            if p > 1:
                p -= 1
            else:
                level -= 1

    def plan_fr(
        self,
        n_cells=64,
        p=2,
        level=0,
        steps=12,
        *,
        dofs=None,
        max_wall_sec=None,
        auto_downgrade=False,
        dimension=3,
    ):
        """High-order FR resource plan enforcing ``p >= 2``."""
        if type(p) is not int or p < 2 or p > 4:
            raise ValueError(f"FR plan requires integer polynomial order p in 2..4, got {p!r}")
        return self.plan(
            n_cells=n_cells,
            p=p,
            level=level,
            steps=steps,
            dofs=dofs,
            max_wall_sec=max_wall_sec,
            auto_downgrade=auto_downgrade,
            dimension=dimension,
        )
