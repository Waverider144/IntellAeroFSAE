#!/usr/bin/env python3
"""Deterministic machine-readable repository architecture & dependency DAG generator.

Writes docs/repo_dag.json from AST inspection of src/fsae_aero, tests/, native/,
CLI subcommands, and Studio HTTP endpoints so Agents can onboard in a single read.
"""

from __future__ import annotations

import ast
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = REPO_ROOT / "src" / "fsae_aero"
OUT_PATH = REPO_ROOT / "docs" / "repo_dag.json"

LAYER_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("L0_boundary", ("fsae_aero", "fsae_aero.compat", "fsae_aero.budget")),
    ("L1_geometry", ("fsae_aero.geometry",)),
    ("L2_physics", ("fsae_aero.physics",)),
    ("L3_parallel_overset", ("fsae_aero.parallel", "fsae_aero.overset")),
    ("L4_optim_post_validation", ("fsae_aero.optim", "fsae_aero.post", "fsae_aero.validation")),
    ("L5_workflows", ("fsae_aero.workflows",)),
    ("L6_cli_gui", ("fsae_aero.cli", "fsae_aero.gui")),
    ("L7_colab", ("fsae_aero.colab",)),
)


def _layer_for(mod: str) -> str:
    for layer, prefixes in LAYER_RULES:
        for pref in prefixes:
            if mod == pref or (
                pref != "fsae_aero" and mod.startswith(pref + ".")
            ):
                return layer
    return "L0_boundary"


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT / "src").with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_internal_imports(
    mod: str, is_pkg: bool, tree: ast.AST, known_mods: set[str]
) -> list[str]:
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in known_mods and alias.name != mod:
                    deps.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                parts = mod.split(".")
                if not is_pkg:
                    parts = parts[:-1]
                up = node.level - 1
                base = parts[: len(parts) - up] if up < len(parts) else []
                if node.module:
                    cand = ".".join([*base, node.module])
                    if cand in known_mods and cand != mod:
                        deps.add(cand)
                    for alias in node.names:
                        sub = f"{cand}.{alias.name}"
                        if sub in known_mods and sub != mod:
                            deps.add(sub)
                else:
                    for alias in node.names:
                        cand = ".".join([*base, alias.name])
                        if cand in known_mods and cand != mod:
                            deps.add(cand)
            elif node.module and node.module.startswith("fsae_aero"):
                if node.module in known_mods and node.module != mod:
                    deps.add(node.module)
                for alias in node.names:
                    sub = f"{node.module}.{alias.name}"
                    if sub in known_mods and sub != mod:
                        deps.add(sub)
    return sorted(deps)


def _tarjan_cycles(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    idx_counter = [0]
    stack: list[str] = []
    on_stack: set[str] = set()
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    cycles: list[list[str]] = []

    def strongconnect(v: str) -> None:
        index[v] = idx_counter[0]
        lowlink[v] = idx_counter[0]
        idx_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, ()):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1 or (len(scc) == 1 and scc[0] in adj.get(scc[0], ())):
                cycles.append(sorted(scc))

    for n in nodes:
        if n not in index:
            strongconnect(n)
    return sorted(cycles)


def _parse_native_symbols() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for hdr in sorted((REPO_ROOT / "native").glob("*.h")):
        rel = hdr.relative_to(REPO_ROOT).as_posix()
        text = hdr.read_text(encoding="utf-8")
        # Direct FSAE_API declarations (non-macro lines)
        syms = set(
            re.findall(
                r"FSAE_API\s+(?:int|void|double|float)\s+([a-zA-Z0-9_]+)\s*\(",
                text,
            )
        )
        # Expand macro templates FSAE_DECLARE / DECLARE_SRD suffixes
        if "FSAE_DECLARE" in text:
            for base in ("fsae_darcy_forchheimer_sink", "fsae_wall_law_ac_fr_rhs"):
                for suf in ("", "_f32", "_cuda", "_cuda_f32"):
                    syms.add(f"{base}{suf}")
        if "DECLARE_SRD" in text:
            for base in (
                "fsae_cutcell_geom_vjp",
                "fsae_weighted_srd_step",
                "fsae_delta_srd_step",
                "fsae_offwall_wall_model",
            ):
                for suf in ("", "_f32", "_cuda", "_cuda_f32"):
                    syms.add(f"{base}{suf}")
        out[rel] = sorted(syms)
    return out


def _parse_cli_commands() -> list[str]:
    text = (SRC_PKG / "cli.py").read_text(encoding="utf-8")
    m = re.search(r'choices="([^"]+)"\.split\(\)', text)
    return m.group(1).split() if m else []


def _parse_gui_endpoints() -> dict[str, list[str]]:
    text = (SRC_PKG / "gui" / "server.py").read_text(encoding="utf-8")
    get_section = text.split("def do_POST")[0]
    post_section = text.split("def do_POST")[1]
    gets = sorted(set(re.findall(r'path\s*==\s*"(/api/[^"]+)"|path\.startswith\("(/api/[^"]+)"\)', get_section)))
    posts = sorted(set(re.findall(r'path\s*==\s*"(/api/[^"]+)"', post_section)))
    return {
        "GET": [g[0] or f"{g[1]}<id>" for g in gets],
        "POST": posts,
    }


def _scan_tests(known_mods: set[str]) -> tuple[list[str], dict[str, list[str]]]:
    tests_dir = REPO_ROOT / "tests"
    test_files = sorted(p for p in tests_dir.glob("test_*.py"))
    mod_to_tests: dict[str, set[str]] = defaultdict(set)
    for tf in test_files:
        rel_t = tf.relative_to(REPO_ROOT).as_posix()
        src = tf.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in known_mods:
                        mod_to_tests[a.name].add(rel_t)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("fsae_aero"):
                if node.module in known_mods:
                    mod_to_tests[node.module].add(rel_t)
                for a in node.names:
                    cand = f"{node.module}.{a.name}"
                    if cand in known_mods:
                        mod_to_tests[cand].add(rel_t)
    return [tf.relative_to(REPO_ROOT).as_posix() for tf in test_files], {
        k: sorted(v) for k, v in mod_to_tests.items()
    }


def build_dag() -> dict[str, Any]:
    py_files = sorted(SRC_PKG.rglob("*.py"))
    mod_paths = {_module_name(p): p for p in py_files}
    known_mods = set(mod_paths.keys())
    test_list, mod_to_tests = _scan_tests(known_mods)

    modules: dict[str, Any] = {}
    adj: dict[str, list[str]] = {}
    rev_adj: dict[str, set[str]] = defaultdict(set)
    oversized: list[dict[str, Any]] = []

    for mod in sorted(known_mods):
        fpath = mod_paths[mod]
        rel_path = fpath.relative_to(REPO_ROOT).as_posix()
        text = fpath.read_text(encoding="utf-8")
        n_lines = len(text.splitlines())
        tree = ast.parse(text)
        doc = (ast.get_docstring(tree) or "").splitlines()[0].strip() if ast.get_docstring(tree) else ""
        classes = [
            n.name
            for n in tree.body  # type: ignore[attr-defined]
            if isinstance(n, ast.ClassDef) and not n.name.startswith("_")
        ]
        funcs = [
            n.name
            for n in tree.body  # type: ignore[attr-defined]
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
        ]
        deps = _resolve_internal_imports(mod, fpath.name == "__init__.py", tree, known_mods)
        adj[mod] = deps
        for d in deps:
            rev_adj[d].add(mod)
        if n_lines > 600:
            oversized.append({"path": rel_path, "lines": n_lines})
        modules[mod] = {
            "id": mod,
            "path": rel_path,
            "layer": _layer_for(mod),
            "lines": n_lines,
            "docstring": doc,
            "classes": classes,
            "public_functions": funcs,
            "imports_internal": deps,
            "imported_by": [],
            "related_tests": mod_to_tests.get(mod, []),
        }

    for mod, info in modules.items():
        info["imported_by"] = sorted(rev_adj.get(mod, ()))

    # Also check non-Python large files (static JS/CSS/CUDA)
    for extra in sorted([*(REPO_ROOT / "native").glob("*"), *(SRC_PKG / "gui" / "static").glob("*")]):
        if extra.is_file():
            n_l = len(extra.read_text(encoding="utf-8").splitlines())
            if n_l > 600:
                oversized.append({"path": extra.relative_to(REPO_ROOT).as_posix(), "lines": n_l})
    oversized.sort(key=lambda r: r["lines"], reverse=True)

    edges = [
        {"from": src, "to": dst}
        for src in sorted(adj)
        for dst in adj[src]
    ]
    cycles = _tarjan_cycles(sorted(known_mods), adj)

    layers_summary: dict[str, list[str]] = defaultdict(list)
    for mod in sorted(known_mods):
        layers_summary[modules[mod]["layer"]].append(mod)

    return {
        "schema_version": "intellaero-fsae.repo-dag/1",
        "meta": {
            "project": "IntellAero-FSAE",
            "python_module_count": len(modules),
            "internal_edge_count": len(edges),
            "cycle_count": len(cycles),
            "test_file_count": len(test_list),
            "hard_invariants": [
                "Approach 2A boundary: ONLY src/fsae_aero/compat.py may import intellfoam (enforced by tests/test_repo_hygiene_2a.py).",
                "Zero-overhead AD switch: --diff off bypasses adjoint allocations and solves completely.",
                "GUI layout contract: #solverPage is solver setup + live monitoring only; post-processing, R3 delta, R4 coastdown/energy-lts live on #postStudioPage.",
                "Chinese UI label rule: use 公差敏感性排序 instead of 龙卷风.",
                "Cross-platform support: CMakeLists.txt, budget.py, compat.py, and gui/desktop.py support Linux + Windows (MSVC/DLL/WebView2) + WSL2.",
                "Keep docs/repo_dag.json synced by running scripts/generate_repo_dag.py after structural changes.",
            ],
        },
        "layers": dict(layers_summary),
        "cycles": cycles,
        "edges": edges,
        "modules": [modules[m] for m in sorted(modules)],
        "native_symbols": _parse_native_symbols(),
        "cli_commands": _parse_cli_commands(),
        "gui_endpoints": _parse_gui_endpoints(),
        "oversized_files": oversized,
        "tests": test_list,
        "agent_quickstart": {
            "regenerate_dag": "python3 scripts/generate_repo_dag.py",
            "hygiene_test": "pytest tests/test_repo_hygiene_2a.py -q",
            "core_parity_suite": "PYTHONPATH=<path-to-intellfoam>/python:src pytest tests/test_repo_hygiene_2a.py tests/test_repo_dag_and_security.py tests/test_pipeline_gui_showcase.py tests/test_cli_gui_r1_r4_parity.py tests/test_windows_compat.py -q",
            "build_native_linux": "cmake -S . -B build-ci -DIntellFOAM_DIR=<path-to-intellfoam-cmake> && cmake --build build-ci -j",
            "launch_gui_linux": "./scripts/intellaero-studio.sh",
            "launch_gui_windows": "scripts\\intellaero-studio.bat",
            "launch_gui_wsl2": "scripts\\intellaero-studio-wsl.bat",
        },
    }


def main() -> int:
    dag = build_dag()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(dag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(REPO_ROOT)} ({dag['meta']['python_module_count']} modules, {dag['meta']['internal_edge_count']} edges, {dag['meta']['cycle_count']} cycles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
