import ast
from pathlib import Path
import re
import subprocess


def test_tracked_files():
    paths = (
        subprocess.check_output(["git", "ls-files", "-z"])
        .decode()
        .strip("\0")
        .split("\0")
    )
    assert "pyproject.toml" in paths and ".gitmodules" not in paths
    forbidden = [
        "/ho" + "me/",
        "ng" + "phpc",
        ".." + "/IntellFOAM",
        "Py" + "FR",
        "MF" + "EM",
        "lib" + "CEED",
        "lib" + "Paranumal",
        "ya" + "29.",
        "1//" + "0",
        "GOOGLE_" + "CLIENT_SECRET",
    ]
    for path in paths:
        assert not path.lower().endswith("." + "pdf")
        source = Path(path).read_text()
        assert all(item not in source and item not in path for item in forbidden), path
        if path.endswith(".py") and path != "src/fsae_aero/compat.py":
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith("intellfoam")
                if isinstance(node, ast.Import):
                    assert not any(x.name.startswith("intellfoam") for x in node.names)


def test_binary_boundary():
    project = Path("pyproject.toml").read_text()
    assert '"intellfoam>=2.4.0"' in project and "file:" not in project
    assert 'fsae-aero = "fsae_aero.cli:main"' in project
    cmake = Path("CMakeLists.txt").read_text()
    assert "find_package(IntellFOAM REQUIRED)" in cmake
    assert re.search(
        r"target_link_libraries\(fsae_ext PRIVATE IntellFOAM::synth\)", cmake
    )
    assert not re.search(r"(add_subdirectory|FetchContent)", cmake)
