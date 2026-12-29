"""Create an ephemeral, self-contained Colab job from the upstream packer."""

import argparse
import base64
import hashlib
import io
from pathlib import Path
import subprocess
import zipfile
from .. import compat


def build_job(runtime, root=Path.cwd(), *, gate="gate1"):
    tracked = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        .decode()
        .split("\0")
    )
    files = {
        "app/" + name: root / name
        for name in tracked
        if name
        and (
            name.startswith(("src/", "native/", "tests/", "presets/"))
            or name in ("pyproject.toml", "CMakeLists.txt")
        )
    }
    package = Path(compat.intellfoam.__file__).parent
    files.update(
        {
            "python/intellfoam/" + str(p.relative_to(package)): p
            for p in package.rglob("*.py")
        }
    )
    raw = compat.colab_pack.collect_runtime_bundle(runtime, extra_files=files)
    # Ship only the runtime, portable T4 profile and project inputs.
    stream = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(raw)) as source,
        zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as dest,
    ):
        for name in source.namelist():
            if (
                name.startswith(("app/", "include/", "src/"))
                or name in ("generated/ir_runtime.c", "LICENSE")
                or (
                    name.startswith("python/")
                    and (name.endswith(".py") or name.endswith("/colab_t4.json"))
                )
            ):
                dest.writestr(name, source.read(name))
    payload = stream.getvalue()
    return f"""import base64,hashlib,io,os,pathlib,subprocess,sys,tempfile,zipfile
payload=base64.b64decode({base64.b64encode(payload)!r})
assert hashlib.sha256(payload).hexdigest()=={hashlib.sha256(payload).hexdigest()!r}
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp).resolve()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for info in zf.infolist():
            target=(root/info.filename).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError(f'Unsafe archive member: {{info.filename}}')
        zf.extractall(root)
    env=dict(os.environ, PYTHONPATH=tmp+'/app/src:'+tmp+'/python', IR_BUILD=tmp+'/build-ci',
             OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    with subprocess.Popen([sys.executable,'-u','-m','fsae_aero.colab.verify','--gate',{gate!r}],cwd=tmp,env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        found=False
        for line in proc.stdout:
            print(line,end='',flush=True)
            found |= line.startswith('{gate.upper()}_RESULT=')
        if proc.wait() or not found:
            raise RuntimeError('T4 gate failed or did not emit a scorecard')
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "runtime", type=Path, help="root accepted by collect_runtime_bundle"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--gate",
        choices=("gate0", "gate1", "gate2", "gate3", "post_audit", "drivaer_benchmark", "all"),
        default="gate1",
    )
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path.cwd().resolve()):
        parser.error("Keep private jobs outside the repository")
    with args.output.open("x") as job:
        args.output.chmod(0o600)
        job.write(build_job(args.runtime, gate=args.gate))
