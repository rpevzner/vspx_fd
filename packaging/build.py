# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The studio, or the engine alone, as a built program for the system it runs on (macOS, Linux, Windows).

    python packaging/build.py                     the studio; the folder is printed at the end
    python packaging/build.py --engine            the engine alone, a command-line program under the GPL
    python packaging/build.py [--engine] --check  build, then run the built program with --check

Needs Nuitka and a C compiler (Xcode tools, gcc, or Visual Studio Build Tools), and the packages of
the studio: numpy, PySide6; mlx on a Mac, cupy where there is an NVIDIA card, if they are to be in it.
The build carries the manual and the examples. The studio goes under packaging/EULA.txt; the engine in it stays under the GPL.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vspx_fd import __version__  # noqa: E402

MAC, WINDOWS = sys.platform == "darwin", sys.platform == "win32"
CACHE = Path(os.environ.get("LOCALAPPDATA", "~/AppData/Local") if WINDOWS else
             "~/Library/Caches" if MAC else os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
OUT = CACHE / "vspx_fd" / "build"
ENGINE = "--engine" in sys.argv
NAME = "vspx_fd" if ENGINE else "vspx_fd-studio"
SOURCE = "https://github.com/rpevzner/vspx_fd"


def licences() -> list[str]:
    """The licence texts of the parts in the build, as Nuitka options, under licences/."""
    import importlib.metadata as meta
    import sysconfig
    out = [f"--include-data-files={ROOT / 'LICENSE'}=licences/vspx_fd-engine-GPL-3.0.txt"]
    if not ENGINE:
        out.append(f"--include-data-files={ROOT / 'packaging' / 'licences' / 'LGPL-3.0.txt'}=licences/PySide6-Qt-LGPL-3.0.txt")
    python = [f for f in (Path(sysconfig.get_paths()["stdlib"]) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE.txt")
              if f.exists()]  # in the library on macOS and Linux, beside python.exe on Windows
    out += [f"--include-data-files={python[0]}=licences/Python/LICENSE.txt"] if python else []
    for name in ("numpy", "mlx", "mlx-metal", "cupy-cuda12x", "cupy-cuda13x", "fastrlock"):
        try:
            files = meta.files(name) or []
        except meta.PackageNotFoundError:
            continue
        for f in files:
            if any(k in f.name.upper() for k in ("LICENSE", "COPYING", "NOTICE")) and not f.name.startswith("._"):
                where = "/".join(f.parts[f.parts.index("licenses") + 1:]) if "licenses" in f.parts else f.as_posix()
                out.append(f"--include-data-files={f.locate()}=licences/{name}/{where}")
    seen = set()  # one file a place
    out = [o for o in out if not (o.rpartition("=")[2] in seen or seen.add(o.rpartition("=")[2]))]
    return out


def build_engine() -> Path:
    """The engine alone: no window, no studio; its source is the public repository, named in SOURCE.txt."""
    note = OUT / "SOURCE.txt"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(f"vspx_fd {__version__}: the finite-difference engine, GNU GPL v3 or later "
                    f"(licences/vspx_fd-engine-GPL-3.0.txt).\nThe source of this build: {SOURCE}, tag v{__version__}.\n"
                    f"Run: vspx_fd job.json; vspx_fd --check; the job is described by vspx_fd with no arguments.\n",
                    encoding="utf-8")
    command = [sys.executable, "-m", "nuitka", str(ROOT / "packaging" / "vspx_fd_engine.py"), "--mode=standalone",
               "--include-package=vspx_fd", "--nofollow-import-to=vspx_fd.studio,vspx_fd.app,PySide6",
               "--assume-yes-for-downloads", "--noinclude-pytest-mode=nofollow",
               "--nofollow-import-to=matplotlib,scipy,pandas",
               f"--include-data-files={note}=SOURCE.txt",
               *licences(), f"--output-dir={OUT}", f"--output-filename={NAME}",
               f"--product-version={__version__}", "--product-name=vspx_fd", "--company-name=vspx_fd"]
    command += mlx_and_cupy()
    subprocess.run(command, check=True)
    program = OUT / "vspx_fd_engine.dist" / (NAME + (".exe" if WINDOWS else ""))
    one_metallib(program.parent)
    print(f"built for {platform.system()} {platform.machine()}: {program}")
    return program


def one_metallib(folder: Path) -> None:
    """MLX reads its Metal kernels beside libmlx: the second copy, 200 MB, goes."""
    for f in folder.rglob("mlx/lib/mlx.metallib"):
        f.unlink()
    if MAC and folder.suffix == ".app":  # the bundle is sealed again, without a name (ad hoc)
        subprocess.run(["codesign", "--force", "--deep", "-s", "-", str(folder)], check=True)


def mlx_and_cupy() -> list[str]:
    """The graphics engines that are installed go in."""
    command = []
    for optional in ("mlx", "cupy"):
        if importlib.util.find_spec(optional):
            command += [f"--include-package={optional}", f"--include-package-data={optional}"]
    if MAC and importlib.util.find_spec("mlx"):
        # the build puts libmlx beside the program; MLX looks for its Metal kernels next to it
        import mlx
        command += [f"--include-data-files={Path(list(mlx.__path__)[0]) / 'lib' / 'mlx.metallib'}=mlx.metallib"]
    return command


def build() -> Path:
    command = [sys.executable, "-m", "nuitka", str(ROOT / "packaging" / "vspx_fd_studio.py"),
               "--mode=app" if MAC else "--mode=standalone", "--enable-plugin=pyside6",
               "--include-package=vspx_fd", "--assume-yes-for-downloads",
               "--noinclude-pytest-mode=nofollow", "--nofollow-import-to=matplotlib,scipy,pandas",
               f"--include-data-files={ROOT / 'docs' / 'STUDIO.md'}=docs/STUDIO.md",
               f"--include-data-dir={ROOT / 'docs' / 'pictures'}=docs/pictures",
               *(f"--include-data-files={f}=examples/{f.name}" for f in sorted(f for f in (ROOT / "examples").glob("*.*") if not f.name.startswith("._"))),
               *licences(),
               f"--include-data-files={ROOT / 'packaging' / 'EULA.txt'}=EULA.txt",
               f"--output-dir={OUT}", f"--output-filename={NAME}", f"--product-version={__version__}",
               "--product-name=vspx_fd studio", "--company-name=vspx_fd"]
    command += mlx_and_cupy()
    if MAC:
        command += ["--macos-app-name=vspx_fd studio", f"--macos-app-version={__version__}"]
    if WINDOWS:
        command += ["--windows-console-mode=attach"]
    subprocess.run(command, check=True)
    app = OUT / "vspx_fd_studio.app" if MAC else OUT / "vspx_fd_studio.dist"
    program = app / "Contents" / "MacOS" / NAME if MAC else app / (NAME + (".exe" if WINDOWS else ""))
    one_metallib(app)
    print(f"built for {platform.system()} {platform.machine()}: {program}")
    return program


if __name__ == "__main__":
    program = build_engine() if ENGINE else build()
    if "--check" in sys.argv:
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
        r = subprocess.run([str(program), "--check"], env=env, capture_output=True, text=True)
        print("\n".join(line for line in r.stdout.splitlines() if not line.startswith("shot ")))
        print(r.stderr[-2000:])
        sys.exit(r.returncode)
