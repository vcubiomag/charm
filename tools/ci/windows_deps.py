"""Installs the native dependencies of a Windows wheel build into the directory given as the only argument, as one
prefix per dependency: gmp (with MPFR), tbb and boost. crt holds the C++ runtime for delvewheel."""

import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

# CGAL's own MSVC builds of GMP and MPFR, the ones its Windows releases are tested with
GMP_MPFR_URL = "https://github.com/CGAL/cgal/releases/download/v6.2/CGAL-6.2-win64-auxiliary-libraries-gmp-mpfr.zip"
GMP_MPFR_SHA256 = "606e242c7d3b2dcdd7a04143282b4594debbe6d182f9b094ece0f3c8c6bc7988"

TBB_VERSION = "2023.1.0"
TBB_URL = f"https://github.com/uxlfoundation/oneTBB/releases/download/v{TBB_VERSION}/oneapi-tbb-{TBB_VERSION}-win.zip"
TBB_SHA256 = "cf6ee0c600fcb5c3a9b65e3e6e4781669d06f1bb1e37970d145fcde08eed8da9"

# The same Boost as linux_deps.sh. CGAL only needs the headers, but b2 is what writes BoostConfig.cmake.
BOOST_VERSION = "1.92.0"
BOOST_URL = (
    f"https://github.com/boostorg/boost/releases/download/boost-{BOOST_VERSION}/boost-{BOOST_VERSION}-b2-nodocs.tar.xz"
)
BOOST_SHA256 = "ea7b982002cc9dfbe59b0b217b206f470dc75f3de0bb2973d844118934d82411"


def download(url: str, sha256: str, destination: Path) -> Path:
    path = destination / url.rsplit("/", 1)[1]
    print(f"Downloading {url}", flush=True)
    with urllib.request.urlopen(url) as response, open(path, "wb") as f:
        shutil.copyfileobj(response, f)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        sys.exit(f"{url} has SHA256 {digest}, expected {sha256}")
    return path


def main() -> None:
    prefix = Path(sys.argv[1]).resolve()
    shutil.rmtree(prefix, ignore_errors=True)
    prefix.mkdir(parents=True)

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)

        with zipfile.ZipFile(download(GMP_MPFR_URL, GMP_MPFR_SHA256, work)) as archive:
            archive.extractall(work / "gmp")
        shutil.move(work / "gmp" / "auxiliary" / "gmp", prefix / "gmp")

        with zipfile.ZipFile(download(TBB_URL, TBB_SHA256, work)) as archive:
            archive.extractall(work / "tbb")
        shutil.move(work / "tbb" / f"oneapi-tbb-{TBB_VERSION}", prefix / "tbb")

        with tarfile.open(download(BOOST_URL, BOOST_SHA256, work)) as archive:
            archive.extractall(work, filter="data")
        source = work / f"boost-{BOOST_VERSION}"
        subprocess.run(["cmd", "/c", "bootstrap.bat"], cwd=source, check=True)
        subprocess.run(
            [source / "b2.exe", "-d0", "install", "--with-headers", f"--prefix={prefix / 'boost'}"],
            cwd=source,
            check=True,
        )

    copy_cpp_runtime(prefix / "crt")


def copy_cpp_runtime(destination: Path) -> None:
    """Copies the C++ runtime DLLs of the newest MSVC toolset, for delvewheel to bundle them instead of the older ones in
    System32. A module can't run on a runtime older than the toolset that built it."""
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    installation = subprocess.run(
        [vswhere, "-latest", "-products", "*", "-property", "installationPath"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    runtimes = (Path(installation) / "VC" / "Redist" / "MSVC").glob("*/x64/Microsoft.VC*.CRT")
    newest = max(
        (runtime for runtime in runtimes if runtime.parents[1].name[0].isdigit()),
        key=lambda runtime: tuple(int(part) for part in runtime.parents[1].name.split(".")),
    )
    destination.mkdir()
    for dll in newest.glob("msvcp140*.dll"):
        shutil.copy2(dll, destination)
    print(f"Copied the C++ runtime from {newest}", flush=True)


if __name__ == "__main__":
    main()
