"""Copies the C++ runtime DLLs of the newest MSVC toolset into the directory given as the only argument, for delvewheel
to bundle them instead of the older ones in System32. A module can't run on a runtime older than the toolset that built
it."""

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    destination = Path(sys.argv[1])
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
    destination.mkdir(parents=True, exist_ok=True)
    for dll in newest.glob("msvcp140*.dll"):
        shutil.copy2(dll, destination)
    print(f"Copied the C++ runtime from {newest}", flush=True)


if __name__ == "__main__":
    main()
