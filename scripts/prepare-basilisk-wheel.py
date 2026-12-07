"""Build AsterMind's Basilisk wheel with the validated python-sgp4 dependency."""

import argparse
from copy import copy
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from wheel.wheelfile import WheelFile


UPSTREAM = "bsk-2.12.2"
LOCAL = UPSTREAM + "+astermind.1"


def adapt(source, staging):
    if not source.name.startswith(UPSTREAM + "-"):
        raise ValueError(f"Expected a {UPSTREAM} wheel, got {source.name}")
    output = staging / source.name.replace(UPSTREAM, LOCAL, 1)
    with WheelFile(source) as original, WheelFile(output, "w") as patched:
        for entry in original.infolist():
            if entry.is_dir() or entry.filename == original.record_path:
                continue
            data = original.read(entry)
            if entry.filename == original.dist_info_path + "/METADATA":
                for old, new in [(b"Version: 2.12.2", b"Version: 2.12.2+astermind.1"),
                                 (b"Requires-Dist: sgp4==2.25", b"Requires-Dist: sgp4==2.27")]:
                    data, count = re.subn(b"(?m)^" + re.escape(old) + rb"(?=\r?$)", new, data)
                    if count != 1:
                        raise ValueError(f"Expected one upstream metadata field {old!r}")
            target = copy(entry)
            if entry.filename.startswith((UPSTREAM + ".dist-info/", UPSTREAM + ".data/")):
                target.filename = entry.filename.replace(UPSTREAM, LOCAL, 1)
            patched.writestr(target, data)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, nargs="?", help="upstream wheel downloaded from PyPI")
    args = parser.parse_args()
    wheelhouse = Path(__file__).resolve().parents[1] / "local" / "wheels"
    wheelhouse.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=wheelhouse) as directory:
        staging = Path(directory)
        source = args.wheel
        if source is None:
            subprocess.run([sys.executable, "-m", "pip", "download", "--only-binary=:all:",
                            "--no-deps", "--index-url", "https://pypi.org/simple",
                            "--dest", directory, "bsk===2.12.2"], check=True)
            source, = staging.glob("bsk-*.whl")
        wheel = adapt(source, staging)
        print(wheel.replace(wheelhouse / wheel.name))
