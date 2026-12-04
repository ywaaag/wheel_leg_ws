"""Build the optional MuJoCo library for cached RM collision and exact mesh ray queries."""

import argparse
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from native_stand.artifacts.io import file_sha256, write_json

ARCHIVES = {
    "mujoco": (
        "google-deepmind/mujoco",
        "refs/tags/3.8.0",
        "7c157cfd1cfccb806fba5649880af1a715d74e281c0894ee0d99a44c68af74c0",
    ),
    "lodepng": (
        "lvandeve/lodepng",
        "17d08dd26cac4d63f43af217ebd70318bfb8189c",
        "83d828c5478ffe7bad0e8ed80678ef826206becbd8cf70097b6cc4d29549389b",
    ),
    "marchingcubecpp": (
        "aparis69/MarchingCubeCpp",
        "f03a1b3ec29b1d7d865691ca8aea4f1eb2c2873d",
        "227c10b2cffe886454b92a0e9ef9f0c9e8e001d00ea156cc37c8fc43055c9ca6",
    ),
    "tinyxml2": (
        "leethomason/tinyxml2",
        "e6caeae85799003f4ca74ff26ee16a789bc2af48",
        "ab1a6700074ab4d468e46535545bb33aa4a74d794ab514fac64cc297fc7a2545",
    ),
    "tinyobjloader": (
        "tinyobjloader/tinyobjloader",
        "1421a10d6ed9742f5b2c1766d22faa6cfbc56248",
        "e334b2900380efdc19a0ea42e5e966a6a6a04831dd830dd42a80e28ce6d1e9be",
    ),
    "ccd": (
        "danfis/libccd",
        "7931e764a19ef6b21b443376c699bbc9c6d4fba8",
        "479994a86d32e2effcaad64204142000ee6b6b291fd1859ac6710aee8d00a482",
    ),
    "qhull": (
        "qhull/qhull",
        "62ccc56af071eaa478bef6ed41fd7a55d3bb2d80",
        "78029ba5d4276fab14df5ef54dd8b72a3c835ef400db022373b3488999bb6c38",
    ),
}
LICENSE_FILES = {
    "mujoco": "LICENSE",
    "lodepng": "LICENSE",
    "marchingcubecpp": "README.md",
    "tinyxml2": "LICENSE.txt",
    "tinyobjloader": "LICENSE",
    "ccd": "BSD-LICENSE",
    "qhull": "COPYING.txt",
}
LIBRARY = "libmujoco.so.3.8.0"
VERSION = "3.8.0+wheelleg.rm3"


def unpack(name, staging, archives):
    repo, ref, expected_sha = ARCHIVES[name]
    url = f"https://codeload.github.com/{repo}/tar.gz/{ref}"
    if archives is None:
        archive = staging / f"{name}.tar.gz"
        with urlopen(url, timeout=30) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    else:
        archive = archives / f"{name}.tar.gz"
    if file_sha256(archive) != expected_sha:
        raise ValueError(f"Source archive SHA256 differs: {name}")
    target = staging / name
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            parts = Path(member.name).parts
            if len(parts) == 1:
                continue
            member.name = Path(*parts[1:]).as_posix()
            source.extract(member, target, filter="data")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New runtime directory")
    parser.add_argument(
        "--archives", type=Path, help="Optional directory of pre-fetched NAME.tar.gz files"
    )
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    patches = [
        Path(__file__).with_name("patches") / f"mujoco-3.8.0-rm-{name}.patch"
        for name in ("static-flex", "ray-traversal", "world-box")
    ]
    with tempfile.TemporaryDirectory(prefix="wheel-leg-mujoco-build-") as temporary:
        staging = Path(temporary)
        sources = {name: unpack(name, staging, args.archives) for name in ARCHIVES}
        for patch in patches:
            subprocess.run(
                ["git", "apply", "--no-index", str(patch)], cwd=sources["mujoco"], check=True
            )
        build = staging / "build"
        subprocess.run(
            [
                "cmake",
                "-S",
                str(sources["mujoco"]),
                "-B",
                str(build),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DMUJOCO_BUILD_TESTS=OFF",
                "-DMUJOCO_BUILD_EXAMPLES=OFF",
                "-DMUJOCO_BUILD_SIMULATE=OFF",
                "-DMUJOCO_TEST_PYTHON_UTIL=OFF",
                *[
                    f"-DFETCHCONTENT_SOURCE_DIR_{name.upper()}={path}"
                    for name, path in sources.items()
                    if name != "mujoco"
                ],
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(build), "--target", "mujoco", "--parallel", str(args.jobs)],
            check=True,
        )
        with tempfile.TemporaryDirectory(prefix=".rm-mujoco-", dir=output.parent) as publish:
            ready = Path(publish) / "runtime"
            lib = ready / "lib" / LIBRARY
            lib.parent.mkdir(parents=True)
            shutil.copyfile(build / "lib" / LIBRARY, lib)
            for patch in patches:
                shutil.copyfile(patch, ready / patch.name)
            licenses = ready / "licenses"
            licenses.mkdir()
            for name, filename in LICENSE_FILES.items():
                shutil.copyfile(sources[name] / filename, licenses / f"{name}-{filename}")
            write_json(
                ready / "manifest.json",
                {
                    "version": VERSION,
                    "patches": {patch.name: file_sha256(patch) for patch in patches},
                    "lib": {"path": f"lib/{LIBRARY}", "sha256": file_sha256(lib)},
                    "sources": {
                        name: {"repository": repo, "ref": ref, "sha256": sha}
                        for name, (repo, ref, sha) in ARCHIVES.items()
                    },
                    "CC": os.environ.get("CC", "CMake default"),
                    "CXX": os.environ.get("CXX", "CMake default"),
                },
            )
            ready.rename(output)
    print(output / "lib")


if __name__ == "__main__":
    main()
