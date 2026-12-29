"""Build the SGLang DeepGEMM wheel for CANN 9.2 and 9.3 without setup.py."""

import ast
import os
import shutil
import subprocess
import sys
from contextlib import chdir
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from setuptools import Distribution, Extension, find_packages
from torch.utils.cpp_extension import include_paths


def stage_package(source, revision):
    # Keep the JIT headers and Python modules from the full source build.
    sys.path.insert(0, str(source))
    from scripts.generate_pyi import generate_pyi_file

    package = Path("deep_gemm")
    shutil.copytree(
        source / package, package, ignore=shutil.ignore_patterns("__pycache__")
    )
    generate_pyi_file("_C", source / "csrc/apis", package, exclude=("batched_syrk",))
    init = (package / "__init__.py").read_text()
    # Separate wheels and DeepJIT caches built against different PyTorch releases.
    upstream_version = next(
        line for line in init.splitlines() if line.startswith("__version__ =")
    )
    version = ast.literal_eval(upstream_version.split("=", 1)[1].strip())
    torch_version = torch.__version__.split("+", 1)[0]
    version = f"{version}+sgl.{revision[:12]}.torch{torch_version}.cann92.nosyrk"
    (package / "__init__.py").write_text(
        init.replace(upstream_version, f'__version__ = "{version}"', 1)
    )
    for name, repo in {
        "DeepGEMM": source,
        "DeepJIT": source / "third-party/deep-jit",
        "magic_enum": source / "third-party/magic_enum",
    }.items():
        shutil.copy2(repo / "LICENSE", package / f"LICENSE-{name}")
    return version


def stage_deep_jit(source):
    # Keep the pinned submodule untouched. Use the same formatting backend as
    # the host extension and the SDK's native asc symlink on both architectures.
    include = source / "third-party/deep-jit/include"
    overlay = Path.cwd() / "include"
    shutil.copytree(include, overlay)
    shutil.copy2(source / "csrc/utils/format_backend.hpp", overlay)
    for path in (overlay / "deep_jit").rglob("*.hpp"):
        header = path.read_text()
        staged = (
            header.replace('"aarch64-linux/asc/include/adv_api"', '"asc/include/adv_api"')
            .replace("#include <format>", "#include <format_backend.hpp>")
            .replace("std::format(", "dg_fmt::format(")
        )
        if staged != header:
            path.write_text(staged)
    return str(overlay)


def extension(source):
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    npu = Path(find_spec("torch_npu").origin).parent
    torch_lib = Path(torch.__file__).parent / "lib"
    return Extension(
        "deep_gemm._C",
        sources=[str(source / "csrc/python_api.cpp")],
        include_dirs=[
            str(cann / "include"),
            str(npu / "include"),
            str(npu / "include/third_party/acl/inc"),
            str(source / "deep_gemm/include"),
            stage_deep_jit(source),
            str(source / "third-party/magic_enum/include"),
            *include_paths(),
        ],
        library_dirs=[str(cann / "lib64"), str(npu / "lib"), str(torch_lib)],
        libraries=[
            "c10",
            "torch",
            "torch_cpu",
            "torch_python",
            "ascendcl",
            "hccl_fwk",
            "hccl",
            "hcomm",
            "torch_npu",
            "opapi",
            "dl",
        ],
        define_macros=[
            # A P250 build must import on 9.2, where libopapi lacks aclnnGemmSyrk.
            ("DG_DISABLE_ACLNN_SYRK", "1"),
            ("FMT_HEADER_ONLY", "1"),
            ("_GLIBCXX_USE_CXX11_ABI", str(int(torch.compiled_with_cxx11_abi()))),
            ("deep_gemm", "sgl_deep_gemm_host"),
        ],
        extra_compile_args=[
            # CANN HCC uses a sysroot without libdw-dev. Keep its headers first.
            "-idirafter",
            "/usr/include",
            "-std=c++20",
            "-O3",
            "-g0",
            "-fvisibility=hidden",
            "-fno-gnu-unique",
        ],
        extra_link_args=["-Wl,-Bsymbolic"],
    )


def build(source, output):
    revision = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD"], text=True
    ).strip()
    print(f"Building DeepGEMM-Ascend at {revision}", flush=True)
    version = stage_package(source, revision)
    dist = Distribution(
        {
            "script_name": __file__,
            "name": "sgl-deepgemm-ascend",
            "version": version,
            "packages": find_packages(include=["deep_gemm", "deep_gemm.*"]),
            "install_requires": ["tilelang"],
            "package_data": {"deep_gemm": ["_C.pyi", "LICENSE-*", "include/**/*"]},
            "ext_modules": [extension(source)],
        }
    )
    dist.get_command_obj("bdist_wheel").dist_dir = str(output)
    dist.run_command("bdist_wheel")


if __name__ == "__main__":
    source, output = (Path(arg).resolve() for arg in sys.argv[1:])
    with TemporaryDirectory() as work, chdir(work):
        build(source, output)
