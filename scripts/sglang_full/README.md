# SGLang wheel for CANN 9.2 and 9.3

The builder and installation verifier are adapted from [sgl-project/sgl-kernel-npu PR 1283, commit 19614cb](https://github.com/sgl-project/sgl-kernel-npu/tree/19614cb2e01f0eed4bb78f1ead7aa442c267e07d/.github/scripts). The accompanying [MIT license](LICENSE) applies to those scripts. This branch builds on [AkiYangDev/DeepGEMM-Ascend at e6f54c1](https://github.com/AkiYangDev/DeepGEMM-Ascend/commit/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3).

The SGLang builder produces `sgl-deepgemm-ascend` and exports `deep_gemm`. Its `cann92.nosyrk` version suffix identifies the compatibility build. Both SDKs use the same API set, including MegaGate, MegaMHC, MegaMoE and the V4.1 projections. The builder omits `batched_syrk` even on P250 so the extension can load on 9.2 without the newer ACLNN symbols. A native full build using `DG_BUILD_FULL=1` and `setup.py` keeps SYRK when the SDK provides the header.

Use a clean checkout with the CANN environment loaded, matching PyTorch and torch_npu packages, a C++20 compiler and the elfutils development headers (`libdw-dev` on Ubuntu). Build separately for each host architecture.

The SGLang builder uses the system compiler. On Ubuntu 22.04 with GCC 11, the host extension and DeepJIT use the header-only `fmt` bundled with PyTorch 2.13 because libstdc++ lacks `<format>`. Toolchains that provide `<format>` use the standard library. The builder stages the pinned DeepJIT headers in a temporary directory and leaves the submodule and the device kernel sources unchanged.

```bash
git submodule update --init --depth=1 -- third-party/deep-jit third-party/magic_enum
mkdir -p dist
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 scripts/sglang_full/build_deepgemm.py . dist
python3 scripts/sglang_full/verify_deepgemm.py . dist/sgl_deepgemm_ascend-*.whl
```

The `compile_grids.py` utility checks the 28-core and 32-core schedules offline with Bisheng. It compiles and links kernels without launching them.
