import pathlib
import re

import pytest
import tilelang
import tilelang.language as T


def _maca_common_h_path() -> pathlib.Path:
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    return repo_root / "src" / "tl_templates" / "maca" / "common.h"


def test_maca_common_h_separates_fast_mul2_fma2_from_strict_rn():
    """Check the packed fast path and separate explicit RN operations."""
    src = _maca_common_h_path().read_text()

    def _body(sig_regex: str) -> str:
        m = re.search(sig_regex + r"\s*\{(.*?)\}(?=\n)", src, re.S)
        assert m is not None, f"Definition not found for {sig_regex}"
        return m.group(1)

    mul2_body = _body(r"TL_DEVICE\s+float2\s+mul2\s*\(\s*float2\s+a\s*,\s*float2\s+b\s*\)")
    fast_mul, fallback = mul2_body.split("#else")
    assert "__builtin_mxc_pk_fma_f32(" in fast_mul
    assert "__fmul_rn" not in fast_mul
    assert "__fmul_rn" in fallback

    fma2_body = _body(r"TL_DEVICE\s+float2\s+fma2\s*\(\s*float2\s+a\s*,\s*float2\s+b\s*,\s*float2\s+c\s*\)")
    assert "__fmaf_rn" not in fma2_body, f"fma2(float2, float2, float2) must not call __fmaf_rn: {fma2_body}"
    assert "a.x * b.x + c.x" in fma2_body and "a.y * b.y + c.y" in fma2_body

    mul2_rn_body = _body(r"TL_DEVICE\s+float2\s+mul2_rn\s*\(\s*float2\s+a\s*,\s*float2\s+b\s*\)")
    assert "__fmul_rn" in mul2_rn_body

    fma2_rn_body = _body(r"TL_DEVICE\s+float2\s+fma2_rn\s*\(\s*float2\s+a\s*,\s*float2\s+b\s*,\s*float2\s+c\s*\)")
    assert "__fmaf_rn" in fma2_rn_body

    for half_ty in ("maca_bfloat162", "half2"):
        body = _body(rf"TL_DEVICE\s+{half_ty}\s+mul2_rn\s*\(\s*{half_ty}\s+a\s*,\s*{half_ty}\s+b\s*\)")
        assert "__hmul2_rn" in body


def test_maca_explicit_fma2_is_fused():
    """Direct T.fma2 must not depend on the compiler contracting a multiply and add."""
    if tilelang.tvm.get_global_func("target.build.tilelang_maca_without_compile", allow_missing=True) is None:
        pytest.skip("MACA codegen is not enabled")

    @T.prim_func
    def main(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32), C: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=64):
            idx = T.Ramp(T.get_thread_binding() * 2, 1, 2)
            C[idx] = T.fma2(A[idx], B[idx], C[idx])

    source = tilelang.lower(main, target="maca").kernel_source
    assert "tl::fma2_rn(" in source


def _is_maca_gpu_available() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        return pathlib.Path("/opt/maca").exists()
    except Exception:
        return False


@pytest.mark.skipif(not _is_maca_gpu_available(), reason="Requires MetaX MACA GPU")
@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("explicit", [False, True], ids=["vectorized", "mul2"])
def test_maca_fp32x2_mul_signed_zero(fast_math, explicit):
    """A packed multiply must preserve the XOR of the operand signs for zero."""
    import torch

    @T.prim_func
    def main(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32), C: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=64):
            base = T.get_thread_binding() * 2
            if explicit:
                idx = T.Ramp(base, 1, 2)
                C[idx] = T.mul2(A[idx], B[idx])
            else:
                for j in T.vectorized(2):
                    C[base + j] = A[base + j] * B[base + j]

    kernel = tilelang.compile(
        main, out_idx=[2], target="maca", pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: fast_math}
    )
    assert "tl::mul2(" in kernel.get_kernel_source()
    a = torch.tensor([-0.0, 0.0, 1.0, -1.0, 0.0, -0.0, -0.0, -0.0], dtype=torch.float32).repeat(16)
    b = torch.tensor([1.0, -1.0, -0.0, -0.0, 1.0, -1.0, -0.0, 0.0], dtype=torch.float32).repeat(16)
    actual = kernel(a.cuda(), b.cuda()).cpu()
    # Floating-point equality alone considers +0 and -0 equal.
    assert torch.equal(actual.view(torch.int32), (a * b).view(torch.int32))


@pytest.mark.skipif(not _is_maca_gpu_available(), reason="Requires MetaX MACA GPU")
def test_maca_ordinary_vectorized_fp32_uses_mul2_and_fma2_not_rn():
    """Ordinary vectorized FP32 multiply/FMA lowers to tl::mul2/tl::fma2, not _rn."""
    import torch

    M, N = 16, 512

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )
    def vec2_math_kernel():
        @T.prim_func
        def main(
            A: T.Tensor((M, N), T.float32),
            B: T.Tensor((M, N), T.float32),
            C: T.Tensor((M, N), T.float32),
            Scale: T.Tensor((M,), T.float32),
            OutMul: T.Tensor((M, N), T.float32),
            OutFma: T.Tensor((M, N), T.float32),
        ):
            with T.Kernel(1, threads=128):
                acc_a = T.alloc_fragment((M, N), T.float32)
                acc_b = T.alloc_fragment((M, N), T.float32)
                acc_c = T.alloc_fragment((M, N), T.float32)
                sc = T.alloc_fragment((M,), T.float32)
                T.copy(A, acc_a)
                T.copy(B, acc_b)
                T.copy(C, acc_c)
                T.copy(Scale, sc)
                for i, j in T.Parallel(M, N):
                    acc_c[i, j] = acc_a[i, j] * acc_b[i, j] + acc_c[i, j]
                for i, j in T.Parallel(M, N):
                    acc_a[i, j] = acc_a[i, j] * sc[i]
                T.copy(acc_a, OutMul)
                T.copy(acc_c, OutFma)

        return main

    kernel = vec2_math_kernel()
    src = kernel.get_kernel_source()
    assert "tl::mul2(" in src, f"Expected vectorized tl::mul2 in MACA codegen:\n{src}"
    assert "tl::mul2_rn(" not in src, f"Ordinary multiply must not emit tl::mul2_rn:\n{src}"
    assert "tl::fma2(" in src, f"Expected vectorized tl::fma2 in MACA codegen:\n{src}"
    assert "tl::fma2_rn(" not in src, f"Ordinary mul+add must not emit tl::fma2_rn:\n{src}"

    torch.manual_seed(42)
    a = torch.randn(M, N, dtype=torch.float32, device="cuda")
    b = torch.randn(M, N, dtype=torch.float32, device="cuda")
    c = torch.randn(M, N, dtype=torch.float32, device="cuda")
    scale = torch.randn(M, dtype=torch.float32, device="cuda")
    out_mul = torch.empty_like(a)
    out_fma = torch.empty_like(a)

    kernel(a, b, c, scale, out_mul, out_fma)
    torch.cuda.synchronize()

    torch.testing.assert_close(out_mul, a * scale.unsqueeze(1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_fma, a * b + c, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _is_maca_gpu_available(), reason="Requires MetaX MACA GPU")
@pytest.mark.parametrize(
    ("dtype_str", "torch_dtype", "ab_val", "c_val"),
    [
        ("float32", "float32", 1.0 + 2.0**-23, -(1.0 + 2.0**-22)),
        ("float16", "float16", 1.0 + 2.0**-10, -(1.0 + 2.0**-9)),
        ("bfloat16", "bfloat16", 1.0 + 2.0**-7, -(1.0 + 2.0**-6)),
    ],
)
def test_maca_explicit_fmul_fma_use_rn_and_preserve_rounding_boundary(dtype_str, torch_dtype, ab_val, c_val):
    """Explicit vectorized T.fmul/T.fma emit tl::mul2_rn/tl::fma2_rn and preserve rounding boundary."""
    import torch

    ROWS, WIDTH = 4, 4

    @tilelang.jit(
        out_idx=[3, 4],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )
    def rn_kernel():
        @T.prim_func
        def main(
            A: T.Tensor((ROWS, WIDTH), dtype_str),
            B: T.Tensor((ROWS, WIDTH), dtype_str),
            C: T.Tensor((ROWS, WIDTH), dtype_str),
            OutSep: T.Tensor((ROWS, WIDTH), dtype_str),
            OutFma: T.Tensor((ROWS, WIDTH), dtype_str),
        ):
            with T.Kernel(1, threads=ROWS):
                for i in T.Parallel(ROWS):
                    for j in T.vectorized(WIDTH):
                        # Separate T.fmul rounding must NOT contract with + C into FMA.
                        OutSep[i, j] = T.fmul(A[i, j], B[i, j]) + C[i, j]
                        OutFma[i, j] = T.fma(A[i, j], B[i, j], C[i, j])

        return main

    kernel = rn_kernel()
    src = kernel.get_kernel_source()
    assert "tl::mul2_rn(" in src, f"Expected tl::mul2_rn for explicit T.fmul:\n{src}"
    assert "tl::fma2_rn(" in src, f"Expected tl::fma2_rn for explicit T.fma:\n{src}"

    tdtype = getattr(torch, torch_dtype)
    a = torch.full((ROWS, WIDTH), ab_val, dtype=tdtype, device="cuda")
    b = torch.full((ROWS, WIDTH), ab_val, dtype=tdtype, device="cuda")
    c = torch.full((ROWS, WIDTH), c_val, dtype=tdtype, device="cuda")
    out_sep, out_fma = kernel(a, b, c)
    torch.cuda.synchronize()

    # Exact separate-rounding reference vs exact fused-rounding reference:
    # (1 + 2^-p)^2 rounds to 1 + 2^-(p-1), so separate rounding + -(1 + 2^-(p-1)) == 0,
    # whereas fused FMA retains the exact 2^(-2p) tail!
    expected_sep = torch.zeros_like(a)
    expected_fma = (a.double() * b.double() + c.double()).to(tdtype)
    torch.testing.assert_close(out_sep, expected_sep, rtol=0, atol=0)
    torch.testing.assert_close(out_fma, expected_fma, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
