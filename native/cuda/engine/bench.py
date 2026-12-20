# Build the engine through torch.utils.cpp_extension (ninja), then run
# correctness checks and benchmarks. Intended for a later GPU turn.
#
#   D:\projects\bozkurt\.venv\Scripts\python.exe native\cuda\engine\bench.py
#
# Compile-only smoke test (no GPU work):
#   ...\python.exe native\cuda\engine\bench.py --build-only
import argparse
import os

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

import torch  # noqa: E402
from torch.utils.cpp_extension import load  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "build_torch")


def build_ext():
    os.makedirs(BUILD_DIR, exist_ok=True)
    return load(
        name="bozkurt_cuda_ext",
        sources=[
            os.path.join(HERE, "src", "bozkurt_cuda_common.cu"),
            os.path.join(HERE, "src", "bozkurt_workspace.cu"),
            os.path.join(HERE, "src", "bozkurt_swiglu.cu"),
            os.path.join(HERE, "bindings", "bozkurt_cuda_ext.cpp"),
        ],
        extra_include_paths=[os.path.join(HERE, "include")],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_86,code=sm_86",
            "--expt-relaxed-constexpr",
            # CUDA 13.x CCCL headers refuse the MSVC traditional preprocessor
            "-Xcompiler", "/Zc:preprocessor",
        ],
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        build_directory=BUILD_DIR,
        verbose=True,
    )


def reference_swiglu(gate, up):
    return torch.nn.functional.silu(gate) * up


def max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def check_correctness(ext, dtype, rows=4096, n=512):
    torch.manual_seed(0)
    dev = "cuda"
    gate = torch.randn(rows, n, device=dev, dtype=dtype)
    up = torch.randn(rows, n, device=dev, dtype=dtype)
    dout = torch.randn(rows, n, device=dev, dtype=dtype)

    gate_f = gate.float().clone().requires_grad_()
    up_f = up.float().clone().requires_grad_()
    ref = reference_swiglu(gate_f, up_f)
    ref.backward(dout.float())

    out = ext.swiglu_forward(gate, up)
    dgate, dup = ext.swiglu_backward(dout, gate, up)

    tag = str(dtype).split(".")[-1]
    print(f"  [{tag}] forward max|err| = {max_abs(out, ref):.3e}")
    print(f"  [{tag}] dgate   max|err| = {max_abs(dgate, gate_f.grad):.3e}")
    print(f"  [{tag}] dup     max|err| = {max_abs(dup, up_f.grad):.3e}")


def bench_events(fn, warmup=50, iters=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run_bench(ext, dtype, rows=8192, n=4096, iters=200):
    torch.manual_seed(0)
    dev = "cuda"
    gate = torch.randn(rows, n, device=dev, dtype=dtype)
    up = torch.randn(rows, n, device=dev, dtype=dtype)
    dout = torch.randn(rows, n, device=dev, dtype=dtype)
    elems = rows * n

    gate_f = gate.float().clone().requires_grad_()
    up_f = up.float().clone().requires_grad_()

    def eager_fwd():
        return reference_swiglu(gate, up)

    def eager_fwd_bwd():
        reference_swiglu(gate_f, up_f).backward(dout.float())

    def fused_fwd():
        return ext.swiglu_forward(gate, up)

    def fused_fwd_bwd():
        ext.swiglu_backward(dout, gate, up)

    ms_eager_f = bench_events(eager_fwd, iters=iters)
    ms_fused_f = bench_events(fused_fwd, iters=iters)
    ms_eager_fb = bench_events(eager_fwd_bwd, iters=iters)
    ms_fused_fb = bench_events(fused_fwd_bwd, iters=iters)

    def gbs(ms):
        # forward reads 2 buffers and writes 1 (fp32 bytes/elem for the total)
        return (elems * 4 * 3) / (ms / 1e3) / 1e9

    tag = str(dtype).split(".")[-1]
    print(f"\n--- dtype={tag} rows={rows} n={n} elems={elems} iters={iters} ---")
    print(f"  forward eager: {ms_eager_f:8.4f} ms   fused: {ms_fused_f:8.4f} ms   "
          f"speedup {ms_eager_f / ms_fused_f:5.2f}x   ~{gbs(ms_fused_f):7.1f} GB/s")
    print(f"  fwd+bwd eager: {ms_eager_fb:8.4f} ms   fused: {ms_fused_fb:8.4f} ms   "
          f"speedup {ms_eager_fb / ms_fused_fb:5.2f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true", help="compile, never touch the GPU")
    args = ap.parse_args()

    ext = build_ext()
    if args.build_only:
        print("build ok:", ext)
        return

    info = ext.check_device(0)
    print("device:", info)
    print("\n=== correctness ===")
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        check_correctness(ext, dtype)

    print("\n=== benchmark ===")
    for dtype in (torch.float32, torch.bfloat16):
        run_bench(ext, dtype)


if __name__ == "__main__":
    main()
