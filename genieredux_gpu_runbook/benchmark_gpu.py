"""
Standalone GPU latency benchmark for GenieRedux-G (guided) autoregressive inference.
Run this from inside the cloned GenieRedux repo root (neurips branch), with this
file copied next to evaluate.py / models/ / configs/, e.g.:

    cd GenieRedux
    cp /path/to/benchmark_gpu.py .
    python benchmark_gpu.py --tokenizer-ckpt checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
                             --guided-ckpt   checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
                             --n-steps 300 --inference-steps 25 --out benchmark_report.json

This intentionally does NOT reuse evaluate.py / training/evaluation.py: those
require a real Procgen CoinRun dataset (via run.sh + Hydra + Accelerate +
DataLoader) and are built for dataset-wide FID/PSNR/SSIM, not single-step
interactive latency. This script loads the two checkpoints directly and
never touches the CoinRun/Procgen environment -- you do NOT need to run
data_generation/external/install_coinrun.sh for this benchmark or for the
interactive demo.

Design notes (verified against models/dynamics.py, models/genie_redux.py,
models/tokenizer.py, models/construct_model.py, configs/tokenizer/tokenizer.yaml,
configs/dynamics/dynamics.yaml on commit 4699560d099af48c6be749d121f6584cafd50af,
branch neurips):

  - Bounded sliding context window (CONTEXT_FRAMES prior frames + 1 new frame
    per step). MaskGit.max_seq_len=4000 tokens, and each 64x64 frame with
    patch_size=4 is 256 tokens, so max context is floor(4000/256)=15 frames.
    The repo's own generate_interactive_video() keeps `start_frame = 0`
    (unbounded growth) -- fine for the paper's ~12-16 frame eval clips, but it
    WILL hit the max_seq_len assertion if you run it for 300 autoregressive
    steps unmodified. This script avoids that with a fixed-size deque.

  - Calls GenieReduxGuided.sample() once per new frame (num_frames=1), which
    runs the full path: tokenizer-encode(context) -> Dynamics.sample()
    MaskGIT loop -> tokenizer-decode. This is the same, unmodified inference
    path a live interactive loop would use -- nothing here is a shortcut.

  - IMPORTANT quirk found while reading models/dynamics.py: the
    `inference_steps` kwarg accepted by GenieReduxGuided.sample() /
    generate_interactive_video() is swallowed by Dynamics.sample()'s
    **kwargs and NEVER used. The actual number of MaskGIT steps executed is
    always `self.inference_steps`, fixed at Dynamics.__init__ time. To vary
    MaskGIT steps you MUST rebuild the model with a different
    --inference-steps value (this script does that correctly), not just
    pass a different kwarg at call time.

  - GenieReduxGuided.sample() decodes the ENTIRE window (context + new frame)
    through the tokenizer decoder every step (that's what the model's own
    code does -- decode() uses causal temporal attention over the window, so
    a single already-shown frame can't be decoded in isolation without
    re-running the decoder over its preceding context). This is the correct,
    faithful cost -- not an inefficiency introduced by this script.
"""

import time
import json
import argparse
import statistics
from collections import deque

import psutil
import torch

from genie_runtime import (
    CONTEXT_FRAMES,
    build_model,
    configure_quality_preserving_cuda,
    exact_model_config,
)

# Sliding window of prior frames kept as conditioning context.
# 9 total frames/step * 256 tokens/frame = 2304 tokens << max_seq_len=4000
# Increase cautiously if you want closer-to-training-regime context (repo's own
# eval default is 2 prime + 10 generated = 12 frames = 3072 tokens); do not
# exceed ~15 total frames or MaskGit.forward's `n <= max_seq_len` assert fires.

# Verified action table (from openai/coinrun coinrun.cpp DISCRETE_ACTIONS,
# matches README's "action index 1 = RIGHT"):
#   0 no-op | 1 RIGHT | 2 LEFT | 3 JUMP | 4 RIGHT+JUMP | 5 LEFT+JUMP | 6 DOWN
ACTION_CYCLE = [1, 2, 3, 0]  # RIGHT, LEFT, JUMP, no-op


def run_benchmark(model, device: torch.device, n_steps: int, warmup: int):
    frames = deque(maxlen=CONTEXT_FRAMES)
    actions_hist = deque(maxlen=CONTEXT_FRAMES)

    torch.manual_seed(0)
    for _ in range(CONTEXT_FRAMES):
        frames.append(torch.rand(3, 64, 64, device=device))
        actions_hist.append(0)

    all_latencies_ms = []
    process = psutil.Process(os.getpid())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    errors = []

    for step in range(n_steps):
        action_id = ACTION_CYCLE[step % len(ACTION_CYCLE)]
        actions_hist.append(action_id)

        prime_frames = torch.stack(list(frames), dim=1).unsqueeze(0)  # (1,3,CONTEXT,64,64)
        actions_tensor = torch.tensor([list(actions_hist)], dtype=torch.long, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        try:
            with torch.inference_mode():
                new_frame = model.sample(
                    prime_frames=prime_frames,
                    actions=actions_tensor,
                    num_frames=1,
                    mask_schedule="cosine",
                    sample_temperature=1.0,
                )
        except RuntimeError as e:
            msg = f"step {step}: RuntimeError: {e}"
            print(msg, flush=True)
            errors.append(msg)
            break

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) * 1000.0
        all_latencies_ms.append(latency_ms)

        new_frame_pixels = new_frame[0, :, 0].clamp(0, 1).detach()
        frames.append(new_frame_pixels)

        print(f"step {step:4d} | action {action_id} | {latency_ms:8.2f} ms", flush=True)

    warmup_latencies = all_latencies_ms[:warmup]
    steady_latencies = all_latencies_ms[warmup:]

    peak_vram_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0

    return steady_latencies, warmup_latencies, peak_vram_bytes, errors


def percentile(sorted_l, pct):
    n = len(sorted_l)
    if n == 0:
        return 0.0
    idx = min(n - 1, int(round(pct * (n - 1))))
    return sorted_l[idx]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-ckpt", type=str, required=True)
    parser.add_argument("--guided-ckpt", type=str, required=True)
    parser.add_argument("--inference-steps", type=int, default=25)
    parser.add_argument("--n-steps", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out", type=str, default="benchmark_report.json")
    args = parser.parse_args()

    errors_or_warnings = []

    if not torch.cuda.is_available():
        print("ERROR: torch.cuda.is_available() is False. No NVIDIA GPU visible to PyTorch.")
        sys.exit(1)

    device = torch.device("cuda")
    configure_quality_preserving_cuda()
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    driver_cuda_version = torch.version.cuda

    print(f"GPU: {gpu_name} | total VRAM: {total_vram_gb:.2f} GB | torch cuda build: {driver_cuda_version}")
    print(f"torch.__version__ = {torch.__version__}")

    load_t0 = time.perf_counter()
    model = build_model(args.tokenizer_ckpt, args.guided_ckpt, args.inference_steps, device)
    load_t1 = time.perf_counter()
    print(f"Model load time: {load_t1 - load_t0:.3f} s")

    steady, warmup_lat, peak_vram_bytes, errs = run_benchmark(
        model, device, n_steps=args.n_steps, warmup=args.warmup
    )
    errors_or_warnings.extend(errs)

    frames_tested = len(warmup_lat) + len(steady)
    if frames_tested < args.n_steps:
        errors_or_warnings.append(
            f"Rollout stopped early at {frames_tested}/{args.n_steps} frames."
        )

    sorted_steady = sorted(steady)
    mean_ms = statistics.mean(steady) if steady else float("nan")

    report = {
        "gpu_model": gpu_name,
        "vram_gb": round(total_vram_gb, 2),
        "driver_cuda_version": driver_cuda_version,
        "frames_tested": frames_tested,
        "latency_ms_mean": mean_ms,
        "latency_ms_median": statistics.median(steady) if steady else float("nan"),
        "latency_ms_p95": percentile(sorted_steady, 0.95),
        "latency_ms_p99": percentile(sorted_steady, 0.99),
        "fps_sustained": (1000.0 / mean_ms) if mean_ms and mean_ms > 0 else 0.0,
        "peak_vram_used_gb": round(peak_vram_bytes / (1024**3), 3),
        "meets_10fps_100ms_target": bool(mean_ms and mean_ms <= 100.0),
        "errors_or_warnings": errors_or_warnings,
        # extra fields beyond the requested schema, kept for transparency:
        "inference_steps": args.inference_steps,
        "context_frames": CONTEXT_FRAMES,
        "warmup_steps": args.warmup,
        "load_time_s": load_t1 - load_t0,
        "torch_version": torch.__version__,
        "model_config": exact_model_config(
            inference_steps=args.inference_steps,
            context_frames=CONTEXT_FRAMES,
        ),
    }

    print("\n=== RESULT ===")
    print(json.dumps(report, indent=2))

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved to {args.out}")
