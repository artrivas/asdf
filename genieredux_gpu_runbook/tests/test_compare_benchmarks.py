from compare_benchmarks import build_markdown


def _report(gpu: str, inference_mean: float) -> dict:
    stats = {
        "count": 100,
        "min": inference_mean,
        "max": inference_mean,
        "mean": inference_mean,
        "p50": inference_mean,
        "p95": inference_mean,
        "p99": inference_mean,
    }
    return {
        "status": "completed",
        "benchmark_valid": True,
        "gpu_model": gpu,
        "mig_detected": False,
        "peak_vram_used_gb": 4.5,
        "frames_received": 100,
        "reconnections": 0,
        "actions_replaced": 0,
        "checkpoint_hashes": {"tokenizer_sha256": "a", "guided_sha256": "b"},
        "prime_context_sha256": "c" * 64,
        "git_commit": "abc123",
        "model_config": {
            "model": "GenieRedux-G guided, Dynamics only",
            "inference_steps": 25,
            "context_frames": 8,
            "width": 64,
            "height": 64,
            "channels": 3,
            "mask_schedule": "cosine",
            "sample_temperature": 1.0,
            "precision": "fp32",
            "tf32_enabled": False,
            "torch_compile": False,
            "mixed_precision": False,
        },
        "metrics": {
            "server_inference_ms": stats,
            "action_to_frame_ms": stats,
            "approximate_overhead_ms": stats,
            "server_frame_interval_ms": stats,
            "client_interarrival_ms": stats,
            "fps_inference": 1000.0 / inference_mean,
            "fps_observed_client": 1000.0 / inference_mean,
        },
        "warnings": [],
    }


def test_build_markdown_marks_comparable_and_calculates_speedup() -> None:
    markdown = build_markdown(
        _report("Tesla T4", 200.0),
        _report("NVIDIA A100", 50.0),
        t4_path="t4.json",
        a100_path="a100.json",
    )
    assert "Comparación válida: **sí**" in markdown
    assert "4.000×" in markdown
    assert "Tesla T4" in markdown
    assert "NVIDIA A100" in markdown


def test_build_markdown_rejects_mismatched_checkpoint_identity() -> None:
    t4 = _report("T4", 200.0)
    a100 = _report("A100", 50.0)
    a100["checkpoint_hashes"]["guided_sha256"] = "different"
    markdown = build_markdown(t4, a100, t4_path="t4.json", a100_path="a100.json")
    assert "Comparación válida: **no**" in markdown
    assert "Hashes de checkpoints idénticos | FAIL" in markdown
