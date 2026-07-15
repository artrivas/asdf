"""Create the required T4-versus-A100 Markdown from two remote benchmark JSONs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping


METRIC_ROWS = (
    ("Inferencia servidor", "server_inference_ms", "ms"),
    ("Action-to-frame", "action_to_frame_ms", "ms"),
    ("Overhead aproximado", "approximate_overhead_ms", "ms"),
    ("Intervalo servidor", "server_frame_interval_ms", "ms"),
    ("Inter-arrival cliente", "client_interarrival_ms", "ms"),
)

QUALITY_KEYS = (
    "model",
    "inference_steps",
    "context_frames",
    "width",
    "height",
    "channels",
    "mask_schedule",
    "sample_temperature",
    "precision",
    "tf32_enabled",
    "torch_compile",
    "mixed_precision",
    "tokenizer",
    "dynamics",
)


def _load(path: str) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read benchmark report {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Benchmark report {source} must contain a JSON object")
    return value


def _get(mapping: Mapping[str, Any], path: str, default: Any = None) -> Any:
    current: Any = mapping
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _fmt(value: Any, digits: int = 3) -> str:
    parsed = _number(value)
    return "n/d" if parsed is None else f"{parsed:.{digits}f}"


def _metric(report: Mapping[str, Any], name: str, statistic: str) -> Any:
    return _get(report, f"metrics.{name}.{statistic}")


def _speedup(t4_ms: Any, a100_ms: Any) -> str:
    t4 = _number(t4_ms)
    a100 = _number(a100_ms)
    if t4 is None or a100 is None or a100 <= 0:
        return "n/d"
    return f"{t4 / a100:.3f}×"


def _quality_projection(report: Mapping[str, Any]) -> dict[str, Any]:
    config = report.get("model_config", {})
    if not isinstance(config, Mapping):
        return {}
    return {key: config.get(key) for key in QUALITY_KEYS if key in config}


def _hashes(report: Mapping[str, Any]) -> dict[str, Any]:
    value = report.get("checkpoint_hashes", {})
    return dict(value) if isinstance(value, Mapping) else {}


def _frames_discarded_total(report: Mapping[str, Any]) -> Any:
    value = report.get("frames_discarded", "n/d")
    if isinstance(value, Mapping):
        return value.get("total", "n/d")
    return value


def _prime_context_hash(report: Mapping[str, Any]) -> Any:
    return report.get(
        "prime_context_sha256",
        _get(report, "model_config.prime_context_sha256"),
    )


def build_markdown(
    t4: Mapping[str, Any],
    a100: Mapping[str, Any],
    *,
    t4_path: str,
    a100_path: str,
) -> str:
    checks = {
        "Configuración numérica/modelo idéntica": _quality_projection(t4)
        == _quality_projection(a100)
        and bool(_quality_projection(t4)),
        "Hashes de checkpoints idénticos": _hashes(t4) == _hashes(a100)
        and bool(_hashes(t4)),
        "Hash de prime context idéntico": bool(_prime_context_hash(t4))
        and _prime_context_hash(t4) == _prime_context_hash(a100),
        "Commit Git idéntico": bool(t4.get("git_commit"))
        and t4.get("git_commit") == a100.get("git_commit"),
        "Ambos benchmarks marcados válidos": bool(t4.get("benchmark_valid"))
        and bool(a100.get("benchmark_valid")),
        "Ambos benchmarks completados": t4.get("status") in {"ok", "complete", "completed"}
        and a100.get("status") in {"ok", "complete", "completed"},
    }
    comparison_valid = all(checks.values())

    lines = [
        "# Comparación remota T4 vs A100",
        "",
        f"- Reporte T4: `{t4_path}`",
        f"- Reporte A100: `{a100_path}`",
        f"- Comparación válida: **{'sí' if comparison_valid else 'no'}**",
        "",
        "No se exige identidad bit a bit entre arquitecturas CUDA. Este documento "
        "compara rendimiento únicamente; la comparación de píxeles se ejecuta con "
        "`compare_quality.py`.",
        "",
        "## Identidad experimental",
        "",
        "| Comprobación | Resultado |",
        "|---|---:|",
    ]
    for label, passed in checks.items():
        lines.append(f"| {label} | {'PASS' if passed else 'FAIL'} |")

    lines.extend(
        [
            "",
            "## Hardware y ejecución",
            "",
            "| Campo | T4 | A100 |",
            "|---|---:|---:|",
            f"| GPU exacta | {t4.get('gpu_model', 'n/d')} | {a100.get('gpu_model', 'n/d')} |",
            f"| MIG detectado | {t4.get('mig_detected', 'n/d')} | {a100.get('mig_detected', 'n/d')} |",
            f"| Frames recibidos | {t4.get('frames_received', 'n/d')} | {a100.get('frames_received', 'n/d')} |",
            f"| VRAM pico (GiB) | {_fmt(t4.get('peak_vram_used_gb'))} | {_fmt(a100.get('peak_vram_used_gb'))} |",
            f"| Reconexiones | {t4.get('reconnections', 'n/d')} | {a100.get('reconnections', 'n/d')} |",
            f"| Errores WebSocket | {_get(t4, 'websocket_errors.count', 'n/d')} | {_get(a100, 'websocket_errors.count', 'n/d')} |",
            f"| Acciones sustituidas | {t4.get('actions_replaced', 'n/d')} | {a100.get('actions_replaced', 'n/d')} |",
            f"| Frames descartados | {_frames_discarded_total(t4)} | {_frames_discarded_total(a100)} |",
            "",
            "## Latencia",
            "",
            "| Métrica | Estadística | T4 | A100 | Speedup A100 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for label, metric_name, unit in METRIC_ROWS:
        for statistic in ("mean", "p50", "p95", "p99"):
            t4_value = _metric(t4, metric_name, statistic)
            a100_value = _metric(a100, metric_name, statistic)
            lines.append(
                f"| {label} | {statistic} ({unit}) | {_fmt(t4_value)} | "
                f"{_fmt(a100_value)} | {_speedup(t4_value, a100_value)} |"
            )

    t4_fps = _get(t4, "metrics.fps_inference")
    a100_fps = _get(a100, "metrics.fps_inference")
    t4_observed = _get(t4, "metrics.fps_observed_client")
    a100_observed = _get(a100, "metrics.fps_observed_client")
    lines.extend(
        [
            "",
            "## FPS",
            "",
            "| Métrica | T4 | A100 |",
            "|---|---:|---:|",
            f"| FPS de inferencia | {_fmt(t4_fps)} | {_fmt(a100_fps)} |",
            f"| FPS observado por cliente | {_fmt(t4_observed)} | {_fmt(a100_observed)} |",
            "",
            "## Configuración fija",
            "",
            f"```json\n{json.dumps(_quality_projection(t4), indent=2, ensure_ascii=False)}\n```",
            "",
            "## Advertencias",
            "",
        ]
    )
    warnings: list[str] = []
    for label, passed in checks.items():
        if not passed:
            warnings.append(f"Fallo de comparabilidad: {label}.")
    for hardware, report in (("T4", t4), ("A100", a100)):
        for warning in report.get("warnings", []) or []:
            warnings.append(f"{hardware}: {warning}")
        if report.get("mig_detected"):
            warnings.append(
                f"{hardware}: se detectó MIG; interpretar el resultado usando el perfil exacto, no solo el nombre comercial."
            )
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- Ninguna advertencia registrada por los reportes.")
    lines.extend(
        [
            "",
            "La aceptabilidad interactiva debe juzgarse con la latencia action-to-frame "
            "observada y una prueba humana; no se infiere ni se promete un objetivo de 10 FPS.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--t4", default="reports/benchmark_remote_T4.json")
    parser.add_argument("--a100", default="reports/benchmark_remote_A100.json")
    parser.add_argument("--out", default="reports/comparison_T4_vs_A100.md")
    args = parser.parse_args()
    try:
        t4 = _load(args.t4)
        a100 = _load(args.a100)
        markdown = build_markdown(t4, a100, t4_path=args.t4, a100_path=args.a100)
    except ValueError as exc:
        parser.error(str(exc))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")
    print(f"Saved comparison to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
