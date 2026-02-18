from __future__ import annotations

from pathlib import Path
from typing import Any

from mls_adapter_asr.utils.io import read_json


def _fmt(value: float) -> str:
    if value != value:
        return "nan"
    return f"{value:.4f}"


def build_markdown_report(results: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# {results['project']['title']}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Data mode: `{results['config']['data_mode']}`")
    lines.append(f"- Languages: `{', '.join(results['config']['languages'])}`")
    lines.append(f"- Beam size: `{results['config']['beam_size']}`")
    lines.append(f"- Bootstrap samples: `{results['config']['bootstrap_samples']}`")
    lines.append("")

    lines.append("## Test Metrics")
    lines.append("")
    lines.append("| Experiment | Macro WER | Macro CER | RTF | Trainable Params |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, payload in results["experiments"].items():
        metrics = payload["metrics"]
        lines.append(
            "| "
            f"{name} | {_fmt(metrics['macro_wer'])} | {_fmt(metrics['macro_cer'])} | {_fmt(metrics['rtf'])} | {payload['trainable_parameters']} |"
        )

    lines.append("")
    lines.append("## Per-Language WER/CER")
    lines.append("")
    for name, payload in results["experiments"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Language | WER | CER | Utterances |")
        lines.append("|---|---:|---:|---:|")
        for language, stats in payload["metrics"]["per_language"].items():
            lines.append(
                f"| {language} | {_fmt(stats['wer'])} | {_fmt(stats['cer'])} | {stats['num_utterances']} |"
            )
        lines.append("")

    lines.append("## Bootstrap Significance vs Baseline")
    lines.append("")
    if not results.get("comparisons"):
        lines.append("No comparisons available.")
    else:
        for key, payload in results["comparisons"].items():
            lines.append(f"### {key}")
            lines.append("")
            lines.append("| Language | Delta WER (baseline - candidate) | 95% CI | p-value | n |")
            lines.append("|---|---:|---:|---:|---:|")
            for language, stats in payload.items():
                ci = f"[{_fmt(stats['ci_low'])}, {_fmt(stats['ci_high'])}]"
                lines.append(
                    f"| {language} | {_fmt(stats['delta_wer_mean'])} | {ci} | {_fmt(stats['p_value'])} | {stats['n']} |"
                )
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_report_from_results(results_path: str | Path, report_path: str | Path) -> None:
    results = read_json(results_path)
    report = build_markdown_report(results)
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
