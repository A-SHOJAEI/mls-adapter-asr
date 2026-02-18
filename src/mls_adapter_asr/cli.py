from __future__ import annotations

import argparse
from pathlib import Path

from mls_adapter_asr.config import ensure_paths, load_config
from mls_adapter_asr.data.manifests import prepare_manifests
from mls_adapter_asr.evaluation.evaluator import evaluate_experiments
from mls_adapter_asr.reporting.report import render_report_from_results
from mls_adapter_asr.training.trainer import train_experiments
from mls_adapter_asr.utils.io import write_json
from mls_adapter_asr.utils.reproducibility import get_run_metadata, set_reproducibility


def _prepare(cfg: dict) -> None:
    ensure_paths(
        cfg,
        keys=["data_root", "raw_dir", "extracted_dir", "manifests_dir", "artifacts_dir", "checkpoints_dir", "metrics_dir"],
    )


def _write_metadata(cfg: dict, stage: str) -> None:
    repro_cfg = cfg.get("reproducibility", {})
    metadata = get_run_metadata(
        save_git_commit=bool(repro_cfg.get("save_git_commit", True)),
        save_command=bool(repro_cfg.get("save_command", True)),
    )
    metadata["stage"] = stage
    write_json(Path(cfg["paths"]["artifacts_dir"]) / f"run_metadata_{stage}.json", metadata)


def cmd_data(cfg: dict) -> None:
    _prepare(cfg)
    manifests = prepare_manifests(cfg)
    write_json(
        Path(cfg["paths"]["artifacts_dir"]) / "data_summary.json",
        {
            "mode": cfg["data"]["mode"],
            "manifests": [str(path) for path in manifests],
            "languages": cfg["data"]["languages"],
        },
    )
    _write_metadata(cfg, "data")


def cmd_train(cfg: dict) -> None:
    _prepare(cfg)
    set_reproducibility(
        seed=int(cfg["runtime"]["seed"]),
        deterministic=bool(cfg["runtime"]["deterministic"]),
        cudnn_benchmark=bool(cfg["runtime"]["cudnn_benchmark"]),
    )
    summary = train_experiments(cfg)
    write_json(Path(cfg["paths"]["artifacts_dir"]) / "train_summary_copy.json", summary)
    _write_metadata(cfg, "train")


def cmd_eval(cfg: dict) -> None:
    _prepare(cfg)
    set_reproducibility(
        seed=int(cfg["runtime"]["seed"]),
        deterministic=bool(cfg["runtime"]["deterministic"]),
        cudnn_benchmark=bool(cfg["runtime"]["cudnn_benchmark"]),
    )
    evaluate_experiments(cfg)
    _write_metadata(cfg, "eval")


def cmd_report(cfg: dict) -> None:
    _prepare(cfg)
    render_report_from_results(cfg["evaluation"]["results_path"], cfg["evaluation"]["report_path"])
    _write_metadata(cfg, "report")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MLS Adapter ASR research CLI")
    parser.add_argument("command", choices=["data", "train", "eval", "report", "all"])
    parser.add_argument("--config", required=True, help="Path to config YAML")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "data":
        cmd_data(cfg)
    elif args.command == "train":
        cmd_train(cfg)
    elif args.command == "eval":
        cmd_eval(cfg)
    elif args.command == "report":
        cmd_report(cfg)
    elif args.command == "all":
        cmd_data(cfg)
        cmd_train(cfg)
        cmd_eval(cfg)
        cmd_report(cfg)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
