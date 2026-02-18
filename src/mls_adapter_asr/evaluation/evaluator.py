from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from mls_adapter_asr.data.dataset import CharTokenizer, build_dataloader, manifests_for_split
from mls_adapter_asr.models.baseline_conformer import BaselineConformerCTC
from mls_adapter_asr.models.multilingual_adapter import (
    MultilingualConfig,
    MultilingualWav2Vec2CTC,
)
from mls_adapter_asr.reporting.report import build_markdown_report
from mls_adapter_asr.utils.bootstrap import paired_bootstrap
from mls_adapter_asr.utils.io import read_json, write_json
from mls_adapter_asr.utils.metrics import cer, decode_batch, macro_average, wer
from mls_adapter_asr.utils.reproducibility import choose_device


def _load_checkpoint(path: str, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def _flatten_predictions(
    references: list[str],
    hypotheses: list[str],
    utt_ids: list[str],
    languages: list[str],
) -> dict[str, dict[str, Any]]:
    payload: dict[str, dict[str, Any]] = {}
    for utt_id, language, ref, hyp in zip(utt_ids, languages, references, hypotheses):
        w, w_edits, w_ref_len = wer(ref, hyp)
        c, c_edits, c_ref_len = cer(ref, hyp)
        composite_id = f"{language}:{utt_id}"
        payload[composite_id] = {
            "language": language,
            "utt_id": utt_id,
            "reference": ref,
            "hypothesis": hyp,
            "wer": w,
            "wer_edits": w_edits,
            "wer_ref_len": w_ref_len,
            "cer": c,
            "cer_edits": c_edits,
            "cer_ref_len": c_ref_len,
        }
    return payload


def _aggregate_language_metrics(per_utt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_language: dict[str, dict[str, Any]] = {}
    for record in per_utt.values():
        language = record["language"]
        stats = by_language.setdefault(
            language,
            {
                "wer_edits": 0,
                "wer_ref_len": 0,
                "cer_edits": 0,
                "cer_ref_len": 0,
                "utt_wers": [],
            },
        )
        stats["wer_edits"] += record["wer_edits"]
        stats["wer_ref_len"] += record["wer_ref_len"]
        stats["cer_edits"] += record["cer_edits"]
        stats["cer_ref_len"] += record["cer_ref_len"]
        stats["utt_wers"].append(record["wer"])

    per_language: dict[str, Any] = {}
    for language, stats in by_language.items():
        per_language[language] = {
            "wer": stats["wer_edits"] / max(1, stats["wer_ref_len"]),
            "cer": stats["cer_edits"] / max(1, stats["cer_ref_len"]),
            "num_utterances": len(stats["utt_wers"]),
        }
    return per_language


def _benchmark_rtf(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    is_multilingual: bool,
    max_batches: int,
    sample_rate: int,
) -> float:
    model.eval()
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= max_batches:
                break
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            language_ids = batch["language_ids"].to(device)

            start = time.perf_counter()
            if is_multilingual:
                _ = model(waveforms, waveform_lengths, language_ids)
            else:
                _ = model(waveforms, waveform_lengths)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_infer_sec += time.perf_counter() - start
            total_audio_sec += float(waveform_lengths.sum().item()) / sample_rate

    if total_audio_sec == 0:
        return float("nan")
    return total_infer_sec / total_audio_sec


def _load_baseline_model(cfg: dict[str, Any], tokenizer: CharTokenizer) -> BaselineConformerCTC:
    baseline_cfg = cfg["training"]["baseline"]
    return BaselineConformerCTC(
        vocab_size=tokenizer.vocab_size,
        sample_rate=cfg["data"]["sample_rate"],
        n_mels=baseline_cfg["n_mels"],
        d_model=baseline_cfg["d_model"],
        num_heads=baseline_cfg["num_heads"],
        num_layers=baseline_cfg["num_layers"],
        ff_multiplier=baseline_cfg["ff_multiplier"],
        conv_kernel_size=baseline_cfg["conv_kernel_size"],
        dropout=baseline_cfg["dropout"],
        use_specaugment=False,
    )


def _load_multilingual_model(
    cfg: dict[str, Any],
    tokenizer: CharTokenizer,
    experiment_cfg: dict[str, Any],
) -> MultilingualWav2Vec2CTC:
    mcfg = cfg["training"]["multilingual"]
    model_cfg = MultilingualConfig(
        pretrained_name=mcfg.get("pretrained_name"),
        load_pretrained=False,
        hidden_size=int(mcfg["hidden_size"]),
        num_hidden_layers=int(mcfg["num_hidden_layers"]),
        num_attention_heads=int(mcfg["num_attention_heads"]),
        intermediate_size=int(mcfg["intermediate_size"]),
        adapter_rank=int(mcfg["adapter_rank"]),
        adapter_alpha=float(mcfg["adapter_alpha"]),
        adapter_dropout=float(mcfg["adapter_dropout"]),
    )
    return MultilingualWav2Vec2CTC(
        vocab_size=tokenizer.vocab_size,
        num_languages=len(cfg["data"]["languages"]),
        model_cfg=model_cfg,
        language_conditioned=bool(experiment_cfg.get("language_conditioning", True)),
        use_adapters=bool(experiment_cfg.get("use_adapters", True)),
        full_finetune=bool(experiment_cfg.get("full_finetune", False)),
        use_specaugment=False,
        gradient_checkpointing=False,
    )


def _evaluate_loader(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    tokenizer: CharTokenizer,
    device: torch.device,
    beam_size: int,
    is_multilingual: bool,
) -> dict[str, dict[str, Any]]:
    model.eval()
    per_utt: dict[str, dict[str, Any]] = {}

    with torch.no_grad():
        for batch in dataloader:
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            language_ids = batch["language_ids"].to(device)

            if is_multilingual:
                log_probs, output_lengths = model(waveforms, waveform_lengths, language_ids)
            else:
                log_probs, output_lengths = model(waveforms, waveform_lengths)

            token_sequences = decode_batch(
                log_probs,
                blank_id=tokenizer.blank_id,
                beam_size=beam_size,
                output_lengths=output_lengths.cpu(),
            )
            hypotheses = [tokenizer.decode(seq) for seq in token_sequences]

            chunk = _flatten_predictions(
                references=batch["transcripts"],
                hypotheses=hypotheses,
                utt_ids=batch["utt_ids"],
                languages=batch["languages"],
            )
            per_utt.update(chunk)

    return per_utt


def evaluate_experiments(cfg: dict[str, Any]) -> dict[str, Any]:
    paths_cfg = cfg["paths"]
    eval_cfg = cfg["evaluation"]
    experiments_cfg = cfg["experiments"]["definitions"]
    device = choose_device(cfg["runtime"]["device"])

    train_summary_path = Path(paths_cfg["metrics_dir"]) / "train_summary.json"
    if not train_summary_path.exists():
        raise FileNotFoundError(f"Missing train summary: {train_summary_path}")

    train_summary = read_json(train_summary_path)
    tokenizer = CharTokenizer.load(train_summary["tokenizer_path"])
    language_to_id = {language: idx for idx, language in enumerate(cfg["data"]["languages"])}
    manifests_dir = Path(paths_cfg["manifests_dir"])

    test_loader_all = build_dataloader(
        manifests=manifests_for_split(manifests_dir, cfg["data"]["languages"], split="test"),
        tokenizer=tokenizer,
        sample_rate=cfg["data"]["sample_rate"],
        language_to_id=language_to_id,
        batch_size=eval_cfg.get("benchmark_batch_size", 1),
        shuffle=False,
        num_workers=cfg["runtime"]["num_workers"],
        pin_memory=cfg["runtime"]["pin_memory"],
        seed=cfg["runtime"]["seed"],
    )

    experiment_results: dict[str, Any] = {}
    utterance_metrics: dict[str, dict[str, dict[str, Any]]] = {}

    for trained_exp in train_summary["experiments"]:
        name = trained_exp["name"]
        kind = trained_exp["kind"]
        exp_cfg = experiments_cfg[name]

        if kind == "baseline_monolingual_conformer":
            per_utt: dict[str, dict[str, Any]] = {}
            rtfs: list[float] = []
            for language, ckpt_path in trained_exp["checkpoint_paths"].items():
                model = _load_baseline_model(cfg, tokenizer)
                checkpoint = _load_checkpoint(ckpt_path, device)
                model.load_state_dict(checkpoint["model_state"])
                model.to(device)

                test_loader = build_dataloader(
                    manifests=manifests_for_split(manifests_dir, [language], split="test"),
                    tokenizer=tokenizer,
                    sample_rate=cfg["data"]["sample_rate"],
                    language_to_id=language_to_id,
                    batch_size=cfg["training"]["global"]["batch_size"],
                    shuffle=False,
                    num_workers=cfg["runtime"]["num_workers"],
                    pin_memory=cfg["runtime"]["pin_memory"],
                    seed=cfg["runtime"]["seed"],
                )
                per_utt.update(
                    _evaluate_loader(
                        model,
                        test_loader,
                        tokenizer,
                        device,
                        beam_size=int(eval_cfg["beam_size"]),
                        is_multilingual=False,
                    )
                )
                rtfs.append(
                    _benchmark_rtf(
                        model,
                        test_loader,
                        device,
                        is_multilingual=False,
                        max_batches=int(eval_cfg["benchmark_num_batches"]),
                        sample_rate=int(cfg["data"]["sample_rate"]),
                    )
                )

            per_language = _aggregate_language_metrics(per_utt)
            experiment_results[name] = {
                "kind": kind,
                "description": trained_exp["description"],
                "trainable_parameters": trained_exp["trainable_parameters"],
                "checkpoint_paths": trained_exp["checkpoint_paths"],
                "metrics": {
                    "per_language": per_language,
                    "macro_wer": macro_average([m["wer"] for m in per_language.values()]),
                    "macro_cer": macro_average([m["cer"] for m in per_language.values()]),
                    "rtf": macro_average(rtfs),
                },
            }
            utterance_metrics[name] = per_utt
        else:
            ckpt_path = trained_exp["checkpoint_paths"]["multilingual"]
            model = _load_multilingual_model(cfg, tokenizer, exp_cfg)
            checkpoint = _load_checkpoint(ckpt_path, device)
            model.load_state_dict(checkpoint["model_state"])
            model.to(device)

            per_utt = _evaluate_loader(
                model,
                test_loader_all,
                tokenizer,
                device,
                beam_size=int(eval_cfg["beam_size"]),
                is_multilingual=True,
            )
            per_language = _aggregate_language_metrics(per_utt)
            experiment_results[name] = {
                "kind": kind,
                "description": trained_exp["description"],
                "trainable_parameters": trained_exp["trainable_parameters"],
                "checkpoint_paths": trained_exp["checkpoint_paths"],
                "metrics": {
                    "per_language": per_language,
                    "macro_wer": macro_average([m["wer"] for m in per_language.values()]),
                    "macro_cer": macro_average([m["cer"] for m in per_language.values()]),
                    "rtf": _benchmark_rtf(
                        model,
                        test_loader_all,
                        device,
                        is_multilingual=True,
                        max_batches=int(eval_cfg["benchmark_num_batches"]),
                        sample_rate=int(cfg["data"]["sample_rate"]),
                    ),
                },
            }
            utterance_metrics[name] = per_utt

    baseline_name = eval_cfg["baseline_experiment"]
    if baseline_name not in utterance_metrics:
        raise KeyError(f"Baseline experiment '{baseline_name}' missing from evaluated experiments")

    comparisons: dict[str, Any] = {}
    baseline_utt = utterance_metrics[baseline_name]
    for name, exp_utt in utterance_metrics.items():
        if name == baseline_name:
            continue

        language_stats: dict[str, Any] = {}
        for language in cfg["data"]["languages"]:
            baseline_values: list[float] = []
            candidate_values: list[float] = []
            for utt_id, record in baseline_utt.items():
                if record["language"] != language:
                    continue
                if utt_id not in exp_utt:
                    continue
                baseline_values.append(record["wer"])
                candidate_values.append(exp_utt[utt_id]["wer"])

            if not baseline_values:
                continue
            bootstrap = paired_bootstrap(
                baseline_values,
                candidate_values,
                num_samples=int(eval_cfg["bootstrap_samples"]),
                seed=int(cfg["runtime"]["seed"]),
            )
            language_stats[language] = {
                "delta_wer_mean": bootstrap.delta_mean,
                "ci_low": bootstrap.ci_low,
                "ci_high": bootstrap.ci_high,
                "p_value": bootstrap.p_value,
                "n": len(baseline_values),
            }

        comparisons[f"{name}_vs_{baseline_name}"] = language_stats

    results = {
        "project": cfg["project"],
        "config": {
            "data_mode": cfg["data"]["mode"],
            "languages": cfg["data"]["languages"],
            "beam_size": eval_cfg["beam_size"],
            "bootstrap_samples": eval_cfg["bootstrap_samples"],
        },
        "experiments": experiment_results,
        "comparisons": comparisons,
    }

    results_path = Path(eval_cfg["results_path"])
    write_json(results_path, results)

    report_path = Path(eval_cfg["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_markdown_report(results), encoding="utf-8")
    return results
