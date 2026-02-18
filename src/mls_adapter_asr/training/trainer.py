from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from mls_adapter_asr.data.dataset import (
    CharTokenizer,
    build_dataloader,
    build_tokenizer,
    manifests_for_split,
)
from mls_adapter_asr.models.baseline_conformer import BaselineConformerCTC
from mls_adapter_asr.models.multilingual_adapter import (
    MultilingualConfig,
    MultilingualWav2Vec2CTC,
    count_trainable_parameters,
)
from mls_adapter_asr.utils.io import write_json
from mls_adapter_asr.utils.metrics import decode_batch, macro_average, cer, wer
from mls_adapter_asr.utils.reproducibility import choose_device


@dataclass
class ExperimentResult:
    name: str
    description: str
    kind: str
    checkpoint_paths: dict[str, str]
    trainable_parameters: int
    dev_metrics: dict[str, Any]


def _flatten_targets(labels: torch.Tensor, label_lengths: torch.Tensor) -> torch.Tensor:
    targets = [labels[i, : int(length)].contiguous() for i, length in enumerate(label_lengths)]
    if not targets:
        return torch.empty(0, dtype=torch.long, device=labels.device)
    return torch.cat(targets, dim=0)


def _warmup_decay_lambda(current_step: int, warmup_steps: int, max_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    remaining = max(0, max_steps - current_step)
    decay_steps = max(1, max_steps - warmup_steps)
    return float(remaining) / float(decay_steps)


def _build_optimizer_and_scheduler(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    warmup_steps: int,
    max_steps: int,
) -> tuple[torch.optim.Optimizer, LambdaLR]:
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: _warmup_decay_lambda(step, warmup_steps=warmup_steps, max_steps=max_steps),
    )
    return optimizer, scheduler


def _run_dev_eval(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    tokenizer: CharTokenizer,
    device: torch.device,
    blank_id: int,
) -> dict[str, Any]:
    model.eval()
    language_wer: dict[str, list[float]] = {}
    language_cer: dict[str, list[float]] = {}

    with torch.no_grad():
        for batch in dataloader:
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            language_ids = batch["language_ids"].to(device)

            if isinstance(model, MultilingualWav2Vec2CTC):
                log_probs, output_lengths = model(waveforms, waveform_lengths, language_ids)
            else:
                log_probs, output_lengths = model(waveforms, waveform_lengths)

            pred_ids = decode_batch(
                log_probs,
                blank_id=blank_id,
                beam_size=1,
                output_lengths=output_lengths.cpu(),
            )
            pred_texts = [tokenizer.decode(ids) for ids in pred_ids]

            for language, ref, hyp in zip(batch["languages"], batch["transcripts"], pred_texts):
                w, _, _ = wer(ref, hyp)
                c, _, _ = cer(ref, hyp)
                language_wer.setdefault(language, []).append(w)
                language_cer.setdefault(language, []).append(c)

    per_language = {
        lang: {
            "wer": float(sum(vals) / len(vals)),
            "cer": float(sum(language_cer[lang]) / len(language_cer[lang])),
            "num_samples": len(vals),
        }
        for lang, vals in language_wer.items()
    }
    return {
        "per_language": per_language,
        "macro_wer": macro_average([stats["wer"] for stats in per_language.values()]),
        "macro_cer": macro_average([stats["cer"] for stats in per_language.values()]),
    }


def _train_loop(
    *,
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    dev_loader: torch.utils.data.DataLoader,
    tokenizer: CharTokenizer,
    device: torch.device,
    epochs: int,
    max_steps: int,
    grad_accum_steps: int,
    grad_clip_norm: float,
    mixed_precision: bool,
    lr: float,
    weight_decay: float,
    warmup_steps: int,
    log_every_steps: int,
) -> dict[str, Any]:
    model.to(device)
    ctc_loss = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)
    optimizer, scheduler = _build_optimizer_and_scheduler(
        model,
        lr=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
    )

    use_amp = mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    global_step = 0
    running_loss = 0.0
    updates = 0
    model.train()

    for epoch in range(epochs):
        progress = tqdm(train_loader, desc=f"train epoch {epoch + 1}/{epochs}", leave=False)
        optimizer.zero_grad(set_to_none=True)

        for batch in progress:
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            labels = batch["labels"].to(device)
            label_lengths = batch["label_lengths"].to(device)
            language_ids = batch["language_ids"].to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                if isinstance(model, MultilingualWav2Vec2CTC):
                    log_probs, output_lengths = model(waveforms, waveform_lengths, language_ids)
                else:
                    log_probs, output_lengths = model(waveforms, waveform_lengths)

                targets = _flatten_targets(labels, label_lengths)
                loss = ctc_loss(
                    log_probs.transpose(0, 1),
                    targets,
                    output_lengths,
                    label_lengths,
                )
                loss = loss / max(1, grad_accum_steps)

            scaler.scale(loss).backward()
            running_loss += float(loss.item())

            if (global_step + 1) % max(1, grad_accum_steps) == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                updates += 1

            global_step += 1
            if global_step % max(1, log_every_steps) == 0:
                progress.set_postfix(loss=f"{running_loss / max(1, global_step):.4f}")

            if global_step >= max_steps:
                break

        if global_step >= max_steps:
            break

    avg_loss = running_loss / max(1, global_step)
    dev_metrics = _run_dev_eval(model, dev_loader, tokenizer, device, blank_id=tokenizer.blank_id)
    return {
        "steps": global_step,
        "optimizer_updates": updates,
        "avg_train_loss": avg_loss,
        "dev": dev_metrics,
    }


def _checkpoint_path(base: Path, experiment: str, language: str | None = None) -> Path:
    if language is None:
        return base / experiment / "model.pt"
    return base / experiment / language / "model.pt"


def _save_checkpoint(path: Path, model: nn.Module, tokenizer: CharTokenizer, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "tokenizer": tokenizer.id_to_token,
            "metadata": payload,
        },
        path,
    )


def _train_baseline_experiment(
    cfg: dict[str, Any],
    experiment_name: str,
    description: str,
    tokenizer: CharTokenizer,
    language_to_id: dict[str, int],
    device: torch.device,
) -> ExperimentResult:
    paths_cfg = cfg["paths"]
    train_cfg = cfg["training"]
    global_cfg = train_cfg["global"]
    baseline_cfg = train_cfg["baseline"]
    data_cfg = cfg["data"]

    manifests_dir = Path(paths_cfg["manifests_dir"])
    ckpt_root = Path(paths_cfg["checkpoints_dir"])

    checkpoint_paths: dict[str, str] = {}
    dev_metrics: dict[str, Any] = {}
    trainable_params = 0

    for language in data_cfg["languages"]:
        train_loader = build_dataloader(
            manifests=manifests_for_split(manifests_dir, [language], split="train"),
            tokenizer=tokenizer,
            sample_rate=data_cfg["sample_rate"],
            language_to_id=language_to_id,
            batch_size=global_cfg["batch_size"],
            shuffle=True,
            num_workers=cfg["runtime"]["num_workers"],
            pin_memory=cfg["runtime"]["pin_memory"],
            seed=cfg["runtime"]["seed"],
        )
        dev_loader = build_dataloader(
            manifests=manifests_for_split(manifests_dir, [language], split="dev"),
            tokenizer=tokenizer,
            sample_rate=data_cfg["sample_rate"],
            language_to_id=language_to_id,
            batch_size=global_cfg["batch_size"],
            shuffle=False,
            num_workers=cfg["runtime"]["num_workers"],
            pin_memory=cfg["runtime"]["pin_memory"],
            seed=cfg["runtime"]["seed"],
        )

        model = BaselineConformerCTC(
            vocab_size=tokenizer.vocab_size,
            sample_rate=data_cfg["sample_rate"],
            n_mels=baseline_cfg["n_mels"],
            d_model=baseline_cfg["d_model"],
            num_heads=baseline_cfg["num_heads"],
            num_layers=baseline_cfg["num_layers"],
            ff_multiplier=baseline_cfg["ff_multiplier"],
            conv_kernel_size=baseline_cfg["conv_kernel_size"],
            dropout=baseline_cfg["dropout"],
            use_specaugment=bool(baseline_cfg.get("specaugment", True)),
        )
        trainable_params += count_trainable_parameters(model)

        summary = _train_loop(
            model=model,
            train_loader=train_loader,
            dev_loader=dev_loader,
            tokenizer=tokenizer,
            device=device,
            epochs=int(global_cfg["epochs"]),
            max_steps=int(global_cfg["max_steps"]),
            grad_accum_steps=int(global_cfg["grad_accum_steps"]),
            grad_clip_norm=float(global_cfg["grad_clip_norm"]),
            mixed_precision=bool(global_cfg["mixed_precision"]),
            lr=float(global_cfg["lr"]),
            weight_decay=float(global_cfg["weight_decay"]),
            warmup_steps=int(global_cfg["warmup_steps"]),
            log_every_steps=int(global_cfg["log_every_steps"]),
        )

        ckpt_path = _checkpoint_path(ckpt_root, experiment_name, language=language)
        _save_checkpoint(
            ckpt_path,
            model,
            tokenizer,
            payload={"experiment": experiment_name, "language": language, "summary": summary},
        )
        checkpoint_paths[language] = str(ckpt_path)
        dev_metrics[language] = summary

    macro_wer = macro_average([m["dev"]["macro_wer"] for m in dev_metrics.values()])
    macro_cer = macro_average([m["dev"]["macro_cer"] for m in dev_metrics.values()])

    return ExperimentResult(
        name=experiment_name,
        description=description,
        kind="baseline_monolingual_conformer",
        checkpoint_paths=checkpoint_paths,
        trainable_parameters=trainable_params,
        dev_metrics={
            "per_language": {lang: metrics["dev"]["per_language"][lang] for lang, metrics in dev_metrics.items()},
            "macro_wer": macro_wer,
            "macro_cer": macro_cer,
        },
    )


def _train_multilingual_experiment(
    cfg: dict[str, Any],
    experiment_name: str,
    experiment_cfg: dict[str, Any],
    description: str,
    tokenizer: CharTokenizer,
    language_to_id: dict[str, int],
    device: torch.device,
) -> ExperimentResult:
    paths_cfg = cfg["paths"]
    train_cfg = cfg["training"]
    global_cfg = train_cfg["global"]
    multi_cfg = train_cfg["multilingual"]
    data_cfg = cfg["data"]

    manifests_dir = Path(paths_cfg["manifests_dir"])
    train_loader = build_dataloader(
        manifests=manifests_for_split(manifests_dir, data_cfg["languages"], split="train"),
        tokenizer=tokenizer,
        sample_rate=data_cfg["sample_rate"],
        language_to_id=language_to_id,
        batch_size=global_cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["runtime"]["num_workers"],
        pin_memory=cfg["runtime"]["pin_memory"],
        seed=cfg["runtime"]["seed"],
    )
    dev_loader = build_dataloader(
        manifests=manifests_for_split(manifests_dir, data_cfg["languages"], split="dev"),
        tokenizer=tokenizer,
        sample_rate=data_cfg["sample_rate"],
        language_to_id=language_to_id,
        batch_size=global_cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["runtime"]["num_workers"],
        pin_memory=cfg["runtime"]["pin_memory"],
        seed=cfg["runtime"]["seed"],
    )

    model = MultilingualWav2Vec2CTC(
        vocab_size=tokenizer.vocab_size,
        num_languages=len(data_cfg["languages"]),
        model_cfg=MultilingualConfig(
            pretrained_name=multi_cfg.get("pretrained_name"),
            load_pretrained=bool(multi_cfg.get("load_pretrained", True)),
            hidden_size=int(multi_cfg["hidden_size"]),
            num_hidden_layers=int(multi_cfg["num_hidden_layers"]),
            num_attention_heads=int(multi_cfg["num_attention_heads"]),
            intermediate_size=int(multi_cfg["intermediate_size"]),
            adapter_rank=int(multi_cfg["adapter_rank"]),
            adapter_alpha=float(multi_cfg["adapter_alpha"]),
            adapter_dropout=float(multi_cfg["adapter_dropout"]),
        ),
        language_conditioned=bool(experiment_cfg.get("language_conditioning", True)),
        use_adapters=bool(experiment_cfg.get("use_adapters", True)),
        full_finetune=bool(experiment_cfg.get("full_finetune", False)),
        use_specaugment=bool(experiment_cfg.get("specaugment", multi_cfg.get("specaugment", True))),
        gradient_checkpointing=bool(global_cfg.get("gradient_checkpointing", False)),
    )

    summary = _train_loop(
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        tokenizer=tokenizer,
        device=device,
        epochs=int(global_cfg["epochs"]),
        max_steps=int(global_cfg["max_steps"]),
        grad_accum_steps=int(global_cfg["grad_accum_steps"]),
        grad_clip_norm=float(global_cfg["grad_clip_norm"]),
        mixed_precision=bool(global_cfg["mixed_precision"]),
        lr=float(global_cfg["lr"]),
        weight_decay=float(global_cfg["weight_decay"]),
        warmup_steps=int(global_cfg["warmup_steps"]),
        log_every_steps=int(global_cfg["log_every_steps"]),
    )

    ckpt_path = _checkpoint_path(Path(paths_cfg["checkpoints_dir"]), experiment_name, language=None)
    _save_checkpoint(
        ckpt_path,
        model,
        tokenizer,
        payload={"experiment": experiment_name, "summary": summary, "config": experiment_cfg},
    )

    return ExperimentResult(
        name=experiment_name,
        description=description,
        kind=experiment_cfg["kind"],
        checkpoint_paths={"multilingual": str(ckpt_path)},
        trainable_parameters=count_trainable_parameters(model),
        dev_metrics=summary["dev"],
    )


def train_experiments(cfg: dict[str, Any]) -> dict[str, Any]:
    paths_cfg = cfg["paths"]
    runtime_cfg = cfg["runtime"]
    experiments_cfg = cfg["experiments"]
    manifests_dir = Path(paths_cfg["manifests_dir"])
    tokenizer_path = Path(paths_cfg["artifacts_dir"]) / "tokenizer.json"
    tokenizer = build_tokenizer(
        manifests_dir=manifests_dir,
        languages=cfg["data"]["languages"],
        out_path=tokenizer_path,
    )

    language_to_id = {language: idx for idx, language in enumerate(cfg["data"]["languages"])}
    device = choose_device(runtime_cfg["device"])

    results: list[ExperimentResult] = []
    for name in experiments_cfg["run_order"]:
        exp_cfg = experiments_cfg["definitions"][name]
        kind = exp_cfg["kind"]
        description = exp_cfg.get("description", name)

        if kind == "baseline_monolingual_conformer":
            result = _train_baseline_experiment(
                cfg=cfg,
                experiment_name=name,
                description=description,
                tokenizer=tokenizer,
                language_to_id=language_to_id,
                device=device,
            )
        else:
            result = _train_multilingual_experiment(
                cfg=cfg,
                experiment_name=name,
                experiment_cfg=exp_cfg,
                description=description,
                tokenizer=tokenizer,
                language_to_id=language_to_id,
                device=device,
            )

        results.append(result)

    payload = {
        "tokenizer_path": str(tokenizer_path),
        "experiments": [
            {
                "name": r.name,
                "kind": r.kind,
                "description": r.description,
                "checkpoint_paths": r.checkpoint_paths,
                "trainable_parameters": r.trainable_parameters,
                "dev_metrics": r.dev_metrics,
            }
            for r in results
        ],
    }
    out_path = Path(paths_cfg["metrics_dir"]) / "train_summary.json"
    write_json(out_path, payload)
    return payload
