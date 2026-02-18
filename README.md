# mls-adapter-asr

Language-Conditioned Adapter Routing for Low-Resource Multilingual ASR on Multilingual LibriSpeech.

## Overview

This repository implements a parameter-efficient multilingual automatic speech recognition (ASR) framework that compares language-conditioned LoRA adapters on a shared wav2vec2/XLS-R encoder against monolingual Conformer-CTC baselines. The target languages are Italian, Portuguese, and Polish from the Multilingual LibriSpeech (MLS) corpus.

## Architecture

### Baseline: Monolingual Conformer-CTC

A separate Conformer-CTC model is trained per language on 80-dimensional log-mel spectrogram features with optional SpecAugment augmentation. Each model uses AdamW optimization with warmup and linear decay scheduling, CTC loss, and beam-search decoding at inference time.

### Main Model: Multilingual wav2vec2 + Language-Conditioned LoRA

A single multilingual wav2vec2/XLS-R encoder is shared across all languages, with language-conditioned LoRA adapter banks injected at each encoder layer. At each layer, a separate low-rank adapter is routed based on the language ID of each utterance, enabling language-specific specialization with minimal additional parameters. The encoder weights are frozen during training so only the adapter parameters and CTC head are updated.

### Ablations

The framework supports the following ablation studies (defined in `configs/default.yaml`):

- **Shared LoRA**: Remove language conditioning and use a single shared LoRA adapter across all languages
- **Full fine-tune**: Remove adapters entirely and fine-tune all encoder weights
- **No SpecAugment**: Disable SpecAugment in the multilingual model

## Repository Structure

```
configs/
  default.yaml          # Full experiment configuration with MLS data paths
src/mls_adapter_asr/
  cli.py                # Command-line interface (data/train/eval/report stages)
  config.py             # YAML config loading with inheritance
  models/
    baseline_conformer.py       # Conformer-CTC with SpecAugment
    multilingual_adapter.py     # wav2vec2 + LoRA adapter banks
  training/
    trainer.py          # Training loops for baseline and multilingual experiments
  evaluation/
    evaluator.py        # CTC decoding, WER/CER computation, bootstrap significance
  reporting/
    report.py           # Markdown report generation from evaluation results
  utils/
    bootstrap.py        # Paired bootstrap resampling for significance testing
    metrics.py          # WER, CER, Levenshtein distance, CTC decoding (greedy + beam)
    reproducibility.py  # Seed control, deterministic settings, run metadata
    text.py             # Transcript normalization (NFKC, lowercase, punctuation)
    io.py               # JSON I/O helpers
```

## Data & Training

### Dataset

This project uses the [Multilingual LibriSpeech (MLS)](https://www.openslr.org/94/) corpus (OPUS release), which provides read audiobook speech data with aligned transcripts. The required language splits are:

| Language   | Tarball URL |
|------------|-------------|
| Italian    | `https://dl.fbaipublicfiles.com/mls/mls_italian_opus.tar.gz` |
| Portuguese | `https://dl.fbaipublicfiles.com/mls/mls_portuguese_opus.tar.gz` |
| Polish     | `https://dl.fbaipublicfiles.com/mls/mls_polish_opus.tar.gz` |

Checksums: `https://dl.fbaipublicfiles.com/mls/md5sum.txt`

**Note:** The MLS tarballs are large (several GB each). The data pipeline module that handles downloading, checksum verification, OPUS-to-WAV decoding, and manifest generation needs to be implemented before training can proceed. The `configs/default.yaml` file contains the full configuration including download URLs and data processing parameters.

### Prerequisites

- Python 3.10+
- PyTorch 2.5+
- GPU with sufficient VRAM (24 GB recommended for the full XLS-R 300M encoder)

### Setup

```bash
# Create virtual environment and install dependencies
make setup

# Or manually:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Running the Pipeline

The pipeline consists of four stages executed sequentially:

```bash
# Run all stages (data preparation, training, evaluation, report generation)
make all

# Or run individual stages:
make data      # Download and prepare MLS data, generate manifests
make train     # Train baseline and multilingual experiments
make eval      # Evaluate models, compute WER/CER, bootstrap significance
make report    # Generate markdown report from evaluation results
```

You can specify a custom config file:

```bash
make all CONFIG=configs/default.yaml
```

### Configuration

The experiment configuration is defined in `configs/default.yaml` and includes:

- **Data settings**: sample rate, languages, transcript normalization rules
- **Training hyperparameters**: learning rate, epochs, batch size, warmup schedule, gradient clipping
- **Model architectures**: Conformer dimensions, wav2vec2 hidden sizes, LoRA rank/alpha
- **Evaluation settings**: beam size, bootstrap sample count, baseline experiment reference
- **Experiment definitions**: which experiments and ablations to run

## Evaluation Metrics

- **Primary**: Word Error Rate (WER) per language and macro-averaged across languages
- **Secondary**: Character Error Rate (CER), trainable parameter count, real-time factor (RTF)
- **Statistical significance**: Paired bootstrap resampling with configurable sample count for confidence intervals and p-values comparing each experiment against the baseline

## Status

This repository contains the model architectures, training infrastructure, evaluation pipeline, and configuration for the full experiment. **No trained models or evaluation results are included** -- running the pipeline on the actual MLS data is required to produce results. The data pipeline module for downloading and processing MLS audio needs to be completed before the full pipeline can be executed.

## License

The Multilingual LibriSpeech dataset is released under CC BY 4.0.
