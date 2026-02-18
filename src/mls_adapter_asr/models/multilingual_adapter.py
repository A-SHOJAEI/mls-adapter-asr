from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from transformers import Wav2Vec2Config, Wav2Vec2Model


class HiddenSpecAugment(nn.Module):
    def __init__(self, time_masks: int = 2, time_width: int = 20, feature_masks: int = 2, feature_width: int = 16) -> None:
        super().__init__()
        self.time_masks = time_masks
        self.time_width = time_width
        self.feature_masks = feature_masks
        self.feature_width = feature_width

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [B, T, H]
        if not self.training:
            return hidden
        bsz, t, h = hidden.shape
        out = hidden.clone()
        device = hidden.device

        for _ in range(self.time_masks):
            widths = torch.randint(0, max(1, self.time_width), (bsz,), device=device)
            starts = torch.randint(0, max(1, t), (bsz,), device=device)
            for b in range(bsz):
                end = min(t, int(starts[b] + widths[b]))
                out[b, int(starts[b]):end, :] = 0

        for _ in range(self.feature_masks):
            widths = torch.randint(0, max(1, self.feature_width), (bsz,), device=device)
            starts = torch.randint(0, max(1, h), (bsz,), device=device)
            for b in range(bsz):
                end = min(h, int(starts[b] + widths[b]))
                out[b, :, int(starts[b]):end] = 0

        return out


class LoRAAdapter(nn.Module):
    def __init__(self, hidden_size: int, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scaling = alpha / max(1, rank)

        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.up(self.dropout(self.down(hidden))) * self.scaling


class AdapterBank(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        rank: int,
        alpha: float,
        dropout: float,
        num_languages: int,
        language_conditioned: bool,
    ) -> None:
        super().__init__()
        self.language_conditioned = language_conditioned
        self.num_languages = num_languages

        if language_conditioned:
            self.adapters = nn.ModuleList(
                [LoRAAdapter(hidden_size, rank, alpha, dropout) for _ in range(num_languages)]
            )
        else:
            self.shared = LoRAAdapter(hidden_size, rank, alpha, dropout)

    def forward(self, hidden: torch.Tensor, language_ids: torch.Tensor) -> torch.Tensor:
        if not self.language_conditioned:
            return self.shared(hidden)

        out = torch.zeros_like(hidden)
        for lang_id in torch.unique(language_ids):
            mask = language_ids == lang_id
            out[mask] = self.adapters[int(lang_id)](hidden[mask])
        return out


@dataclass
class MultilingualConfig:
    pretrained_name: str | None
    load_pretrained: bool
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    adapter_rank: int
    adapter_alpha: float
    adapter_dropout: float


class MultilingualWav2Vec2CTC(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_languages: int,
        model_cfg: MultilingualConfig,
        language_conditioned: bool,
        use_adapters: bool,
        full_finetune: bool,
        use_specaugment: bool,
        gradient_checkpointing: bool,
    ) -> None:
        super().__init__()
        self.use_adapters = use_adapters
        self.full_finetune = full_finetune

        if model_cfg.load_pretrained and model_cfg.pretrained_name:
            self.encoder = Wav2Vec2Model.from_pretrained(model_cfg.pretrained_name)
            hidden_size = self.encoder.config.hidden_size
            num_layers = self.encoder.config.num_hidden_layers
        else:
            config = Wav2Vec2Config(
                hidden_size=model_cfg.hidden_size,
                num_hidden_layers=model_cfg.num_hidden_layers,
                num_attention_heads=model_cfg.num_attention_heads,
                intermediate_size=model_cfg.intermediate_size,
                vocab_size=vocab_size,
            )
            self.encoder = Wav2Vec2Model(config)
            hidden_size = model_cfg.hidden_size
            num_layers = model_cfg.num_hidden_layers

        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()

        if use_adapters and not full_finetune:
            for param in self.encoder.parameters():
                param.requires_grad = False

        if use_adapters:
            self.adapter_banks = nn.ModuleList(
                [
                    AdapterBank(
                        hidden_size=hidden_size,
                        rank=model_cfg.adapter_rank,
                        alpha=model_cfg.adapter_alpha,
                        dropout=model_cfg.adapter_dropout,
                        num_languages=num_languages,
                        language_conditioned=language_conditioned,
                    )
                    for _ in range(num_layers)
                ]
            )
        else:
            self.adapter_banks = nn.ModuleList()

        self.specaugment = HiddenSpecAugment() if use_specaugment else nn.Identity()
        self.classifier = nn.Linear(hidden_size, vocab_size)

    def _attention_mask(self, lengths: torch.Tensor, max_length: int) -> torch.Tensor:
        idx = torch.arange(max_length, device=lengths.device).unsqueeze(0)
        return (idx < lengths.unsqueeze(1)).long()

    def _feature_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        if hasattr(self.encoder, "_get_feat_extract_output_lengths"):
            return self.encoder._get_feat_extract_output_lengths(lengths).long()
        return lengths

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
        language_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_mask = self._attention_mask(waveform_lengths, max_length=waveforms.size(1))
        outputs = self.encoder(
            input_values=waveforms,
            attention_mask=attn_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        hidden = outputs.last_hidden_state
        if self.use_adapters:
            adapted = torch.zeros_like(hidden)
            hidden_states = outputs.hidden_states
            for idx, bank in enumerate(self.adapter_banks):
                adapted = adapted + bank(hidden_states[idx + 1], language_ids)
            hidden = hidden + adapted / max(1, len(self.adapter_banks))

        hidden = self.specaugment(hidden)
        logits = self.classifier(hidden)
        log_probs = torch.log_softmax(logits, dim=-1)
        output_lengths = self._feature_lengths(waveform_lengths)
        output_lengths = torch.clamp(output_lengths, min=1, max=log_probs.size(1))
        return log_probs, output_lengths


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
