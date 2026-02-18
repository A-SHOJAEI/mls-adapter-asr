from __future__ import annotations

import torch
import torchaudio
from torch import nn


class SpecAugment(nn.Module):
    def __init__(self, time_masks: int = 2, time_width: int = 30, freq_masks: int = 2, freq_width: int = 8) -> None:
        super().__init__()
        self.time_masks = time_masks
        self.time_width = time_width
        self.freq_masks = freq_masks
        self.freq_width = freq_width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        if not self.training:
            return x
        bsz, time_steps, freq_bins = x.shape
        out = x.clone()
        device = out.device

        for _ in range(self.time_masks):
            widths = torch.randint(0, max(1, self.time_width), (bsz,), device=device)
            starts = torch.randint(0, max(1, time_steps), (bsz,), device=device)
            for b in range(bsz):
                end = min(time_steps, int(starts[b] + widths[b]))
                out[b, int(starts[b]):end, :] = 0

        for _ in range(self.freq_masks):
            widths = torch.randint(0, max(1, self.freq_width), (bsz,), device=device)
            starts = torch.randint(0, max(1, freq_bins), (bsz,), device=device)
            for b in range(bsz):
                end = min(freq_bins, int(starts[b] + widths[b]))
                out[b, :, int(starts[b]):end] = 0

        return out


class BaselineConformerCTC(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        sample_rate: int,
        n_mels: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        ff_multiplier: int,
        conv_kernel_size: int,
        dropout: float,
        use_specaugment: bool,
    ) -> None:
        super().__init__()
        self.n_fft = 400
        self.hop_length = 160

        self.feature_extractor = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=n_mels,
            center=False,
            power=2.0,
        )
        self.input_proj = nn.Linear(n_mels, d_model)
        self.specaugment = SpecAugment() if use_specaugment else nn.Identity()

        self.encoder = torchaudio.models.Conformer(
            input_dim=d_model,
            num_heads=num_heads,
            ffn_dim=d_model * ff_multiplier,
            num_layers=num_layers,
            depthwise_conv_kernel_size=conv_kernel_size,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, vocab_size)

    def _feature_lengths(self, audio_lengths: torch.Tensor, max_time: int) -> torch.Tensor:
        # Approximate mel frame lengths from waveform lengths.
        feat_lengths = torch.div(
            torch.clamp(audio_lengths - self.n_fft, min=0),
            self.hop_length,
            rounding_mode="floor",
        ) + 1
        feat_lengths = torch.clamp(feat_lengths, min=1, max=max_time)
        return feat_lengths

    def forward(self, waveforms: torch.Tensor, waveform_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.feature_extractor(waveforms)  # [B, F, T]
        feats = torch.log(feats.clamp_min(1e-6))
        feats = feats.transpose(1, 2)  # [B, T, F]

        feats = self.input_proj(feats)
        feats = self.specaugment(feats)

        feat_lengths = self._feature_lengths(waveform_lengths, max_time=feats.size(1))
        encoded, encoded_lengths = self.encoder(feats, feat_lengths)
        logits = self.classifier(self.dropout(encoded))
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs, encoded_lengths
