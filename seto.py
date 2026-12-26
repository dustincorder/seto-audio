import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.transforms import MelSpectrogram

SPEC = json.loads(Path(__file__).with_name("model_spec.json").read_text())


class Features(nn.Module):
    """Mono float waveforms [B, samples] at the configured sample rate."""

    def __init__(self):
        super().__init__()
        keys = "sample_rate n_fft hop_length n_mels f_min f_max mel_scale power center pad_mode normalized norm"
        assert SPEC["window"] == "hann" and SPEC["log"] == "natural"
        self.mel = MelSpectrogram(**{k: SPEC[k] for k in keys.split()})

    def forward(self, x):
        power = self.mel(x).clamp_min(SPEC["log_floor"])
        return ((power.log() - SPEC["mean"]) / SPEC["std"]).unsqueeze(1)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for width in (32, 64, 128, 256, 512):
            layers.extend([
                nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ])
            channels = width
        self.backbone = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Linear(channels, SPEC["embedding_dim"]))
        self.head = nn.Linear(SPEC["embedding_dim"], len(SPEC["moods"]))

    def forward(self, features):
        latent = self.backbone(features)
        return F.normalize(latent, dim=1), self.head(latent).sigmoid()


class MixScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * SPEC["embedding_dim"] + 5, 96),
                                 nn.ReLU(), nn.Linear(96, 6))

    def forward(self, outro, intro, features):
        values = self.net(torch.cat((outro, intro, features), dim=1))
        return values[:, :1].sigmoid(), 2 + 10 * values[:, 1:2].sigmoid(), values[:, 2:]
