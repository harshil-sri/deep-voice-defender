"""Truncated XLS-R encoder + learned layer mix + attentive statistics pooling."""

import torch
import torch.nn as nn
from transformers import Wav2Vec2Config, Wav2Vec2Model

BACKBONE = "facebook/wav2vec2-xls-r-300m"


class Detector(nn.Module):
    """forward(wave[B, T] at 16 kHz) -> logit[B]; higher = more likely REAL."""

    def __init__(self, layers=12, config=None, pretrained=True, backbone=BACKBONE):
        super().__init__()
        if pretrained:
            self.encoder = Wav2Vec2Model.from_pretrained(backbone, layerdrop=0.0, apply_spec_augment=False)
        else:  # architecture only; weights come from our own checkpoint
            self.encoder = Wav2Vec2Model(Wav2Vec2Config.from_dict(config))
        self.encoder.encoder.layers = self.encoder.encoder.layers[:layers]
        self.encoder.config.num_hidden_layers = layers
        self.encoder.feature_extractor.requires_grad_(False)
        dim = self.encoder.config.hidden_size
        self.mix = nn.Parameter(torch.zeros(layers + 1))
        self.proj = nn.Sequential(nn.Linear(dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1))
        self.attn = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))
        self.out = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, wave):
        wave = (wave - wave.mean(1, keepdim=True)) / (wave.std(1, keepdim=True) + 1e-5)
        hidden = self.encoder(wave, output_hidden_states=True).hidden_states
        weight = self.mix.softmax(0)
        h = self.proj(sum(w * x for w, x in zip(weight, hidden)))
        a = self.attn(h).float().softmax(1)
        h = h.float()
        mean = (a * h).sum(1)
        std = ((a * (h - mean.unsqueeze(1)) ** 2).sum(1) + 1e-6).sqrt()
        return self.out(torch.cat([mean, std], 1)).squeeze(1)

    def param_groups(self, lr_encoder, lr_head, weight_decay=0.01):
        enc = [p for p in self.encoder.parameters() if p.requires_grad]
        ids = {id(p) for p in self.encoder.parameters()}
        head = [p for p in self.parameters() if id(p) not in ids]
        return [{"params": enc, "lr": lr_encoder, "weight_decay": weight_decay},
                {"params": head, "lr": lr_head, "weight_decay": weight_decay}]


def save(model, path, **extra):
    torch.save({"state": {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                "config": model.encoder.config.to_dict(), "layers": len(model.encoder.encoder.layers), **extra}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Detector(ck["layers"], config=ck["config"], pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    return model.to(device).eval(), {k: v for k, v in ck.items() if k not in ("state", "config")}
