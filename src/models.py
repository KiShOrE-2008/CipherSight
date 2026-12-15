"""Deep models. All take x of shape (batch, 30, 3) and return
(category_logits (batch, 6), vpn_logit (batch,))."""
from __future__ import annotations

import torch
import torch.nn as nn

from common import CATEGORIES, N_FEATURES, SEQ_LEN

N_CLASSES = len(CATEGORIES)


def padding_mask(x):
    """True for real packets (direction column is +-1, padding is 0)."""
    return x[:, :, 1] != 0


class MultiTaskHead(nn.Module):
    def __init__(self, d_in, n_classes=N_CLASSES, hidden=64, dropout=0.3):
        super().__init__()
        self.shared = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, hidden), nn.ReLU())
        self.category_head = nn.Linear(hidden, n_classes)
        self.vpn_head = nn.Linear(hidden, 1)

    def forward(self, h):
        h = self.shared(h)
        return self.category_head(h), self.vpn_head(h).squeeze(1)


class TrafficCNN(nn.Module):
    """Main model: three Conv1D blocks, global average pooling, two heads."""

    def __init__(self, n_classes=N_CLASSES):
        super().__init__()

        def block(c_in, c_out, pool=True):
            layers = [nn.Conv1d(c_in, c_out, 3, padding=1), nn.BatchNorm1d(c_out), nn.ReLU()]
            if pool:
                layers.append(nn.MaxPool1d(2))
            return layers

        self.features = nn.Sequential(
            *block(N_FEATURES, 64), *block(64, 128), *block(128, 128, pool=False),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.head = MultiTaskHead(128, n_classes)

    def forward(self, x):              # (B, 30, 3)
        return self.head(self.features(x.transpose(1, 2)))


class TrafficLSTM(nn.Module):
    """2-layer LSTM over the real packets; last hidden state feeds the heads."""

    def __init__(self, n_classes=N_CLASSES, hidden=128, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(N_FEATURES, hidden, num_layers=layers, batch_first=True, dropout=0.2)
        self.head = MultiTaskHead(hidden, n_classes)

    def forward(self, x):
        lengths = padding_mask(x).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.head(h[-1])


class TrafficTransformer(nn.Module):
    """Transformer encoder with learned positions; masked mean pooling."""

    def __init__(self, n_classes=N_CLASSES, d_model=64, heads=4, layers=2):
        super().__init__()
        self.embed = nn.Linear(N_FEATURES, d_model)
        self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, d_model))
        nn.init.normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=4 * d_model,
                                         dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = MultiTaskHead(d_model, n_classes)

    def forward(self, x):
        mask = padding_mask(x)
        mask[:, 0] = True  # never mask every position
        h = self.encoder(self.embed(x) + self.pos[:, : x.size(1)], src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        return self.head((h * m).sum(1) / m.sum(1))


MODELS = {"cnn": TrafficCNN, "lstm": TrafficLSTM, "transformer": TrafficTransformer}


def build_model(name: str) -> nn.Module:
    return MODELS[name]()


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["model"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
