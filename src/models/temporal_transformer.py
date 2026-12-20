"""Transformer temporel : encodage des dates réelles (jour de l'année) + masque des dates nuageuses."""
import math
import torch
import torch.nn as nn


def date_encoding(days, d_model):
    """days : (B, T) jours depuis une date de référence -> (B, T, d_model)."""
    i = torch.arange(0, d_model, 2, device=days.device)
    div = torch.exp(-math.log(10000.0) * i / d_model)
    pe = torch.zeros(*days.shape, d_model, device=days.device)
    pe[..., 0::2] = torch.sin(days.unsqueeze(-1) * div)
    pe[..., 1::2] = torch.cos(days.unsqueeze(-1) * div)
    return pe


class TemporalTransformer(nn.Module):
    def __init__(self, n_features, n_classes, d_model=128, n_heads=4, n_layers=3,
                 use_date_encoding=True, use_cloud_mask=True):
        super().__init__()
        self.d_model, self.use_date, self.use_mask = d_model, use_date_encoding, use_cloud_mask
        self.proj = nn.Linear(n_features, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, days, cloud_mask=None):
        """x : (B, T, F); days : (B, T); cloud_mask : (B, T) True = date à ignorer."""
        h = self.proj(x)
        if self.use_date:
            h = h + date_encoding(days, self.d_model)
        pad = cloud_mask if (self.use_mask and cloud_mask is not None) else None
        h = self.encoder(h, src_key_padding_mask=pad)
        if pad is not None:
            keep = (~pad).unsqueeze(-1).float()
            h = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        else:
            h = h.mean(1)
        return self.head(h)
