"""Transformer temporel : encodage des dates réelles (jour de l'année) + masque des dates nuageuses."""
import math
import torch
import torch.nn as nn


def date_encoding(days, d_model):
    """days : (B, T) -> (B, T, d_model), encodage sinusoïdal de la date."""
    i = torch.arange(0, d_model, 2, device=days.device)
    div = torch.exp(-math.log(10000.0) * i / d_model)
    pe = torch.zeros(*days.shape, d_model, device=days.device)
    pe[..., 0::2] = torch.sin(days.unsqueeze(-1) * div)
    pe[..., 1::2] = torch.cos(days.unsqueeze(-1) * div)
    return pe


class TemporalTransformer(nn.Module):
    """Méthode proposée. `use_date_encoding` et `use_cloud_mask` servent aux ablations.

    Le remplissage (`pad`) est toujours ignoré ; les dates non claires (`cloud_mask`)
    ne le sont que si `use_cloud_mask` est vrai.
    """

    def __init__(self, n_features, n_classes, d_model=128, n_heads=4, n_layers=3, dropout=0.1,
                 use_date_encoding=True, use_cloud_mask=True):
        super().__init__()
        self.d_model, self.use_date, self.use_mask = d_model, use_date_encoding, use_cloud_mask
        self.proj = nn.Linear(n_features, d_model)
        couche = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(couche, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, days, cloud_mask=None, pad=None):
        """x : (B, T, F) ; days : (B, T) ; cloud_mask, pad : (B, T), True = à ignorer."""
        h = self.proj(x)
        if self.use_date:
            h = h + date_encoding(days, self.d_model)
        ignorer = torch.zeros_like(days, dtype=torch.bool) if pad is None else pad.clone()
        if self.use_mask and cloud_mask is not None:
            ignorer = ignorer | cloud_mask
        h = self.encoder(h, src_key_padding_mask=ignorer)
        garde = (~ignorer).unsqueeze(-1).float()
        return self.head((h * garde).sum(1) / garde.sum(1).clamp(min=1))
