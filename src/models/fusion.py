"""Fusion spectrale–phénologique : un flux de réflectances (9 bandes) et un flux d'indices (NDVI, NDRE, NDWI).

- précoce : les deux flux sont concaténés à chaque date avant le Transformer (modèle TemporalTransformer à 12 variables) ;
- intermédiaire : un encodeur par flux, puis attention croisée entre les flux, puis encodeur commun ;
- tardive : un Transformer complet par flux, les scores étant moyennés (probabilités) à l'inférence.
Tous utilisent l'encodage des dates réelles et le masque des dates non claires.
"""
import torch
import torch.nn as nn

from src.models.temporal_transformer import TemporalTransformer, date_encoding


def _couche(d, h, dropout):
    return nn.TransformerEncoderLayer(d, h, 4 * d, dropout, batch_first=True)


class FusionIntermediaire(nn.Module):
    def __init__(self, n_spec, n_ind, n_classes, d_model=128, n_heads=4, dropout=0.1):
        super().__init__()
        self.d = d_model
        self.proj_s, self.proj_i = nn.Linear(n_spec, d_model), nn.Linear(n_ind, d_model)
        self.enc_s = nn.TransformerEncoder(_couche(d_model, n_heads, dropout), 1, enable_nested_tensor=False)
        self.enc_i = nn.TransformerEncoder(_couche(d_model, n_heads, dropout), 1, enable_nested_tensor=False)
        self.cross_s = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)   # réflectances -> indices
        self.cross_i = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)   # indices -> réflectances
        self.norm_s, self.norm_i = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.melange = nn.Linear(2 * d_model, d_model)
        self.joint = nn.TransformerEncoder(_couche(d_model, n_heads, dropout), 1, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, days, cloud_mask, pad, ind):
        ignorer = pad | cloud_mask
        pe = date_encoding(days, self.d)
        hs = self.enc_s(self.proj_s(x) + pe, src_key_padding_mask=ignorer)
        hi = self.enc_i(self.proj_i(ind) + pe, src_key_padding_mask=ignorer)
        cs, _ = self.cross_s(hs, hi, hi, key_padding_mask=ignorer)
        ci, _ = self.cross_i(hi, hs, hs, key_padding_mask=ignorer)
        h = self.melange(torch.cat([self.norm_s(hs + cs), self.norm_i(hi + ci)], -1))
        h = self.joint(h, src_key_padding_mask=ignorer)
        garde = (~ignorer).unsqueeze(-1).float()
        return self.head((h * garde).sum(1) / garde.sum(1).clamp(min=1))


class FusionTardive(nn.Module):
    """Deux Transformers temporels indépendants. En entraînement, la sortie (B, 2, classes) donne un score par
    flux (perte moyenne des deux flux) ; en évaluation, la sortie est le logarithme de la moyenne des probabilités."""

    def __init__(self, n_spec, n_ind, n_classes, d_model=128, n_heads=4, n_layers=3):
        super().__init__()
        self.spec = TemporalTransformer(n_spec, n_classes, d_model, n_heads, n_layers)
        self.ind = TemporalTransformer(n_ind, n_classes, d_model, n_heads, n_layers)

    def forward(self, x, days, cloud_mask, pad, ind):
        a, b = self.spec(x, days, cloud_mask, pad), self.ind(ind, days, cloud_mask, pad)
        if self.training:
            return torch.stack([a, b], 1)
        return torch.log((torch.softmax(a, -1) + torch.softmax(b, -1)) / 2 + 1e-9)
