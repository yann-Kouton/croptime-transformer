"""Baselines profondes. Toutes reçoivent le même cube : x (dates non claires mises à zéro)
et un indicateur de dates non claires, mais ni les dates réelles ni le masque d'attention."""
import torch
import torch.nn as nn

from src.models.temporal_transformer import date_encoding


class TempCNN(nn.Module):
    """CNN 1D temporel (Pelletier et al., 2019) : 3 convolutions puis couche dense."""

    def __init__(self, n_features, n_classes, n_dates, hidden=64, kernel=5, dropout=0.2):
        super().__init__()
        couches, c = [], n_features + 1
        for _ in range(3):
            couches += [nn.Conv1d(c, hidden, kernel, padding=kernel // 2), nn.BatchNorm1d(hidden),
                        nn.ReLU(), nn.Dropout(dropout)]
            c = hidden
        self.conv = nn.Sequential(*couches)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(hidden * n_dates, 256), nn.BatchNorm1d(256),
                                nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x, days, cloud_mask=None, pad=None):
        h = torch.cat([x, cloud_mask.unsqueeze(-1).float()], -1).transpose(1, 2)
        return self.fc(self.conv(h))


class LSTMClassifieur(nn.Module):
    """LSTM à 2 couches, moyenne des sorties sur les dates réelles."""

    def __init__(self, n_features, n_classes, hidden=128, couches=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features + 1, hidden, couches, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x, days, cloud_mask=None, pad=None):
        h, _ = self.lstm(torch.cat([x, cloud_mask.unsqueeze(-1).float()], -1))
        garde = (~pad).unsqueeze(-1).float()
        return self.fc((h * garde).sum(1) / garde.sum(1).clamp(min=1))


class TransformerStandard(nn.Module):
    """Transformer classique : position par rang de la date, pas de dates réelles, pas de masque nuage."""

    def __init__(self, n_features, n_classes, d_model=128, n_heads=4, n_layers=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Linear(n_features + 1, d_model)
        couche = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(couche, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, days, cloud_mask=None, pad=None):
        h = self.proj(torch.cat([x, cloud_mask.unsqueeze(-1).float()], -1))
        rang = torch.arange(x.shape[1], device=x.device).float().unsqueeze(0).expand(x.shape[0], -1)
        h = self.encoder(h + date_encoding(rang, self.d_model), src_key_padding_mask=pad)
        garde = (~pad).unsqueeze(-1).float()
        return self.head((h * garde).sum(1) / garde.sum(1).clamp(min=1))
