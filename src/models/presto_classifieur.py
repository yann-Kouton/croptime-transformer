"""Presto (Tseng et al., 2023) réglé finement pour la classification des cultures de TimeSen2Crop.

L'encodeur pré-entraîné est suivi d'une couche linéaire. Les entrées sont des composites mensuels
(voir `tenseurs_presto`) ; la position géographique est fixée au centre de l'Autriche pour toutes les séries.
"""
import os

import torch
import torch.nn as nn

from third_party.presto.single_file_presto import Presto

POIDS = os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "presto", "default_model.pt")
LATLON_AUTRICHE = (47.5, 14.5)
MOIS_DEBUT = 8   # septembre (0 = janvier)
DW_MANQUANT = 9  # classe « absent » de Dynamic World : ce flux est masqué


class PrestoClassifieur(nn.Module):
    def __init__(self, n_classes, pre_entraine=True):
        super().__init__()
        presto = Presto.construct()
        if pre_entraine:
            presto.load_state_dict(torch.load(POIDS, map_location="cpu"))
        self.encoder = presto.encoder
        self.head = nn.Linear(self.encoder.embedding_size, n_classes)

    def forward(self, x, mois, masque, pad=None):
        """x : (B, 12, 17) ; masque : (B, 12, 17), True = canal absent. `mois` et `pad` ne servent pas."""
        B, T, _ = x.shape
        dw = torch.full((B, T), DW_MANQUANT, dtype=torch.long, device=x.device)
        latlons = torch.tensor([LATLON_AUTRICHE], dtype=torch.float32, device=x.device).repeat(B, 1)
        return self.head(self.encoder(x, dw, latlons, masque.float(), month=MOIS_DEBUT, eval_task=True))
