"""
Module 2 - Données : matrices de distances et de temps pour la tournée d'un entrepôt.

Pour un entrepôt, le nœud 0 est l'entrepôt et les nœuds 1..k sont les points de vente affectés.
  d_ij : distance routière (km) = distance à vol d'oiseau x 1,3
  t_ij : temps de trajet (min) = d_ij / vitesse x facteur de congestion (tiré entre 1 et 1,5)
Le facteur de congestion d'un arc dépend UNIQUEMENT de la graine et des identifiants des deux points :
si l'on change l'affectation d'autres entrepôts, les matrices d'un entrepôt inchangé restent identiques
(c'est ce qui permet de ne recalculer que les entrepôts concernés).
Les temps de service sont constants (par arrêt) et s'ajoutent au temps total (pas dans t_ij).

Source A (benchmark) : lecture de fichiers TSPLIB (EUC_2D) et construction d'une instance bi-objectif
en combinant deux instances (par ex. kroA100 pour d et kroB100 pour t), comme dans la littérature.
"""

import math
import random
import re

import numpy as np

from donnees import FACTEUR_ROUTE, haversine

VITESSE_KMH = 60.0
CONGESTION = (1.0, 1.5)
TEMPS_SERVICE_MIN = 10.0


def facteur_congestion(id_a, id_b, graine, bornes=CONGESTION):
    a, b = sorted((str(id_a), str(id_b)))
    return random.Random(f"{graine}|{a}|{b}").uniform(*bornes)


def matrices_entrepot(noeuds, vitesse=VITESSE_KMH, graine=42, bornes=CONGESTION):
    """noeuds : liste de dicts {id, lat, lon}, le premier est l'entrepôt. Renvoie (d en km, t en min)."""
    k = len(noeuds)
    d, t = np.zeros((k, k)), np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            dij = FACTEUR_ROUTE * haversine(noeuds[i]["lat"], noeuds[i]["lon"], noeuds[j]["lat"], noeuds[j]["lon"])
            tij = dij / vitesse * 60 * facteur_congestion(noeuds[i]["id"], noeuds[j]["id"], graine, bornes)
            d[i, j] = d[j, i] = dij
            t[i, j] = t[j, i] = tij
    return d, t


# --------------------------------------------------------------------------- #
# TSPLIB
# --------------------------------------------------------------------------- #
def lire_tsplib(texte):
    """Renvoie la liste des coordonnées (x, y) d'un fichier TSPLIB de type EUC_2D."""
    m = re.search(r"EDGE_WEIGHT_TYPE\s*:\s*(\S+)", texte)
    if m and m.group(1) not in ("EUC_2D", "CEIL_2D"):
        raise ValueError(f"Type {m.group(1)} non géré : utilise un fichier TSPLIB EUC_2D (kroA100, berlin52...).")
    if "NODE_COORD_SECTION" not in texte:
        raise ValueError("Pas de NODE_COORD_SECTION : ce n'est pas un fichier TSPLIB à coordonnées.")
    coords = []
    corps = texte.split("NODE_COORD_SECTION", 1)[1]
    for ligne in corps.splitlines():
        p = ligne.split()
        if not p or p[0] == "EOF":
            break
        if len(p) >= 3:
            coords.append((float(p[1]), float(p[2])))
    if len(coords) < 4:
        raise ValueError("Fichier TSPLIB trop court.")
    return coords


def _matrice_euclidienne(coords):
    a = np.array(coords)
    diff = a[:, None, :] - a[None, :, :]
    return np.floor(np.sqrt((diff ** 2).sum(-1)) + 0.5)      # arrondi TSPLIB (nint)


def instance_tsplib(texte_a, texte_b, nb_arrets, nom="TSPLIB"):
    """
    Instance bi-objectif : d = distances de la 1re instance, t = distances de la 2e (mêmes indices de villes).
    Le nœud 0 (1re ville) joue le rôle d'entrepôt, les nb_arrets suivants sont les points de vente.
    """
    ca, cb = lire_tsplib(texte_a), lire_tsplib(texte_b)
    k = min(len(ca), len(cb)) - 1
    if nb_arrets > k:
        raise ValueError(f"Les fichiers ne contiennent que {k} points de vente en plus de l'entrepôt.")
    sel = list(range(nb_arrets + 1))
    d = _matrice_euclidienne([ca[i] for i in sel])
    t = _matrice_euclidienne([cb[i] for i in sel])
    ids = ["E"] + [f"V{i}" for i in sel[1:]]
    return {"entrepot": "E", "nom": nom, "ids": ids, "d": d, "t": t, "service": 0.0, "k": nb_arrets,
            "lat": None, "lon": None, "unite_d": "unités", "unite_t": "unités"}
