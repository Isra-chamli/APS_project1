"""
Évaluation d'une affectation.
Une affectation est une liste `aff` de longueur n : aff[i] = indice de l'entrepôt qui sert le point i.

La consommation de capacité du point i chez l'entrepôt j est inst["conso"][i][j].
Pour nos données générées, elle vaut la demande du point (la même chez tous les entrepôts).
Pour les instances OR-Library (GAP), elle peut dépendre de l'entrepôt.
"""


def charges(inst, aff):
    """Quantité totale affectée à chaque entrepôt."""
    ch = [0] * len(inst["entrepots"])
    for i, j in enumerate(aff):
        ch[j] += inst["conso"][i][j]
    return ch


def cout_total(inst, aff):
    return sum(inst["cout"][i][j] for i, j in enumerate(aff))


def depassement(inst, aff):
    """Somme des dépassements de capacité (0 si la solution est réalisable)."""
    ch = charges(inst, aff)
    return sum(max(0, ch[j] - e["capacite"]) for j, e in enumerate(inst["entrepots"]))


def indicateurs(inst, aff):
    """Indicateurs affichés dans le tableau de bord 1."""
    ch = charges(inst, aff)
    E = inst["entrepots"]
    utilises = [j for j in range(len(E)) if ch[j] > 0]
    dist = inst.get("distance")          # absente pour les instances OR-Library
    return {
        "cout_total": round(cout_total(inst, aff), 2),
        "realisable": depassement(inst, aff) == 0,
        "entrepots_utilises": len(utilises),
        "taux_utilisation_moyen_%": round(100 * sum(ch) / sum(e["capacite"] for e in E), 1),
        "taux_utilisation_par_entrepot_%": [round(100 * ch[j] / E[j]["capacite"], 1) for j in range(len(E))],
        "distance_moyenne_km": None if dist is None else round(sum(dist[i][j] for i, j in enumerate(aff)) / len(aff), 1),
    }
