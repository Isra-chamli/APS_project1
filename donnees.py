"""
Module 1 - Données : génération, lecture et écriture des instances.

Une instance contient :
  - des entrepôts (id, nom, lat, lon, capacité Q_j)
  - des points de vente (id, lat, lon, demande d_i)
  - la matrice des distances (km) et la matrice des coûts c_ij

Formule du coût (justification) :
  c_ij = d_i x dist_ij x cu
  - d_i      : demande du point de vente (unités livrées)
  - dist_ij  : distance routière estimée (km) = distance à vol d'oiseau x 1,3
  - cu       : coût unitaire de transport (TND par unité et par km)
  => plus le magasin est loin et plus il commande, plus il coûte cher à servir.
"""

import json
import math
import numpy as np

# Villes tunisiennes utilisées comme centres (entrepôts et zones de clientèle)
VILLES = [
    ("Tunis", 36.80, 10.18), ("Sfax", 34.74, 10.76), ("Sousse", 35.83, 10.64),
    ("Bizerte", 37.27, 9.87), ("Gabès", 33.88, 10.10), ("Kairouan", 35.68, 10.10),
    ("Gafsa", 34.43, 8.78), ("Nabeul", 36.45, 10.73), ("Béja", 36.73, 9.18),
    ("Médenine", 33.35, 10.50), ("Monastir", 35.77, 10.83), ("Kasserine", 35.17, 8.83),
]

FACTEUR_ROUTE = 1.3      # distance route ≈ 1,3 x distance à vol d'oiseau
COUT_UNITAIRE = 0.05     # TND par unité et par km


def haversine(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau en km entre deux points GPS."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def calculer_matrices(inst):
    """Ajoute à l'instance la matrice des distances (km) et des coûts c_ij."""
    E, P = inst["entrepots"], inst["points_vente"]
    dist = [[FACTEUR_ROUTE * haversine(p["lat"], p["lon"], e["lat"], e["lon"]) for e in E] for p in P]
    cout = [[p["demande"] * dist[i][j] * inst.get("cout_unitaire", COUT_UNITAIRE)
             for j in range(len(E))] for i, p in enumerate(P)]
    inst["distance"] = dist
    inst["cout"] = cout
    # consommation de capacité : la demande du magasin, la même chez tous les entrepôts
    inst["conso"] = [[p["demande"]] * len(E) for p in P]
    return inst


def generer_instance(m, n, taux_capacite=1.3, graine=42, nom=None):
    """
    Génère une instance aléatoire reproductible.
      m : nombre d'entrepôts, n : nombre de points de vente
      taux_capacite : capacité totale / demande totale (1,2 à 1,5 conseillé)
      graine : graine aléatoire (fixée => mêmes données à chaque exécution)
    """
    rng = np.random.default_rng(graine)
    entrepots = []
    for j in range(m):
        v = VILLES[j % len(VILLES)]
        entrepots.append({"id": f"E{j+1}", "nom": v[0],
                          "lat": round(v[1] + rng.normal(0, 0.02), 4),
                          "lon": round(v[2] + rng.normal(0, 0.02), 4)})
    points = []
    for i in range(n):
        v = VILLES[rng.integers(len(VILLES))]          # zone de clientèle (clusters)
        points.append({"id": f"P{i+1}",
                       "lat": round(v[1] + rng.normal(0, 0.15), 4),
                       "lon": round(v[2] + rng.normal(0, 0.15), 4),
                       "demande": int(rng.integers(10, 101))})
    demande_totale = sum(p["demande"] for p in points)
    parts = rng.uniform(0.7, 1.3, m)
    parts = parts / parts.sum()
    for j, e in enumerate(entrepots):
        e["capacite"] = int(math.ceil(taux_capacite * demande_totale * parts[j]))
    inst = {"nom": nom or f"gen_{m}x{n}_s{graine}", "graine": graine,
            "taux_capacite": taux_capacite, "cout_unitaire": COUT_UNITAIRE,
            "entrepots": entrepots, "points_vente": points}
    return calculer_matrices(inst)


def petit_exemple():
    """Petit exemple (2 entrepôts, 5 magasins) pour vérifier le modèle à la main."""
    inst = {
        "nom": "exemple_main", "graine": None, "cout_unitaire": COUT_UNITAIRE,
        "entrepots": [
            {"id": "E1", "nom": "Tunis", "lat": 36.80, "lon": 10.18, "capacite": 120},
            {"id": "E2", "nom": "Sfax", "lat": 34.74, "lon": 10.76, "capacite": 160},
        ],
        "points_vente": [
            {"id": "P1", "nom": "Bizerte", "lat": 37.27, "lon": 9.87, "demande": 40},
            {"id": "P2", "nom": "Nabeul", "lat": 36.45, "lon": 10.73, "demande": 50},
            {"id": "P3", "nom": "Sousse", "lat": 35.83, "lon": 10.64, "demande": 60},
            {"id": "P4", "nom": "Kairouan", "lat": 35.68, "lon": 10.10, "demande": 30},
            {"id": "P5", "nom": "Gabès", "lat": 33.88, "lon": 10.10, "demande": 70},
        ],
    }
    return calculer_matrices(inst)


def _lire_csv(texte):
    import io
    import pandas as pd
    df = pd.read_csv(io.StringIO(texte), sep=None, engine="python")
    df.columns = [str(c).strip().lower().replace("é", "e").replace("ô", "o") for c in df.columns]
    return df


MODELE_CSV_POINTS = "id,lat,lon,demande\nP1,36.80,10.18,40\nP2,35.83,10.64,60\nP3,34.74,10.76,30\n"
MODELE_CSV_ENTREPOTS = "id,nom,lat,lon,capacite\nE1,Tunis,36.80,10.18,120\nE2,Sfax,34.74,10.76,150\n"


def instance_depuis_csv(texte_points, texte_entrepots, taux_capacite=1.3, nom="donnees_reelles"):
    """
    Source C (données réelles : Kaggle, OpenStreetMap...) : construit une instance à partir de deux CSV.
      points    : colonnes id, lat, lon, demande
      entrepôts : colonnes id, nom, lat, lon, capacite (capacite facultative : répartie à parts égales
                  pour atteindre taux_capacite x demande totale)
    Nettoyage appliqué : lignes vides, doublons d'identifiant, coordonnées manquantes ou hors plage,
    demandes non positives (le nombre de lignes retirées est renvoyé dans inst["nettoyage"]).
    """
    pts, ent = _lire_csv(texte_points), _lire_csv(texte_entrepots)
    for df, cols, quoi in ((pts, ["id", "lat", "lon", "demande"], "points de vente"), (ent, ["id", "lat", "lon"], "entrepôts")):
        manque = [c for c in cols if c not in df.columns]
        if manque:
            raise ValueError(f"Fichier des {quoi} : colonne(s) manquante(s) {manque}.")

    def nettoyer(df, cols):
        avant = len(df)
        df = df.dropna(subset=cols).drop_duplicates(subset="id")
        df = df[(df["lat"].between(-90, 90)) & (df["lon"].between(-180, 180))]
        return df, avant - len(df)

    pts, retires_p = nettoyer(pts, ["id", "lat", "lon", "demande"])
    pts = pts[pts["demande"] > 0]
    ent, retires_e = nettoyer(ent, ["id", "lat", "lon"])
    if len(ent) < 2 or len(pts) < 2:
        raise ValueError("Il faut au moins 2 entrepôts et 2 points de vente valides.")
    demande_totale = float(pts["demande"].sum())
    if "capacite" in ent.columns and ent["capacite"].notna().all():
        caps = [float(x) for x in ent["capacite"]]
    else:
        caps = [math.ceil(taux_capacite * demande_totale / len(ent))] * len(ent)
    inst = {"nom": nom, "graine": None, "taux_capacite": taux_capacite, "cout_unitaire": COUT_UNITAIRE,
            "source": "CSV",
            "entrepots": [{"id": str(r["id"]), "nom": str(r["nom"]) if "nom" in ent.columns else str(r["id"]),
                           "lat": float(r["lat"]), "lon": float(r["lon"]), "capacite": int(math.ceil(c))}
                          for (_, r), c in zip(ent.iterrows(), caps)],
            "points_vente": [{"id": str(r["id"]), "lat": float(r["lat"]), "lon": float(r["lon"]),
                              "demande": max(1, int(round(r["demande"])))} for _, r in pts.iterrows()],
            "nettoyage": {"points_retires": int(retires_p), "entrepots_retires": int(retires_e)}}
    return calculer_matrices(inst)


def sauver_instance(inst, chemin):
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(inst, f, ensure_ascii=False, indent=1)


def charger_instance(chemin):
    with open(chemin, encoding="utf-8") as f:
        inst = json.load(f)
    if "cout" not in inst:
        calculer_matrices(inst)
    if "conso" not in inst:
        inst["conso"] = [[p["demande"]] * len(inst["entrepots"]) for p in inst["points_vente"]]
    return inst
