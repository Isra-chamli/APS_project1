"""
Lien entre les deux modules : fichier d'échange (section 5 du cahier des charges).

Sortie du Module 1 : un JSON (et un CSV des points) contenant l'identifiant de scénario, les entrepôts
(coordonnées, capacité) et, pour chaque point de vente : identifiant, coordonnées, demande, entrepôt affecté.
Entrée du Module 2 : il ne lit QUE ce fichier (jamais l'instance du Module 1).
"""

import json
import os
from datetime import datetime

import pandas as pd

from evaluation import cout_total

DOSSIER = "echange"


def ecrire_echange(inst, aff, methode, modifiee, dossier=DOSSIER):
    os.makedirs(dossier, exist_ok=True)
    scenario = f"{inst['nom']}_{datetime.now():%Y%m%d_%H%M%S}"
    E, P = inst["entrepots"], inst["points_vente"]
    contenu = {
        "version": 2, "scenario": scenario, "instance": inst["nom"], "methode_de_depart": methode,
        "modifiee_manuellement": modifiee, "cout_total": round(cout_total(inst, aff), 2),
        "cout_unitaire": inst.get("cout_unitaire"),
        "entrepots": [{"id": e["id"], "nom": e["nom"], "lat": e["lat"], "lon": e["lon"],
                       "capacite": e["capacite"]} for e in E],
        "points_vente": [{"id": p["id"], "lat": p["lat"], "lon": p["lon"], "demande": p["demande"],
                          "entrepot": E[aff[i]]["id"]} for i, p in enumerate(P)],
    }
    chemin_json = os.path.join(dossier, f"{scenario}.json")
    with open(chemin_json, "w", encoding="utf-8") as f:
        json.dump(contenu, f, ensure_ascii=False, indent=1)
    pd.DataFrame(contenu["points_vente"]).to_csv(
        os.path.join(dossier, f"{scenario}_points.csv"), index=False, encoding="utf-8-sig")
    return scenario, chemin_json, json.dumps(contenu, ensure_ascii=False, indent=1)


def lire_echange(source):
    """source : chemin de fichier, texte JSON ou dict. Vérifie le contenu et le renvoie."""
    if isinstance(source, dict):
        ech = source
    else:
        texte = source
        if isinstance(source, str) and os.path.exists(source):
            with open(source, encoding="utf-8") as f:
                texte = f.read()
        try:
            ech = json.loads(texte)
        except (TypeError, ValueError):
            raise ValueError("Fichier d'échange illisible : ce n'est pas un JSON produit par le Module 1.")
    for cle in ("scenario", "entrepots", "points_vente"):
        if cle not in ech:
            raise ValueError(f"Fichier d'échange incomplet : clé « {cle} » absente.")
    ids = {e["id"] for e in ech["entrepots"]}
    for p in ech["points_vente"]:
        if p.get("entrepot") not in ids:
            raise ValueError(f"Le point {p.get('id')} est affecté à un entrepôt inconnu ({p.get('entrepot')}).")
        if p.get("lat") is None or p.get("lon") is None:
            raise ValueError("Ces données n'ont pas de coordonnées GPS : les tournées ne peuvent pas être calculées "
                             "(les instances OR-Library n'en ont pas).")
    for e in ech["entrepots"]:
        if e.get("lat") is None or e.get("lon") is None:
            raise ValueError("Entrepôt sans coordonnées GPS : les tournées ne peuvent pas être calculées.")
    return ech


def liste_echanges(dossier=DOSSIER):
    """Fichiers d'échange présents sur le disque, du plus récent au plus ancien."""
    if not os.path.isdir(dossier):
        return []
    fichiers = [f for f in os.listdir(dossier) if f.endswith(".json")]
    return sorted(fichiers, reverse=True)


def groupes(ech):
    """{id entrepôt: [points de vente affectés]} dans l'ordre du fichier (entrepôts sans point inclus)."""
    g = {e["id"]: [] for e in ech["entrepots"]}
    for p in ech["points_vente"]:
        g[p["entrepot"]].append(p)
    return g


# --------------------------------------------------------------------------- #
# Version Excel du fichier d'échange (téléchargement et réimport)
# --------------------------------------------------------------------------- #
def echange_vers_excel(ech):
    """Fichier d'échange en Excel (octets) : feuilles Scénario, Entrepôts, Points de vente."""
    import io
    ech = ech if isinstance(ech, dict) else json.loads(ech)
    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as w:
        pd.DataFrame([{"scenario": ech["scenario"], "instance": ech.get("instance"),
                       "methode_de_depart": ech.get("methode_de_depart"),
                       "modifiee_manuellement": ech.get("modifiee_manuellement"),
                       "cout_total": ech.get("cout_total"), "cout_unitaire": ech.get("cout_unitaire")}]
                     ).to_excel(w, sheet_name="Scénario", index=False)
        pd.DataFrame(ech["entrepots"]).to_excel(w, sheet_name="Entrepôts", index=False)
        pd.DataFrame(ech["points_vente"])[["id", "lat", "lon", "demande", "entrepot"]].to_excel(
            w, sheet_name="Points de vente", index=False)
    return tampon.getvalue()


def lire_echange_excel(octets):
    """Relit un fichier d'échange Excel produit par echange_vers_excel."""
    import io
    try:
        feuilles = pd.read_excel(io.BytesIO(octets), sheet_name=None)
        sc = feuilles["Scénario"].iloc[0].where(feuilles["Scénario"].iloc[0].notna(), None).to_dict()
        ech = {"version": 2, "scenario": str(sc["scenario"]), "instance": sc.get("instance"),
               "methode_de_depart": sc.get("methode_de_depart"),
               "modifiee_manuellement": bool(sc.get("modifiee_manuellement")),
               "cout_total": sc.get("cout_total"), "cout_unitaire": sc.get("cout_unitaire"),
               "entrepots": feuilles["Entrepôts"].astype(object).where(feuilles["Entrepôts"].notna(), None).to_dict("records"),
               "points_vente": feuilles["Points de vente"].astype(object).to_dict("records")}
    except (KeyError, ValueError, IndexError):
        raise ValueError("Fichier Excel illisible : ce n'est pas un fichier d'échange produit par le Module 1.")
    return lire_echange(ech)
