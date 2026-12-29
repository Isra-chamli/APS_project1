"""
Module 2 - Plan de distribution : calcul des tournées par entrepôt, cache, indicateurs consolidés, export,
scénarios enregistrés et retour de coûts vers le Module 1.

Seuls les entrepôts dont l'ensemble de points (ou les paramètres) a changé sont recalculés :
chaque entrepôt a une « signature » ; si elle est déjà dans le cache, on réutilise le résultat.
"""

import hashlib
import io
import json
import os
from datetime import datetime

import pandas as pd

from echange import groupes
from tsp_donnees import CONGESTION, TEMPS_SERVICE_MIN, VITESSE_KMH, matrices_entrepot
from tsp_methodes import methode_3, nsga2, non_domines, qualite_fronts, somme_ponderee

PARAMS_DEFAUT = {
    "vitesse": VITESSE_KMH, "cong_min": CONGESTION[0], "cong_max": CONGESTION[1],
    "service": TEMPS_SERVICE_MIN, "graine_matrices": 42,
    "nb_lambda": 21, "pop": 100, "limite_ga": 10, "graine": 0,
    "k_max_exact": 12, "limite_exact": 30, "limite_pls": 10,
}
DOSSIER_SCENARIOS = "scenarios"


def sous_instance(ech, id_entrepot, params):
    """Matrices d (km) et t (min) de l'entrepôt et de ses points : nœud 0 = entrepôt."""
    ent = next(e for e in ech["entrepots"] if e["id"] == id_entrepot)
    pts = groupes(ech)[id_entrepot]
    noeuds = [{"id": ent["id"], "lat": ent["lat"], "lon": ent["lon"]}] + \
             [{"id": p["id"], "lat": p["lat"], "lon": p["lon"]} for p in pts]
    d, t = matrices_entrepot(noeuds, params["vitesse"], params["graine_matrices"],
                             (params["cong_min"], params["cong_max"]))
    return {"entrepot": id_entrepot, "nom": ent["nom"], "ids": [n["id"] for n in noeuds],
            "lat": [n["lat"] for n in noeuds], "lon": [n["lon"] for n in noeuds],
            "demande": [0] + [p["demande"] for p in pts],
            "d": d, "t": t, "service": params["service"], "k": len(pts)}


def signature(sous, params):
    brut = json.dumps([sous["ids"], [round(x, 5) for x in sous["lat"]], [round(x, 5) for x in sous["lon"]],
                       sorted(params.items())], default=str)
    return hashlib.md5(brut.encode()).hexdigest()


def resoudre_sous_instance(sous, params):
    """Lance les 3 méthodes sur une tournée et compare les fronts."""
    r1 = somme_ponderee(sous, params["nb_lambda"])
    r2 = nsga2(sous, taille_pop=params["pop"], limite_temps=params["limite_ga"], graine=params["graine"])
    r3 = methode_3(sous, params["k_max_exact"], params["limite_exact"], params["limite_pls"], params["graine"])
    methodes = {r["methode"]: r for r in (r1, r2, r3)}
    combine = non_domines([dict(s, methode=nom) for nom, r in methodes.items() for s in r["front"]])
    return {"methodes": methodes, "front_combine": combine,
            "qualite": qualite_fronts({nom: r["front"] for nom, r in methodes.items()})}


def calculer_plan(ech, params, cache):
    """
    Renvoie (sous_instances, résultats, recalculés, réutilisés). `cache` est un dict {signature: résultat}
    conservé par l'appelant : un entrepôt inchangé n'est pas recalculé.
    """
    sous, res, recalcules, reutilises = {}, {}, [], []
    for e in ech["entrepots"]:
        eid = e["id"]
        if not groupes(ech)[eid]:
            continue
        s = sous_instance(ech, eid, params)
        sig = signature(s, params)
        sous[eid] = s
        if sig in cache:
            reutilises.append(eid)
        else:
            cache[sig] = resoudre_sous_instance(s, params)
            recalcules.append(eid)
        res[eid] = dict(cache[sig], signature=sig)
    return sous, res, recalcules, reutilises


def choix_par_defaut(res_entrepot, preference=0.5):
    """
    Solution de compromis de l'entrepôt : on normalise f1 et f2 sur le front combiné et on prend la solution
    qui minimise (1 - préférence)·f1 + préférence·f2  (préférence 0 = priorité distance, 1 = priorité temps).
    """
    front = res_entrepot["front_combine"]
    f1min, f1max = min(s["f1"] for s in front), max(s["f1"] for s in front)
    f2min, f2max = min(s["f2"] for s in front), max(s["f2"] for s in front)
    n1, n2 = (f1max - f1min) or 1.0, (f2max - f2min) or 1.0
    return min(front, key=lambda s: (1 - preference) * (s["f1"] - f1min) / n1 + preference * (s["f2"] - f2min) / n2)


# --------------------------------------------------------------------------- #
# Indicateurs, séquences, retour de coûts
# --------------------------------------------------------------------------- #
def sequence(sous, sol):
    """Séquence de visites : ordre, point, demande, distance et temps cumulés (service inclus)."""
    tour = sol["tour"] + [0]
    lignes, dist, temps = [], 0.0, 0.0
    lignes.append({"Ordre": 0, "Point": sous["ids"][0] + " (entrepôt)", "Demande": 0,
                   "Distance cumulée (km)": 0.0, "Temps cumulé (min)": 0.0})
    for ordre, (a, b) in enumerate(zip(tour[:-1], tour[1:]), start=1):
        dist += sous["d"][a, b]
        temps += sous["t"][a, b]
        if b != 0:
            temps += sous["service"]
        lignes.append({"Ordre": ordre, "Point": sous["ids"][b] + (" (retour entrepôt)" if b == 0 else ""),
                       "Demande": sous["demande"][b], "Distance cumulée (km)": round(dist, 1),
                       "Temps cumulé (min)": round(temps, 1)})
    return pd.DataFrame(lignes)


def synthese(sous, choix):
    """Tableau par entrepôt + ligne de total réseau. choix : {entrepôt: solution}."""
    lignes = []
    for eid, sol in choix.items():
        s = sous[eid]
        service = s["k"] * s["service"]
        lignes.append({"Entrepôt": f"{eid} {s['nom']}", "Arrêts": s["k"], "Distance (km)": round(sol["f1"], 1),
                       "Conduite (min)": round(sol["f2"], 1), "Service (min)": round(service, 1),
                       "Temps total (min)": round(sol["f2"] + service, 1),
                       "Méthode": sol.get("methode", "")})
    df = pd.DataFrame(lignes)
    if not df.empty:
        tot = {"Entrepôt": "TOTAL RÉSEAU", "Arrêts": int(df["Arrêts"].sum()),
               "Distance (km)": round(df["Distance (km)"].sum(), 1),
               "Conduite (min)": round(df["Conduite (min)"].sum(), 1),
               "Service (min)": round(df["Service (min)"].sum(), 1),
               "Temps total (min)": round(df["Temps total (min)"].sum(), 1), "Méthode": ""}
        df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)
    return df


def totaux(sous, choix):
    d = sum(s["f1"] for s in choix.values())
    c = sum(s["f2"] for s in choix.values())
    service = sum(sous[e]["k"] * sous[e]["service"] for e in choix)
    plus_longue = max((s["f2"] + sous[e]["k"] * sous[e]["service"] for e, s in choix.items()), default=0)
    return {"distance_km": d, "conduite_min": c, "temps_total_min": c + service, "tournee_la_plus_longue_min": plus_longue}


def retour_couts(ech, sous, choix):
    """
    Comparaison avec les coûts supposés dans c_ij (retour facultatif). Coût supposé d'un point = demande x
    distance directe entrepôt-point x coût unitaire. Coût de tournée = demande x distance parcourue le long de la
    tournée jusqu'au point x coût unitaire (la marchandise voyage jusqu'à son arrêt). Facteur = réel / supposé.
    """
    cu = ech.get("cout_unitaire") or 0.05
    lignes = []
    for eid, sol in choix.items():
        s = sous[eid]
        tour, cum, suppose, reel = sol["tour"] + [0], 0.0, 0.0, 0.0
        for a, b in zip(tour[:-1], tour[1:]):
            cum += s["d"][a, b]
            if b != 0:
                suppose += s["demande"][b] * s["d"][0, b] * cu
                reel += s["demande"][b] * cum * cu
        lignes.append({"Entrepôt": eid, "Coût supposé c_ij (TND)": round(suppose, 1),
                       "Coût de tournée (TND)": round(reel, 1),
                       "Facteur": round(reel / suppose, 3) if suppose else 1.0,
                       "Écart (%)": round(100 * (reel - suppose) / suppose, 1) if suppose else 0.0})
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------- #
# Export et scénarios
# --------------------------------------------------------------------------- #
def tableau_tournees(sous, choix):
    return pd.concat([sequence(sous[e], sol).assign(Entrepôt=e) for e, sol in choix.items()], ignore_index=True)[
        ["Entrepôt", "Ordre", "Point", "Demande", "Distance cumulée (km)", "Temps cumulé (min)"]]


def exporter_excel(ech, sous, choix):
    """Plan final en Excel (octets) : synthèse, tournées, affectation."""
    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as w:
        synthese(sous, choix).to_excel(w, sheet_name="Synthèse", index=False)
        tableau_tournees(sous, choix).to_excel(w, sheet_name="Tournées", index=False)
        pd.DataFrame(ech["points_vente"]).to_excel(w, sheet_name="Affectation", index=False)
        pd.DataFrame([{"Scénario": ech["scenario"], "Coût d'affectation (Module 1)": ech.get("cout_total"),
                       "Modifiée à la main": ech.get("modifiee_manuellement")}]).to_excel(
            w, sheet_name="Scénario", index=False)
    return tampon.getvalue()


def exporter_csv(sous, choix):
    return tableau_tournees(sous, choix).to_csv(index=False, encoding="utf-8-sig")


def resume_scenario(ech, sous, choix, nom=None):
    t = totaux(sous, choix)
    return {"nom": nom or ech["scenario"], "scenario_module1": ech["scenario"], "date": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            "methode_depart": ech.get("methode_de_depart"), "modifiee": ech.get("modifiee_manuellement"),
            "cout_affectation": ech.get("cout_total"), "distance_km": round(t["distance_km"], 1),
            "temps_total_min": round(t["temps_total_min"], 1),
            "tournee_la_plus_longue_min": round(t["tournee_la_plus_longue_min"], 1),
            "arrets": sum(s["k"] for s in sous.values()),
            "affectation": {p["id"]: p["entrepot"] for p in ech["points_vente"]}}


def sauver_scenario(resume, dossier=DOSSIER_SCENARIOS):
    os.makedirs(dossier, exist_ok=True)
    nom = "".join(c if c.isalnum() or c in "-_" else "_" for c in resume["nom"])
    chemin = os.path.join(dossier, f"{nom}.json")
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=1)
    return chemin


def charger_scenarios(dossier=DOSSIER_SCENARIOS):
    if not os.path.isdir(dossier):
        return []
    sortie = []
    for f in sorted(os.listdir(dossier)):
        if f.endswith(".json"):
            with open(os.path.join(dossier, f), encoding="utf-8") as fh:
                sortie.append(json.load(fh))
    return sortie
