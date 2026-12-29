"""
Expérimentation : compare les 3 méthodes sur 3 tailles d'instances.
  petite  : 3 entrepôts x 20 points de vente
  moyenne : 5 x 50
  grande  : 10 x 200
L'algorithme génétique (stochastique) est lancé 10 fois (graines 0 à 9).
Résultats : resultats/comparaison.csv et resultats/comparaison.png

Lancer :  python comparer.py
"""

import os
import statistics as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from donnees import generer_instance, sauver_instance
from evaluation import indicateurs
from methode_exacte import resoudre_milp
from heuristique import resoudre_heuristique
from genetique import algorithme_genetique

TAILLES = [("petite", 3, 20), ("moyenne", 5, 50), ("grande", 10, 200)]
LIMITE_MILP = 60      # secondes
LIMITE_GA = 10        # secondes par exécution de l'algorithme génétique
NB_EXEC = 10

os.makedirs("resultats", exist_ok=True)
os.makedirs("instances", exist_ok=True)
lignes = []

for nom, m, n in TAILLES:
    inst = generer_instance(m, n, taux_capacite=1.3, graine=42, nom=f"{nom}_{m}x{n}")
    sauver_instance(inst, f"instances/{nom}_{m}x{n}.json")
    print(f"\n### Instance {nom} ({m} entrepôts, {n} points de vente)")

    r_milp = resoudre_milp(inst, LIMITE_MILP)
    r_heur = resoudre_heuristique(inst)
    runs = [algorithme_genetique(inst, limite_temps=LIMITE_GA, graine=g) for g in range(NB_EXEC)]
    couts_ga = [r["cout"] for r in runs]
    best_ga = min(runs, key=lambda r: r["cout"])

    reference = min(r_milp["cout"], r_heur["cout"], min(couts_ga))   # (nos instances : toutes réalisables)
    for r, extra in ((r_milp, r_milp["statut"]), (r_heur, f"glouton seul : {r_heur['cout_glouton']:.0f}"),
                     (best_ga, f"moy. {st.mean(couts_ga):.0f} / écart-type {st.pstdev(couts_ga):.1f} sur {NB_EXEC} exéc.")):
        ind = indicateurs(inst, r["affectation"])
        temps = st.mean(x["temps_s"] for x in runs) if r is best_ga else r["temps_s"]
        lignes.append({
            "instance": nom, "m x n": f"{m} x {n}", "methode": r["methode"],
            "cout_total": round(r["cout"], 1),
            "ecart_%": round(100 * (r["cout"] - reference) / reference, 2),
            "borne_inf": round(r_milp["borne_inf"], 1) if r_milp.get("borne_inf") is not None else None,
            "ecart_borne_%": round(100 * (r["cout"] - r_milp["borne_inf"]) / r_milp["borne_inf"], 2)
            if r_milp.get("borne_inf") else None,
            "temps_s": round(temps, 3),
            "entrepots_utilises": ind["entrepots_utilises"],
            "utilisation_moy_%": ind["taux_utilisation_moyen_%"],
            "distance_moy_km": ind["distance_moyenne_km"],
            "remarque": extra,
        })
        print(f"  {r['methode']:28s} coût = {r['cout']:10.1f}  écart = {lignes[-1]['ecart_%']:5.2f} %  temps = {temps:.3f} s  ({extra})")

df = pd.DataFrame(lignes)
df.to_csv("resultats/comparaison.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for k, (col, titre) in enumerate((("ecart_%", "Écart à la meilleure solution (%)"), ("temps_s", "Temps de calcul (s)"))):
    piv = df.pivot(index="instance", columns="methode", values=col).loc[[t[0] for t in TAILLES]]
    piv.plot(kind="bar", ax=ax[k], rot=0)
    ax[k].set_title(titre); ax[k].set_xlabel("")
    if col == "temps_s":
        ax[k].set_yscale("log")
plt.tight_layout()
plt.savefig("resultats/comparaison.png", dpi=150)
print("\nRésultats enregistrés dans resultats/comparaison.csv et resultats/comparaison.png")
