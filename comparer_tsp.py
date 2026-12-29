"""
Expérimentation du Module 2 : compare les 3 méthodes (somme pondérée, NSGA-II, exact / recherche locale de Pareto)
sur 3 tailles de tournée (10, 20 et 40 points de vente par entrepôt).
Les méthodes stochastiques (NSGA-II, recherche locale de Pareto) sont lancées 10 fois (graines 0 à 9).
Indicateurs : nombre de solutions du front, hypervolume (objectifs normalisés), contribution au front combiné,
temps de calcul. Résultats : resultats/comparaison_tsp.csv et resultats/comparaison_tsp.png

Lancer :  python comparer_tsp.py
Option TSPLIB (source A) :  python comparer_tsp.py kroA100.tsp kroB100.tsp   (d = kroA, t = kroB, 40 arrêts)
"""

import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from donnees import generer_instance
from tsp_donnees import instance_tsplib, matrices_entrepot
from tsp_methodes import exact_epsilon, methode_3, nsga2, non_domines, pareto_local_search, qualite_fronts, somme_ponderee

TAILLES = [("petite", 10), ("moyenne", 20), ("grande", 40)]
LIMITE_GA, LIMITE_PLS, LIMITE_EXACT, NB_EXEC = 10, 10, 60, 10


def sous_instance(k, graine=42):
    g = generer_instance(1, k, graine=graine)
    e = g["entrepots"][0]
    noeuds = [{"id": "E1", "lat": e["lat"], "lon": e["lon"]}] + \
             [{"id": p["id"], "lat": p["lat"], "lon": p["lon"]} for p in g["points_vente"]]
    d, t = matrices_entrepot(noeuds, graine=graine)
    return {"k": k, "d": d, "t": t}


instances = [(f"{nom}_{k}", sous_instance(k)) for nom, k in TAILLES]
if len(sys.argv) == 3:
    with open(sys.argv[1], encoding="utf-8", errors="ignore") as fa, open(sys.argv[2], encoding="utf-8", errors="ignore") as fb:
        instances.append(("tsplib_40", instance_tsplib(fa.read(), fb.read(), 40)))

os.makedirs("resultats", exist_ok=True)
lignes, fronts_graph = [], {}
for nom, inst in instances:
    k = inst["k"]
    print(f"\n### Instance {nom} ({k} points de vente)")
    r1 = somme_ponderee(inst)
    runs2 = [nsga2(inst, limite_temps=LIMITE_GA, graine=g) for g in range(NB_EXEC)]
    if k <= 12:
        n3, runs3 = "Exact ε-contrainte", [exact_epsilon(inst, LIMITE_EXACT)]
    else:
        n3, runs3 = "Recherche locale de Pareto", [pareto_local_search(inst, LIMITE_PLS, graine=g) for g in range(NB_EXEC)]
    # front de chaque méthode stochastique = union des fronts de ses 10 exécutions (non dominée)
    f1 = r1["front"]
    f2 = non_domines([s for r in runs2 for s in r["front"]])
    f3 = non_domines([s for r in runs3 for s in r["front"]])
    fronts = {"Somme pondérée": f1, "NSGA-II": f2, n3: f3}
    q_union = qualite_fronts(fronts)
    # qualité de chaque exécution isolée (pour la moyenne et l'écart-type)
    hv_exec = {"NSGA-II": [], n3: []}
    for nm, runs in (("NSGA-II", runs2), (n3, runs3)):
        for r in runs:
            q = qualite_fronts({"Somme pondérée": f1, "NSGA-II": f2, n3: f3, "run": r["front"]})["run"]
            hv_exec[nm].append(q["hypervolume"])
    temps = {"Somme pondérée": r1["temps_s"], "NSGA-II": st.mean(r["temps_s"] for r in runs2),
             n3: st.mean(r["temps_s"] for r in runs3)}
    for nm, f in fronts.items():
        hv = hv_exec.get(nm)
        lignes.append({"instance": nom, "arrets": k, "methode": nm, "solutions_du_front": q_union[nm]["points"],
                       "hypervolume_front_union": round(q_union[nm]["hypervolume"], 4),
                       "hypervolume_moy_par_exec": round(st.mean(hv), 4) if hv else None,
                       "hypervolume_ecart_type": round(st.pstdev(hv), 4) if hv else None,
                       "contribution_%": round(q_union[nm]["contribution_%"], 1),
                       "temps_moyen_s": round(temps[nm], 3)})
        print(f"  {nm:28s} points = {q_union[nm]['points']:3d}  HV = {q_union[nm]['hypervolume']:.4f}  "
              f"contribution = {q_union[nm]['contribution_%']:5.1f} %  temps = {temps[nm]:.2f} s")
    fronts_graph[nom] = fronts

df = pd.DataFrame(lignes)
df.to_csv("resultats/comparaison_tsp.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, len(fronts_graph), figsize=(5 * len(fronts_graph), 4.2))
axes = [axes] if len(fronts_graph) == 1 else axes
marques = {"Somme pondérée": "o", "NSGA-II": "D"}
for ax, (nom, fronts) in zip(axes, fronts_graph.items()):
    for nm, f in fronts.items():
        ax.plot([s["f1"] for s in f], [s["f2"] for s in f], marques.get(nm, "s"), ls=":", label=nm, alpha=.85)
    ax.set_title(nom); ax.set_xlabel("distance"); ax.set_ylabel("temps de conduite")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig("resultats/comparaison_tsp.png", dpi=150)
print("\nRésultats enregistrés dans resultats/comparaison_tsp.csv et resultats/comparaison_tsp.png")
