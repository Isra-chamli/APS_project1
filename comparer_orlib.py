"""
Expérimentation sur un fichier OR-Library (source A) : compare les 3 méthodes sur chaque problème du fichier.

Lancer :
    python comparer_orlib.py gapa.txt
    python comparer_orlib.py gap1.txt --max          (gap1 à gap12 sont des problèmes de maximisation)
Options : --limite-milp 60   --limite-ga 10   --exec 10

Résultat : resultats/orlib_<fichier>.csv
Le fichier se télécharge sur le site de l'OR-Library (voir orlib.py pour l'adresse et le format).
L'algorithme génétique est lancé plusieurs fois (--exec, 10 par défaut) : on garde la meilleure exécution
et on note la moyenne.
"""

import argparse
import os
import statistics as st

import pandas as pd

from evaluation import depassement, indicateurs
from heuristique import resoudre_heuristique
from methode_exacte import resoudre_milp
from genetique import algorithme_genetique
from orlib import construire_instance, lire_orlib, valeur_originale

parser = argparse.ArgumentParser()
parser.add_argument("fichier")
parser.add_argument("--max", action="store_true", help="problèmes de maximisation (gap1 à gap12)")
parser.add_argument("--limite-milp", type=int, default=60)
parser.add_argument("--limite-ga", type=int, default=10)
parser.add_argument("--exec", type=int, default=10)
args = parser.parse_args()

with open(args.fichier, encoding="utf-8", errors="ignore") as f:
    problemes = lire_orlib(f.read())
nom_base = os.path.splitext(os.path.basename(args.fichier))[0]
print(f"{len(problemes)} problème(s) dans {args.fichier}")

lignes = []
for k, prob in enumerate(problemes, start=1):
    inst = construire_instance(prob, f"{nom_base}_pb{k}", maximisation=args.max)
    m, n = len(inst["entrepots"]), inst["n"]
    r_milp = resoudre_milp(inst, args.limite_milp)
    r_heur = resoudre_heuristique(inst)
    runs = [algorithme_genetique(inst, limite_temps=args.limite_ga, graine=g) for g in range(args.exec)]
    runs_ok = [r for r in runs if r["cout"] is not None]
    print(f"\n### Problème {k} ({m} agents, {n} tâches)")
    candidats = []
    if r_milp.get("affectation") is not None:
        candidats.append(r_milp)
    if depassement(inst, r_heur["affectation"]) == 0:
        candidats.append(r_heur)
    candidats += runs_ok
    if not candidats:
        print("  aucune solution réalisable trouvée")
        continue
    reference = min(r["cout"] for r in candidats)
    lot = [(r_milp, r_milp.get("statut", ""))]
    lot.append((r_heur, f"glouton seul : {r_heur['cout_glouton']:.0f}"))
    if runs_ok:
        meilleur_ga = min(runs_ok, key=lambda r: r["cout"])
        moy = st.mean(r["cout"] for r in runs_ok)
        lot.append((meilleur_ga, f"moy. {moy:.1f} / écart-type {st.pstdev([r['cout'] for r in runs_ok]):.1f} "
                                 f"sur {len(runs_ok)}/{args.exec} exéc. réalisables"))
    for r, remarque in lot:
        if r.get("affectation") is None:
            continue
        ok = depassement(inst, r["affectation"]) == 0
        ecart = 100 * (r["cout"] - reference) / abs(reference) if ok and reference else None
        lignes.append({
            "probleme": k, "m x n": f"{m} x {n}", "methode": r["methode"],
            "cout_minimise": round(r["cout"], 2),
            "valeur_origine": round(valeur_originale(inst, r["cout"]), 2),
            "ecart_%": None if ecart is None else round(ecart, 2),
            "respecte_capacites": "oui" if ok else "non",
            "temps_s": round(r["temps_s"], 3), "remarque": remarque})
        ecart_txt = "     -" if ecart is None else f"{ecart:5.2f} %"
        print(f"  {r['methode']:28s} coût = {r['cout']:10.2f}  écart = {ecart_txt}  "
              f"capacités {'OK' if ok else 'DÉPASSÉES'}  temps = {r['temps_s']:.3f} s  ({remarque})")

os.makedirs("resultats", exist_ok=True)
sortie = os.path.join("resultats", f"orlib_{nom_base}.csv")
pd.DataFrame(lignes).to_csv(sortie, index=False, encoding="utf-8-sig")
print(f"\nRésultats enregistrés dans {sortie}")
