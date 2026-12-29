"""
Vérification du modèle sur un petit exemple (2 entrepôts, 5 magasins).
On énumère les 2^5 = 32 affectations possibles « à la main » (force brute)
et on vérifie que les 3 méthodes trouvent la même solution optimale.

Lancer :  python exemple_main.py
"""

import itertools
from donnees import petit_exemple
from evaluation import cout_total, depassement, charges
from methode_exacte import resoudre_milp
from heuristique import resoudre_heuristique, glouton_regret
from genetique import algorithme_genetique

inst = petit_exemple()
E, P = inst["entrepots"], inst["points_vente"]

print("=== Données ===")
for e in E:
    print(f"{e['id']} {e['nom']:8s} capacité = {e['capacite']}")
for p in P:
    print(f"{p['id']} {p['nom']:8s} demande = {p['demande']}")

print("\n=== Distances (km) et coûts c_ij = demande x distance x 0,05 (TND) ===")
print(f"{'':12s}{'dist E1':>9s}{'dist E2':>9s}{'c_i1':>9s}{'c_i2':>9s}")
for i, p in enumerate(P):
    dd, cc = inst["distance"][i], inst["cout"][i]
    print(f"{p['id']} {p['nom']:9s}{dd[0]:9.0f}{dd[1]:9.0f}{cc[0]:9.1f}{cc[1]:9.1f}")

print("\n=== Énumération des 32 affectations ===")
meilleur = None
nb_realisables = 0
for aff in itertools.product(range(2), repeat=len(P)):
    if depassement(inst, aff) == 0:
        nb_realisables += 1
        c = cout_total(inst, aff)
        if meilleur is None or c < meilleur[0]:
            meilleur = (c, aff)
print(f"Affectations réalisables : {nb_realisables} / 32")
c_opt, aff_opt = meilleur
print("Optimum par énumération :", {P[i]['id']: E[j]['nom'] for i, j in enumerate(aff_opt)},
      f"coût = {c_opt:.1f} TND, charges = {charges(inst, aff_opt)}")

aff_naif = [min(range(2), key=lambda j: inst['cout'][i][j]) for i in range(len(P))]
print("\nSans capacité (chaque magasin au moins cher) :",
      {P[i]['id']: E[j]['nom'] for i, j in enumerate(aff_naif)},
      f"charges = {charges(inst, aff_naif)} -> dépassement = {depassement(inst, aff_naif)}")

print("\n=== Les 3 méthodes ===")
g = glouton_regret(inst)
print(f"Glouton par regret seul : coût = {cout_total(inst, g):.1f}")
for r in (resoudre_milp(inst, 10), resoudre_heuristique(inst), algorithme_genetique(inst, limite_temps=2, graine=1)):
    print(f"{r['methode']:28s} coût = {r['cout']:.1f}  temps = {r['temps_s']*1000:.1f} ms")
