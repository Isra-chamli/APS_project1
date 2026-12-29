"""
Méthode 2 - Heuristique : glouton par regret + recherche locale.

Étape 1 (construction) - glouton par regret :
  Tant qu'il reste des points de vente non affectés :
    pour chaque point i, on regarde les entrepôts qui ont encore assez de place
    regret(i) = (2e meilleur coût) - (meilleur coût)
    on affecte en premier le point au plus grand regret à son meilleur entrepôt
  => on sert d'abord les clients qui « perdraient le plus » s'ils n'avaient pas
     leur entrepôt préféré.

Étape 2 (amélioration) - recherche locale :
  - déplacement : changer un point de vente d'entrepôt
  - échange     : permuter les entrepôts de deux points de vente
  On applique toute amélioration qui baisse le coût sans dépasser les capacités,
  jusqu'à ce qu'il n'y en ait plus (optimum local).

La place prise par le point i chez l'entrepôt j est inst["conso"][i][j]
(la demande du point pour nos données, une valeur propre à chaque couple pour OR-Library).
"""

import time
from evaluation import charges, cout_total


def glouton_regret(inst):
    P, E, c, cs = inst["points_vente"], inst["entrepots"], inst["cout"], inst["conso"]
    n, m = len(P), len(E)
    reste = [e["capacite"] for e in E]
    aff = [None] * n
    non_affectes = set(range(n))
    while non_affectes:
        meilleur_i, meilleur_j, meilleur_regret = None, None, -1
        for i in non_affectes:
            possibles = sorted((c[i][j], j) for j in range(m) if reste[j] >= cs[i][j])
            if not possibles:
                continue
            regret = (possibles[1][0] - possibles[0][0]) if len(possibles) > 1 else float("inf")
            if regret > meilleur_regret:
                meilleur_i, meilleur_j, meilleur_regret = i, possibles[0][1], regret
        if meilleur_i is None:
            # Plus aucun entrepôt n'a assez de place : on affecte à l'entrepôt qui a le plus de place
            # (la solution sera non réalisable ; la recherche locale tentera de la réparer)
            i = max(non_affectes, key=lambda k: min(cs[k]))
            meilleur_i, meilleur_j = i, max(range(m), key=lambda j: reste[j] - cs[i][j])
        aff[meilleur_i] = meilleur_j
        reste[meilleur_j] -= cs[meilleur_i][meilleur_j]
        non_affectes.remove(meilleur_i)
    return aff


def recherche_locale(inst, aff):
    P, E, c, cs = inst["points_vente"], inst["entrepots"], inst["cout"], inst["conso"]
    n, m = len(P), len(E)
    Q = [e["capacite"] for e in E]
    ch = charges(inst, aff)
    ameliore = True
    while ameliore:
        ameliore = False
        # Mouvement 1 : déplacement d'un point vers un autre entrepôt
        for i in range(n):
            a = aff[i]
            for b in range(m):
                if b != a and ch[b] + cs[i][b] <= Q[b] and c[i][b] < c[i][a] - 1e-9:
                    ch[a] -= cs[i][a]; ch[b] += cs[i][b]; aff[i] = b; a = b
                    ameliore = True
        # Mouvement 2 : échange de deux points servis par des entrepôts différents
        for i in range(n):
            for k in range(i + 1, n):
                a, b = aff[i], aff[k]
                if a == b:
                    continue
                gain = c[i][a] + c[k][b] - c[i][b] - c[k][a]
                if gain > 1e-9 and ch[a] - cs[i][a] + cs[k][a] <= Q[a] and ch[b] - cs[k][b] + cs[i][b] <= Q[b]:
                    ch[a] += cs[k][a] - cs[i][a]; ch[b] += cs[i][b] - cs[k][b]
                    aff[i], aff[k] = b, a
                    ameliore = True
    return aff


def resoudre_heuristique(inst):
    t0 = time.perf_counter()
    aff0 = glouton_regret(inst)
    cout_glouton = cout_total(inst, aff0)
    aff = recherche_locale(inst, list(aff0))
    return {"methode": "Heuristique (regret + RL)", "affectation": aff,
            "cout": cout_total(inst, aff), "cout_glouton": cout_glouton,
            "temps_s": time.perf_counter() - t0}
