"""
Méthode 3 - Métaheuristique : algorithme génétique.

Idée (comme dans la nature) : on garde une « population » de solutions, on croise les meilleures
pour en fabriquer de nouvelles, on les modifie un peu au hasard (mutation), et on recommence.

Une solution (un « individu ») est la liste des entrepôts : aff[i] = entrepôt qui livre le magasin i.

Les étapes d'une génération :
  1. Sélection par tournoi : on tire quelques individus au hasard, le moins cher est choisi comme parent.
  2. Croisement uniforme : pour chaque magasin, l'enfant copie l'entrepôt du parent 1 ou du parent 2.
  3. Mutation : chaque magasin change d'entrepôt avec une petite probabilité.
  4. Réparation : si un entrepôt dépasse sa capacité, on déplace des magasins vers d'autres entrepôts
     (en choisissant le déplacement le moins coûteux) jusqu'à respecter les capacités.
  5. Élitisme : les 2 meilleurs individus passent tels quels à la génération suivante.

Gestion des capacités : par RÉPARATION, plus une pénalité de sécurité dans la valeur de chaque individu
  valeur(s) = coût(s) + pénalité x dépassement total.
On renvoie la meilleure solution RÉALISABLE trouvée.

La place prise par le magasin i chez l'entrepôt j est inst["conso"][i][j].
"""

import random
import time

from evaluation import charges, cout_total
from heuristique import glouton_regret


def _reparer(inst, aff, rng):
    """Déplace des magasins des entrepôts trop chargés vers d'autres, au moindre surcoût."""
    c, cs = inst["cout"], inst["conso"]
    Q = [e["capacite"] for e in inst["entrepots"]]
    m = len(Q)
    ch = charges(inst, aff)
    for _ in range(4 * len(aff)):
        surcharges = [j for j in range(m) if ch[j] > Q[j]]
        if not surcharges:
            break
        j = rng.choice(surcharges)
        meilleur = None
        for i, a in enumerate(aff):
            if a != j:
                continue
            for b in range(m):
                if b != j and cs[i][b] <= Q[b] - ch[b]:
                    surcout = c[i][b] - c[i][j]
                    if meilleur is None or surcout < meilleur[0]:
                        meilleur = (surcout, i, b)
        if meilleur is None:
            # aucun entrepôt n'a la place : on envoie le plus petit magasin chez celui qui a le plus de marge
            i = min((k for k, a in enumerate(aff) if a == j), key=lambda k: cs[k][j])
            b = max((k for k in range(m) if k != j), key=lambda k: Q[k] - ch[k])
            if Q[b] - ch[b] <= Q[j] - ch[j]:
                break
        else:
            _, i, b = meilleur
        ch[j] -= cs[i][j]
        ch[b] += cs[i][b]
        aff[i] = b
    return aff


def algorithme_genetique(inst, taille_pop=60, taux_croisement=0.9, taux_mutation=None,
                         taille_tournoi=3, nb_elites=2, generations_max=5000, patience=600,
                         limite_temps=30, graine=0, solution_initiale=None):
    rng = random.Random(graine)
    c, cs = inst["cout"], inst["conso"]
    E = inst["entrepots"]
    n, m = len(c), len(E)
    Q = [e["capacite"] for e in E]
    petit = max(min(min(ligne) for ligne in cs), 1e-9)
    penalite = 2 * max(max(ligne) for ligne in c) / petit
    pm = taux_mutation if taux_mutation is not None else max(0.02, 2.0 / n)
    classement = [sorted(range(m), key=lambda j: c[i][j]) for i in range(n)]   # entrepôts du moins cher au plus cher

    def valeur(aff):
        ch = charges(inst, aff)
        return cout_total(inst, aff) + penalite * sum(max(0, ch[j] - Q[j]) for j in range(m))

    def individu_biaise():
        aff = []
        for i in range(n):
            u = rng.random()
            aff.append(classement[i][0] if u < 0.6 else classement[i][min(1, m - 1)] if u < 0.85 else rng.randrange(m))
        return aff

    t0 = time.perf_counter()
    debut = list(solution_initiale) if solution_initiale else glouton_regret(inst)
    pop = [_reparer(inst, debut, rng)]
    while len(pop) < taille_pop:
        ind = [rng.randrange(m) for _ in range(n)] if len(pop) % 2 == 0 else individu_biaise()
        pop.append(_reparer(inst, ind, rng))
    vals = [valeur(a) for a in pop]

    meilleure, meilleur_cout = None, float("inf")

    def noter(aff, v):
        nonlocal meilleure, meilleur_cout
        if v < meilleur_cout - 1e-9 and sum(max(0, ch - q) for ch, q in zip(charges(inst, aff), Q)) == 0:
            meilleure, meilleur_cout = list(aff), cout_total(inst, aff)
            return True
        return False

    for a, v in zip(pop, vals):
        noter(a, v)

    def tournoi():
        candidats = rng.sample(range(len(pop)), min(taille_tournoi, len(pop)))
        return pop[min(candidats, key=lambda k: vals[k])]

    gen, sans_progres = 0, 0
    while gen < generations_max and sans_progres < patience and time.perf_counter() - t0 < limite_temps:
        gen += 1
        ordre = sorted(range(len(pop)), key=lambda k: vals[k])
        nouvelle = [list(pop[k]) for k in ordre[:nb_elites]]
        nouvelles_vals = [vals[k] for k in ordre[:nb_elites]]
        progres = False
        while len(nouvelle) < taille_pop:
            p1, p2 = tournoi(), tournoi()
            if rng.random() < taux_croisement:
                enfant = [p1[i] if rng.random() < 0.5 else p2[i] for i in range(n)]
            else:
                enfant = list(p1)
            for i in range(n):
                if rng.random() < pm:
                    enfant[i] = classement[i][min(1, m - 1)] if rng.random() < 0.5 else rng.randrange(m)
            _reparer(inst, enfant, rng)
            v = valeur(enfant)
            nouvelle.append(enfant)
            nouvelles_vals.append(v)
            if noter(enfant, v):
                progres = True
        pop, vals = nouvelle, nouvelles_vals
        sans_progres = 0 if progres else sans_progres + 1

    return {"methode": "Algorithme génétique", "affectation": meilleure,
            "cout": meilleur_cout if meilleure else None,
            "temps_s": time.perf_counter() - t0, "iterations": gen,
            "parametres": {"population": taille_pop, "croisement": taux_croisement,
                           "mutation": round(pm, 3), "generations": gen, "graine": graine}}
