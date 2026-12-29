"""
Module 2 - Les trois méthodes pour le TSP bi-objectif (f1 = distance, f2 = temps de conduite).

Une tournée est une liste de nœuds [0, a, b, ..., z] : on part de l'entrepôt (0), on visite chaque point
une fois, puis on revient à 0 (le retour est implicite). Un résultat de méthode est un dict :
    {"methode", "front": [{"f1", "f2", "tour"}, ...] trié par f1, "temps_s", "exact", ...}

  1. Heuristique à somme pondérée : plus proche voisin + 2-opt + Or-opt sur  λ·f1 + (1-λ)·f2  (λ de 0 à 1)
  2. NSGA-II : algorithme évolutionnaire à base de Pareto (permutations, croisement OX, tri par non-dominance)
  3. Exact ε-contrainte (solveur CBC, petites tournées)  OU  recherche locale de Pareto (toutes tailles)

Outils de qualité d'un front : hypervolume, contribution au front combiné.
"""

import itertools
import random
import time

import numpy as np
import pulp

# --------------------------------------------------------------------------- #
# Évaluation et outils Pareto
# --------------------------------------------------------------------------- #


def evaluer(inst, tour):
    """(distance, temps de conduite) d'une tournée [0, a, b, ...] avec retour à 0."""
    p = np.append(np.asarray(tour), 0)
    return float(inst["d"][p[:-1], p[1:]].sum()), float(inst["t"][p[:-1], p[1:]].sum())


def domine(a, b):
    """a domine b (minimisation) : a <= b partout et a < b quelque part."""
    return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def non_domines(solutions, tol=1e-7):
    """Garde les solutions non dominées (et retire les doublons de valeurs), triées par f1."""
    tri = sorted(solutions, key=lambda s: (s["f1"], s["f2"]))
    front, meilleur_f2 = [], float("inf")
    for s in tri:
        if s["f2"] < meilleur_f2 - tol:
            front.append(s)
            meilleur_f2 = s["f2"]
    return front


def hypervolume(front, ref):
    """Surface dominée par le front, bornée par le point de référence ref (2 objectifs, minimisation)."""
    pts = sorted((s["f1"], s["f2"]) for s in front if s["f1"] < ref[0] and s["f2"] < ref[1])
    hv, f2_prec = 0.0, ref[1]
    for f1, f2 in pts:
        if f2 < f2_prec:
            hv += (ref[0] - f1) * (f2_prec - f2)
            f2_prec = f2
    return hv


def qualite_fronts(fronts):
    """
    Compare plusieurs fronts {nom: front}. Les objectifs sont ramenés entre 0 (idéal du front combiné)
    et 1 (pire point du front combiné) ; hypervolume avec le point de référence (1,1 ; 1,1) ; plus il est
    grand, mieux c'est. « Contribution » = part du front combiné (non dominé) fournie par la méthode.
    """
    tous = [s for f in fronts.values() for s in f]
    if not tous:
        return {}
    combine = non_domines(tous)
    i1, i2 = min(s["f1"] for s in tous), min(s["f2"] for s in tous)
    n1 = (max(s["f1"] for s in combine) - i1) or 1.0
    n2 = (max(s["f2"] for s in combine) - i2) or 1.0
    cles_combine = {(round(s["f1"], 6), round(s["f2"], 6)) for s in combine}
    sortie = {}
    for nom, f in fronts.items():
        norm = [{"f1": (s["f1"] - i1) / n1, "f2": (s["f2"] - i2) / n2} for s in f]
        cles = {(round(s["f1"], 6), round(s["f2"], 6)) for s in f}
        sortie[nom] = {"points": len(f), "hypervolume": hypervolume(norm, (1.1, 1.1)),
                       "contribution_%": 100 * len(cles & cles_combine) / max(1, len(cles_combine))}
    return sortie


def _resultat(nom, inst, solutions, t0, **extra):
    front = non_domines([{"f1": f1, "f2": f2, "tour": list(t)} for t in solutions
                         for f1, f2 in [evaluer(inst, t)]])
    return {"methode": nom, "front": front, "temps_s": time.perf_counter() - t0, **extra}


def _petit(inst, nom, t0):
    """k <= 3 : on énumère toutes les tournées (au plus 6)."""
    k = inst["k"]
    tours = [[0] + list(p) for p in itertools.permutations(range(1, k + 1))]
    return _resultat(nom, inst, tours, t0, exact=True)


# --------------------------------------------------------------------------- #
# Construction et amélioration (utilisées par la méthode 1 et comme amorces)
# --------------------------------------------------------------------------- #


def plus_proche_voisin(W):
    n = len(W)
    tour, reste = [0], set(range(1, n))
    while reste:
        suivant = min(reste, key=lambda j: W[tour[-1], j])
        tour.append(suivant)
        reste.remove(suivant)
    return tour


def deux_opt(W, tour):
    """Inverse des tronçons tant que cela réduit le coût W (matrice symétrique)."""
    n, ameliore = len(tour), False
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
            if W[a, c] + W[b, d] < W[a, b] + W[c, d] - 1e-9:
                tour[i:j + 1] = tour[i:j + 1][::-1]
                ameliore = True
    return ameliore


def or_opt(W, tour):
    """Déplace un tronçon de 1 à 3 points ailleurs (éventuellement retourné) s'il y a un gain."""
    n, ameliore = len(tour), False
    for longueur in (1, 2, 3):
        i = 1
        while i + longueur <= n:
            seg = tour[i:i + longueur]
            prec, suiv = tour[i - 1], tour[(i + longueur) % n]
            gain_retrait = W[prec, seg[0]] + W[seg[-1], suiv] - W[prec, suiv]
            reste = tour[:i] + tour[i + longueur:]
            meilleur = (1e-9, None, None)
            for p in range(len(reste)):
                u, v = reste[p], reste[(p + 1) % len(reste)]
                for sens, s in ((0, seg), (1, seg[::-1])):
                    cout_ajout = W[u, s[0]] + W[s[-1], v] - W[u, v]
                    if gain_retrait - cout_ajout > meilleur[0]:
                        meilleur = (gain_retrait - cout_ajout, p, s)
            if meilleur[1] is not None:
                p, s = meilleur[1], meilleur[2]
                tour[:] = reste[:p + 1] + list(s) + reste[p + 1:]
                ameliore = True
            i += 1
    return ameliore


def ameliorer(W, tour):
    while deux_opt(W, tour) | or_opt(W, tour):
        pass
    return tour


# --------------------------------------------------------------------------- #
# Méthode 1 : heuristique à somme pondérée
# --------------------------------------------------------------------------- #


def somme_ponderee(inst, nb_lambda=21):
    """Pour λ = 0, 1/(n-1), ..., 1 : plus proche voisin puis 2-opt + Or-opt sur λ·d/d̄ + (1-λ)·t/t̄."""
    t0 = time.perf_counter()
    if inst["k"] <= 3:
        return {**_petit(inst, "Somme pondérée (PPV + 2-opt/Or-opt)", t0)}
    d, t = inst["d"], inst["t"]
    ds, ts = d[d > 0].mean() or 1.0, t[t > 0].mean() or 1.0     # mise à l'échelle des deux objectifs
    tours = []
    for lam in np.linspace(0, 1, nb_lambda):
        W = lam * d / ds + (1 - lam) * t / ts
        tours.append(ameliorer(W, plus_proche_voisin(W)))
    return _resultat("Somme pondérée (PPV + 2-opt/Or-opt)", inst, tours, t0, exact=False, nb_lambda=nb_lambda)


# --------------------------------------------------------------------------- #
# Méthode 2 : NSGA-II
# --------------------------------------------------------------------------- #


def _tri_non_domine(F):
    """Rang de chaque individu (0 = meilleur front) pour une matrice F (N x 2)."""
    N = len(F)
    inf = (F[:, None, :] <= F[None, :, :]).all(-1) & (F[:, None, :] < F[None, :, :]).any(-1)   # i domine j
    nb_dominants = inf.sum(0)
    rang = np.full(N, -1)
    r, courant = 0, np.where(nb_dominants == 0)[0]
    while len(courant):
        rang[courant] = r
        nb_dominants = nb_dominants - inf[courant].sum(0)
        nb_dominants[courant] = -1
        r += 1
        courant = np.where(nb_dominants == 0)[0]
    return rang


def _crowding(F, idx):
    dist = np.zeros(len(idx))
    for o in range(2):
        ordre = np.argsort(F[idx, o])
        dist[ordre[0]] = dist[ordre[-1]] = np.inf
        etendue = F[idx[ordre[-1]], o] - F[idx[ordre[0]], o] or 1.0
        for a in range(1, len(idx) - 1):
            dist[ordre[a]] += (F[idx[ordre[a + 1]], o] - F[idx[ordre[a - 1]], o]) / etendue
    return dist


def _ox(p1, p2, rng):
    """Croisement OX : un segment du parent 1 est gardé, le reste est complété dans l'ordre du parent 2."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    enfant = [None] * n
    enfant[a:b + 1] = p1[a:b + 1]
    pris = set(p1[a:b + 1])
    reste = [g for g in p2 if g not in pris]
    pos = [i for i in range(n) if enfant[i] is None]
    for i, g in zip(pos, reste):
        enfant[i] = g
    return enfant


def _muter(perm, rng):
    n = len(perm)
    a, b = sorted(rng.sample(range(n), 2))
    r = rng.random()
    if r < 0.4:                                   # inversion d'un tronçon
        perm[a:b + 1] = perm[a:b + 1][::-1]
    elif r < 0.7:                                 # échange de deux points
        perm[a], perm[b] = perm[b], perm[a]
    else:                                         # insertion d'un point ailleurs
        g = perm.pop(a)
        perm.insert(b, g)


def nsga2(inst, taille_pop=100, generations=400, limite_temps=10, graine=0, p_croisement=0.9,
          p_mutation=0.35, amorces=True, patience=120):
    """
    NSGA-II. Individu = permutation des points de vente (1..k).
    amorces=True : 3 individus de départ construits par plus proche voisin (λ = 0, 0,5 et 1), sans amélioration ;
    le reste de la population est aléatoire.
    """
    t0 = time.perf_counter()
    nom = "NSGA-II"
    if inst["k"] <= 3:
        return _petit(inst, nom, t0)
    rng = random.Random(graine)
    k, d, t = inst["k"], inst["d"], inst["t"]
    ds, ts = d[d > 0].mean() or 1.0, t[t > 0].mean() or 1.0

    def obj(perm):
        return evaluer(inst, [0] + perm)

    pop = []
    if amorces:
        for lam in (0.0, 0.5, 1.0):
            pop.append(plus_proche_voisin(lam * d / ds + (1 - lam) * t / ts)[1:])
    while len(pop) < taille_pop:
        p = list(range(1, k + 1))
        rng.shuffle(p)
        pop.append(p)
    F = np.array([obj(p) for p in pop])

    def rang_crowd(F):
        rang = _tri_non_domine(F)
        crowd = np.zeros(len(F))
        for r in range(rang.max() + 1):
            idx = np.where(rang == r)[0]
            crowd[idx] = _crowding(F, idx)
        return rang, crowd

    rang, crowd = rang_crowd(F)
    gen, stagne, cle_prec = 0, 0, None
    while gen < generations and stagne < patience and time.perf_counter() - t0 < limite_temps:
        gen += 1

        def tournoi():
            a, b = rng.sample(range(len(pop)), 2)
            return a if (rang[a], -crowd[a]) < (rang[b], -crowd[b]) else b

        enfants = []
        while len(enfants) < taille_pop:
            p1, p2 = pop[tournoi()], pop[tournoi()]
            e = _ox(p1, p2, rng) if rng.random() < p_croisement else list(p1)
            if rng.random() < p_mutation:
                _muter(e, rng)
            enfants.append(e)
        Fe = np.array([obj(e) for e in enfants])
        pop2, F2 = pop + enfants, np.vstack([F, Fe])
        rang2 = _tri_non_domine(F2)
        choisis = []
        for r in range(rang2.max() + 1):
            idx = np.where(rang2 == r)[0]
            if len(choisis) + len(idx) <= taille_pop:
                choisis += list(idx)
            else:
                cd = _crowding(F2, idx)
                choisis += list(idx[np.argsort(-cd)][:taille_pop - len(choisis)])
                break
        pop, F = [pop2[i] for i in choisis], F2[choisis]
        rang, crowd = rang_crowd(F)
        cle = tuple(sorted({(round(a, 5), round(b, 5)) for a, b in F[rang == 0]}))
        stagne = stagne + 1 if cle == cle_prec else 0
        cle_prec = cle
    return _resultat(nom, inst, [[0] + p for p, r in zip(pop, rang) if r == 0], t0, exact=False,
                     generations=gen, parametres={"population": taille_pop, "croisement": p_croisement,
                                                  "mutation": p_mutation, "graine": graine})


# --------------------------------------------------------------------------- #
# Méthode 3a : exact par ε-contrainte (solveur CBC)
# --------------------------------------------------------------------------- #


def _modele_tsp(inst):
    n = inst["k"] + 1
    N = range(n)
    d, t = inst["d"], inst["t"]
    m = pulp.LpProblem("TSP_biobjectif", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", (N, N), cat="Binary")
    u = pulp.LpVariable.dicts("u", N, lowBound=1, upBound=n - 1)
    f1 = pulp.lpSum(d[i, j] * x[i][j] for i in N for j in N if i != j)
    f2 = pulp.lpSum(t[i, j] * x[i][j] for i in N for j in N if i != j)
    for i in N:
        m += x[i][i] == 0
        m += pulp.lpSum(x[i][j] for j in N if j != i) == 1
        m += pulp.lpSum(x[j][i] for j in N if j != i) == 1
    for i in range(1, n):                         # élimination des sous-tours (MTZ)
        for j in range(1, n):
            if i != j:
                m += u[i] - u[j] + (n - 1) * x[i][j] <= n - 2
    return m, x, f1, f2


def _tour_depuis_x(x, n):
    succ = {i: next(j for j in range(n) if j != i and (x[i][j].value() or 0) > 0.5) for i in range(n)}
    tour, c = [0], succ[0]
    while c != 0:
        tour.append(c)
        c = succ[c]
    return tour


def exact_epsilon(inst, limite_temps=30, pas=1e-3):
    """
    Méthode ε-contrainte : on minimise f1 (+ une toute petite part de f2 pour éviter les solutions dominées)
    sous la contrainte f2 <= ε, puis on abaisse ε juste sous le temps obtenu, jusqu'à l'infaisabilité.
    On obtient le front de Pareto EXACT (si le temps le permet : sinon « exact » = False, front partiel).
    """
    t0 = time.perf_counter()
    nom = "Exact ε-contrainte (CBC)"
    if inst["k"] <= 3:
        return _petit(inst, nom, t0)
    n = inst["k"] + 1
    d, t = inst["d"], inst["t"]
    rho = 1e-4 * (d[d > 0].mean() / t[t > 0].mean())
    m, x, f1, f2 = _modele_tsp(inst)
    m.setObjective(f1 + rho * f2)
    contrainte = None
    tours, complet = [], False
    eps = float("inf")
    while True:
        reste = limite_temps - (time.perf_counter() - t0)
        if reste <= 1:
            break
        if contrainte is not None:
            del m.constraints[contrainte]
        if eps < float("inf"):
            m += f2 <= eps, "epsilon"
            contrainte = "epsilon"
        m.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=max(1, int(reste))))
        if pulp.LpStatus[m.status] == "Infeasible":
            complet = True
            break
        if pulp.LpStatus[m.status] not in ("Optimal", "Not Solved") or m.objective.value() is None:
            break
        tour = _tour_depuis_x(x, n)
        v1, v2 = evaluer(inst, tour)
        tours.append(tour)
        eps = v2 - pas
    if not tours:
        return {"methode": nom, "front": [], "temps_s": time.perf_counter() - t0, "exact": False}
    return _resultat(nom, inst, tours, t0, exact=complet)


# --------------------------------------------------------------------------- #
# Méthode 3b : recherche locale de Pareto (PLS)
# --------------------------------------------------------------------------- #


def _voisins(inst, tour):
    """Voisins par inversion (2-opt) et insertion d'un point ; renvoie (f1, f2, i, j, type) via deltas O(1)."""
    d, t = inst["d"], inst["t"]
    n = len(tour)
    f1, f2 = evaluer(inst, tour)
    for i in range(1, n - 1):                                   # inversion du tronçon tour[i..j]
        for j in range(i + 1, n):
            a, b, c, e = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
            yield (f1 + d[a, c] + d[b, e] - d[a, b] - d[c, e],
                   f2 + t[a, c] + t[b, e] - t[a, b] - t[c, e], i, j, "inv")
    for i in range(1, n):                                       # déplacement du point tour[i]
        p, v, s = tour[i - 1], tour[i], tour[(i + 1) % n]
        r1 = d[p, v] + d[v, s] - d[p, s]
        r2 = t[p, v] + t[v, s] - t[p, s]
        reste = tour[:i] + tour[i + 1:]
        for q in range(len(reste)):
            if q == i - 1:
                continue
            u, w = reste[q], reste[(q + 1) % len(reste)]
            yield (f1 - r1 + d[u, v] + d[v, w] - d[u, w],
                   f2 - r2 + t[u, v] + t[v, w] - t[u, w], i, q, "ins")


def _appliquer(tour, i, j, genre):
    if genre == "inv":
        return tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
    v = tour[i]
    reste = tour[:i] + tour[i + 1:]
    return reste[:j + 1] + [v] + reste[j + 1:]


def pareto_local_search(inst, limite_temps=10, graine=0, taille_max=150):
    """
    Recherche locale de Pareto : on garde une archive de solutions non dominées. On explore les voisins
    (inversion, insertion) de chaque solution pas encore explorée ; tout voisin non dominé entre dans
    l'archive (et retire les solutions qu'il domine). On s'arrête quand tout est exploré (optimum local de
    Pareto) ou à la limite de temps.
    """
    t0 = time.perf_counter()
    nom = "Recherche locale de Pareto"
    if inst["k"] <= 3:
        return _petit(inst, nom, t0)
    rng = random.Random(graine)
    k, d, t = inst["k"], inst["d"], inst["t"]
    ds, ts = d[d > 0].mean() or 1.0, t[t > 0].mean() or 1.0
    departs = [plus_proche_voisin(lam * d / ds + (1 - lam) * t / ts) for lam in (0.0, 0.5, 1.0)]
    for _ in range(3):
        p = list(range(1, k + 1))
        rng.shuffle(p)
        departs.append([0] + p)
    archive = {}                                  # tuple(tour) -> [f1, f2, exploré]

    def inserer(tour, f1, f2):
        cle = tuple(tour)
        if cle in archive:
            return False
        for (g1, g2, _) in archive.values():
            if (g1 <= f1 + 1e-9 and g2 <= f2 + 1e-9):
                return False
        for c in [c for c, (g1, g2, _) in archive.items() if f1 <= g1 + 1e-9 and f2 <= g2 + 1e-9]:
            del archive[c]
        archive[cle] = [f1, f2, False]
        return True

    for tour in departs:
        inserer(tour, *evaluer(inst, tour))
    complet = False
    while time.perf_counter() - t0 < limite_temps:
        a_explorer = [c for c, v in archive.items() if not v[2]]
        if not a_explorer:
            complet = True
            break
        cle = rng.choice(a_explorer)
        archive[cle][2] = True
        tour = list(cle)
        for f1, f2, i, j, genre in _voisins(inst, tour):
            if any(g1 <= f1 + 1e-9 and g2 <= f2 + 1e-9 for (g1, g2, _) in archive.values()):
                continue
            inserer(_appliquer(tour, i, j, genre), f1, f2)
        if len(archive) > taille_max:                        # on garde les plus espacés
            front = sorted(archive.items(), key=lambda kv: kv[1][0])
            pas = len(front) / taille_max
            gardes = {front[int(a * pas)][0] for a in range(taille_max)}
            for c in [c for c in archive if c not in gardes]:
                del archive[c]
    return _resultat(nom, inst, [list(c) for c in archive], t0, exact=False, optimum_local=complet)


def methode_3(inst, k_max_exact=12, limite_exact=30, limite_pls=10, graine=0, forcer=None):
    """Méthode 3 : exacte si la tournée est petite (k <= k_max_exact), sinon recherche locale de Pareto."""
    if forcer == "exact" or (forcer is None and inst["k"] <= k_max_exact):
        return exact_epsilon(inst, limite_exact)
    return pareto_local_search(inst, limite_pls, graine)
