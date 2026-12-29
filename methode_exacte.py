"""
Méthode 1 - Modèle mathématique (MILP) résolu par le solveur CBC (via PuLP).

Problème d'allocation pure = problème d'affectation généralisée (GAP) :
    min  Σi Σj c_ij x_ij
    s.c. Σj x_ij = 1             pour tout point de vente i   (un seul entrepôt)
         Σi d_i x_ij <= Q_j      pour tout entrepôt j          (capacité)
         x_ij ∈ {0,1}

Le cahier des charges demande « l'optimum ou l'écart à la meilleure borne » : en plus de la solution,
on calcule une BORNE INFÉRIEURE (relaxation linéaire : x_ij continu entre 0 et 1). Le coût de toute
solution réalisable est >= cette borne, donc (coût - borne) / borne majore l'écart à l'optimum.
"""

import time
import pulp


def _construire(inst, binaire):
    P, E = inst["points_vente"], inst["entrepots"]
    I, J = range(len(P)), range(len(E))
    c = inst["cout"]
    modele = pulp.LpProblem("Affectation_GAP", pulp.LpMinimize)
    if binaire:
        x = pulp.LpVariable.dicts("x", (I, J), cat="Binary")
    else:
        x = pulp.LpVariable.dicts("x", (I, J), lowBound=0, upBound=1, cat="Continuous")
    # Objectif : coût total d'affectation
    modele += pulp.lpSum(c[i][j] * x[i][j] for i in I for j in J)
    # Chaque point de vente est servi par un seul entrepôt
    for i in I:
        modele += pulp.lpSum(x[i][j] for j in J) == 1, f"affectation_{i}"
    # Capacité des entrepôts
    for j in J:
        modele += pulp.lpSum(inst["conso"][i][j] * x[i][j] for i in I) <= E[j]["capacite"], f"capacite_{j}"
    return modele, x, I, J


def borne_inferieure(inst, limite_temps=20):
    """Valeur de la relaxation linéaire (None si le solveur ne la donne pas)."""
    modele, _, _, _ = _construire(inst, binaire=False)
    modele.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=limite_temps))
    if pulp.LpStatus[modele.status] != "Optimal":
        return None
    return pulp.value(modele.objective)


def resoudre_milp(inst, limite_temps=60, afficher=False):
    modele, x, I, J = _construire(inst, binaire=True)

    t0 = time.perf_counter()
    solveur = pulp.PULP_CBC_CMD(msg=afficher, timeLimit=limite_temps)
    modele.solve(solveur)
    duree = time.perf_counter() - t0

    statut = pulp.LpStatus[modele.status]
    if statut not in ("Optimal", "Not Solved") or modele.objective.value() is None:
        return {"methode": "MILP (CBC)", "statut": statut, "affectation": None, "temps_s": duree}

    aff = [max(J, key=lambda j: x[i][j].value() or 0) for i in I]
    # Optimalité prouvée si le solveur a fini avant la limite de temps
    optimal = statut == "Optimal" and duree < limite_temps * 0.98
    cout = pulp.value(modele.objective)
    borne = borne_inferieure(inst)
    if optimal:
        borne = cout          # optimum prouvé : il est sa propre borne
    ecart_borne = None if (borne is None or abs(borne) < 1e-9) else 100 * (cout - borne) / abs(borne)
    return {"methode": "MILP (CBC)", "statut": "Optimal" if optimal else "Limite de temps atteinte",
            "affectation": aff, "cout": cout, "temps_s": duree,
            "borne_inf": borne, "ecart_borne_%": ecart_borne}
