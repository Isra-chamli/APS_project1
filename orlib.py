"""
Source A - Benchmarks OR-Library : problème d'affectation généralisée (GAP).

Les fichiers viennent de l'OR-Library (J.E. Beasley) :
  https://people.brunel.ac.uk/~mastjjb/jeb/orlib/gapinfo.html
Licence : le site indique que tout le matériel est « freely available for use » (licence MIT).
Fichiers : gap1 à gap12 (problèmes de MAXIMISATION), gapa à gapd (problèmes de MINIMISATION).
Les mêmes instances (types A à E) sont aussi sur la page de M. Yagiura :
  https://www-or.amp.i.kyoto-u.ac.jp/~yagiura/gap/

Format d'un fichier (décrit sur la page OR-Library) :
  nombre P de problèmes dans le fichier
  puis, pour chaque problème :
    m n                                   (m agents = entrepôts, n tâches = magasins)
    pour chaque agent : le coût d'affecter chaque tâche à cet agent        (m lignes de n nombres)
    pour chaque agent : la ressource consommée par chaque tâche             (m lignes de n nombres)
    la capacité de chaque agent                                             (m nombres)
Les fichiers de la page de M. Yagiura ont le même format, sans le nombre P au début.
Ici la lecture se fait sur la suite de nombres, sans dépendre des retours à la ligne.

Correspondance avec notre modèle :
  agent j = entrepôt j, tâche i = magasin i, coût = c_ij, ressource = conso[i][j], capacité = Q_j.
  Différence avec nos données générées : la ressource consommée dépend de l'agent.

Problèmes de maximisation (gap1 à gap12) : on cherche à maximiser le profit total.
  Comme chaque magasin est affecté une seule fois, c'est équivalent à minimiser
  la somme de (M - profit_ij), où M est le plus grand profit du fichier.
  valeur d'origine = n x M - coût minimisé  (voir valeur_originale).
"""


def lire_orlib(texte):
    """Renvoie la liste des problèmes d'un fichier : (m, n, cout[m][n], conso[m][n], capacites[m])."""
    try:
        nombres = [float(x) for x in texte.split()]
    except ValueError:
        raise ValueError("Le fichier contient autre chose que des nombres : ce n'est pas un fichier OR-Library.")
    for avec_p in (True, False):
        try:
            return _analyser(nombres, avec_p)
        except (ValueError, IndexError):
            continue
    raise ValueError("Format non reconnu : ce n'est pas un fichier GAP de l'OR-Library.")


def _analyser(nombres, avec_p):
    pos, problemes = 0, []
    nb_attendu = None
    if avec_p:
        nb_attendu = int(nombres[0])
        pos = 1
    while pos < len(nombres):
        m, n = int(nombres[pos]), int(nombres[pos + 1])
        pos += 2
        if m <= 0 or n <= 0 or pos + 2 * m * n + m > len(nombres):
            raise ValueError("fichier trop court")
        cout = [nombres[pos + j * n: pos + (j + 1) * n] for j in range(m)]
        pos += m * n
        conso = [nombres[pos + j * n: pos + (j + 1) * n] for j in range(m)]
        pos += m * n
        capacites = nombres[pos: pos + m]
        pos += m
        problemes.append((m, n, cout, conso, capacites))
        if avec_p and len(problemes) == nb_attendu:
            break
    if not problemes or (avec_p and (len(problemes) != nb_attendu or pos != len(nombres))):
        raise ValueError("nombre de problèmes incohérent")
    return problemes


def _entier_si_possible(x):
    return int(x) if float(x).is_integer() else x


def construire_instance(probleme, nom, maximisation=False):
    """Transforme un problème lu en instance utilisable par nos 3 méthodes."""
    m, n, cout, conso, capacites = probleme
    M = max(max(ligne) for ligne in cout)
    c = [[(M - cout[j][i]) if maximisation else cout[j][i] for j in range(m)] for i in range(n)]
    cs = [[conso[j][i] for j in range(m)] for i in range(n)]
    entrepots = [{"id": f"E{j + 1}", "nom": f"Agent {j + 1}", "lat": None, "lon": None,
                  "capacite": _entier_si_possible(capacites[j])} for j in range(m)]
    points = [{"id": f"P{i + 1}", "lat": None, "lon": None,
               "demande": round(sum(cs[i]) / m, 1)} for i in range(n)]   # moyenne, pour l'affichage
    return {"nom": nom, "source": "OR-Library", "graine": None, "entrepots": entrepots,
            "points_vente": points, "cout": c, "conso": cs, "distance": None,
            "maximisation": maximisation, "M": M, "n": n}


def valeur_originale(inst, cout_min):
    """Valeur dans l'énoncé d'origine : le profit pour gap1-gap12, le coût pour gapa-gapd."""
    if inst.get("maximisation"):
        return inst["n"] * inst["M"] - cout_min
    return cout_min
