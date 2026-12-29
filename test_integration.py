"""
Test de bout en bout : Module 1 -> fichier d'échange -> Module 2 -> indicateurs consolidés.
Vérifie aussi que seuls les entrepôts concernés sont recalculés après une modification manuelle.
Lancer :  python test_integration.py
"""
import copy
import tempfile

from donnees import generer_instance
from echange import ecrire_echange, lire_echange
from heuristique import resoudre_heuristique
from plan import PARAMS_DEFAUT, calculer_plan, choix_par_defaut, exporter_excel, resume_scenario, retour_couts, synthese, totaux

params = dict(PARAMS_DEFAUT, limite_ga=2, limite_pls=2, limite_exact=10)
inst = generer_instance(3, 20, graine=42)
aff = resoudre_heuristique(inst)["affectation"]
with tempfile.TemporaryDirectory() as dossier:
    _, chemin, _ = ecrire_echange(inst, aff, "Heuristique", False, dossier)
    ech = lire_echange(chemin)                          # le Module 2 ne lit que le fichier
cache = {}
sous, res, recalc, reut = calculer_plan(ech, params, cache)
print("1er calcul : recalculés", recalc, "| réutilisés", reut)
assert reut == [] and len(recalc) == len(res)
choix = {e: choix_par_defaut(r) for e, r in res.items()}
print(synthese(sous, choix).to_string(index=False))

# modification manuelle : un magasin passe de l'entrepôt a vers l'entrepôt b
ech2 = copy.deepcopy(ech)
p = next(p for p in ech2["points_vente"] if p["entrepot"] == recalc[0])
p["entrepot"] = recalc[1]
ech2["modifiee_manuellement"] = True
sous2, res2, recalc2, reut2 = calculer_plan(ech2, params, cache)
print("après modification : recalculés", recalc2, "| réutilisés", reut2)
assert set(recalc2) <= {recalc[0], recalc[1]} and len(reut2) >= len(res) - 2
choix2 = {e: choix_par_defaut(r) for e, r in res2.items()}
print(totaux(sous2, choix2))
print(retour_couts(ech2, sous2, choix2).to_string(index=False))
assert len(exporter_excel(ech2, sous2, choix2)) > 1000
print(resume_scenario(ech2, sous2, choix2)["distance_km"], "km  -> test OK")
