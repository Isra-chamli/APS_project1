"""
Module 2 - Onglets « 4 · Tournées » (tableau de bord 2) et « 5 · Plan final » (indicateurs consolidés,
scénarios, export, retour vers le Module 1).
"""

import copy
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from echange import lire_echange, lire_echange_excel, liste_echanges
from plan import (PARAMS_DEFAUT, calculer_plan, charger_scenarios, choix_par_defaut, exporter_csv, exporter_excel,
                  resume_scenario, retour_couts, sauver_scenario, sequence, synthese, tableau_tournees, totaux)
from ui_commun import COULEUR_M2, PALETTE, SYMBOLE_M2, centre_zoom, fmt, style


# --------------------------------------------------------------------------- #
# Graphiques
# --------------------------------------------------------------------------- #
def figure_front(res, choix_sol, cle_selection=None):
    fig = go.Figure()
    noms = list(res["methodes"])
    for k, nom in enumerate(noms):
        f = res["methodes"][nom]["front"]
        fig.add_trace(go.Scatter(
            x=[s["f1"] for s in f], y=[s["f2"] for s in f], mode="lines+markers", name=nom,
            line=dict(color=COULEUR_M2[k % 3], width=1, dash="dot"),
            marker=dict(size=11 - 2 * k, symbol=SYMBOLE_M2[k % 3], color=COULEUR_M2[k % 3]),
            hovertemplate="Distance %{x:.1f} km<br>Temps %{y:.1f} min<extra>" + nom + "</extra>"))
    fig.add_trace(go.Scatter(x=[choix_sol["f1"]], y=[choix_sol["f2"]], mode="markers", name="Solution retenue",
                             marker=dict(size=20, symbol="star", color="#FFFFFF", line=dict(width=2, color="#F59E0B")),
                             hoverinfo="skip"))
    fig.update_layout(xaxis_title="Distance totale (km)", yaxis_title="Temps de conduite (min)",
                      legend=dict(orientation="h", y=1.18), clickmode="event+select")
    return style(fig, 430)


def figure_tournees(sous, choix, ech):
    """Carte des tournées retenues (une couleur par entrepôt, numéros = ordre de visite)."""
    fig = go.Figure()
    lats, lons = [], []
    for k, (eid, sol) in enumerate(choix.items()):
        s, couleur = sous[eid], PALETTE[k % len(PALETTE)]
        tour = sol["tour"] + [0]
        la, lo = [s["lat"][i] for i in tour], [s["lon"][i] for i in tour]
        lats += la
        lons += lo
        fig.add_trace(go.Scattermap(lat=la, lon=lo, mode="lines", line=dict(width=3, color=couleur),
                                    hoverinfo="skip", showlegend=False))
        ordre = sol["tour"][1:]
        fig.add_trace(go.Scattermap(
            lat=[s["lat"][i] for i in ordre], lon=[s["lon"][i] for i in ordre], mode="markers+text",
            marker=dict(size=15, color=couleur), text=[str(r + 1) for r in range(len(ordre))],
            textfont=dict(color="#0B1220", size=10), name=f"Tournée {eid} {s['nom']}",
            hovertext=[f"{s['ids'][i]} · visite n°{r + 1} · demande {s['demande'][i]}" for r, i in enumerate(ordre)],
            hoverinfo="text"))
        fig.add_trace(go.Scattermap(lat=[s["lat"][0]], lon=[s["lon"][0]], mode="markers+text",
                                    marker=dict(size=24, color=couleur), text=[eid], textposition="top right",
                                    textfont=dict(color="#fff"), showlegend=False,
                                    hovertext=f"{eid} {s['nom']}", hoverinfo="text"))
    centre, zoom = centre_zoom(lats, lons)
    fig.update_layout(map=dict(style="carto-darkmatter", center=centre, zoom=zoom), margin=dict(l=0, r=0, t=0, b=0),
                      height=520, paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.02, yanchor="top", font=dict(color="#E6EAF2")))
    return fig


# --------------------------------------------------------------------------- #
# Choix du décideur
# --------------------------------------------------------------------------- #
def choix_courants(preference):
    """Solution retenue pour chaque entrepôt : le clic du décideur s'il existe, sinon le compromis réseau."""
    plan = st.session_state["plan"]
    sur = st.session_state.setdefault("surcharges", {})
    choix = {}
    for eid, res in plan["res"].items():
        o = sur.get(eid)
        choix[eid] = o["sol"] if o and o["sig"] == res["signature"] else choix_par_defaut(res, preference)
    return choix


def _source_echange():
    """Choix du fichier d'échange à lire ; renvoie le dict ou None."""
    options = ["Affectation validée dans l'onglet 3", "Fichier du dossier echange/", "Importer un fichier (Excel ou JSON)"]
    src = st.radio("Source de l'affectation", options, horizontal=True, key="m2_source",
                   help="Le Module 2 ne lit que le fichier d'échange produit par la validation du Module 1.")
    try:
        if src == options[0]:
            if "ech_valide" not in st.session_state:
                st.info("Aucune affectation validée pour l'instant : valide-en une dans l'onglet « 3 · Décision », "
                        "ou choisis un fichier existant ci-dessus.")
                return None
            return lire_echange(st.session_state["ech_valide"])
        if src == options[1]:
            fichiers = liste_echanges()
            if not fichiers:
                st.info("Le dossier echange/ est vide.")
                return None
            f = st.selectbox("Fichier d'échange", fichiers)
            return lire_echange(f"echange/{f}")
        up = st.file_uploader("Fichier d'échange (.xlsx ou .json)", type=["xlsx", "json"])
        if up is None:
            return None
        return lire_echange_excel(up.getvalue()) if up.name.endswith(".xlsx") else lire_echange(up.getvalue().decode("utf-8"))
    except ValueError as e:
        st.error(str(e))
        return None


# --------------------------------------------------------------------------- #
# Onglet 4 : tournées
# --------------------------------------------------------------------------- #
def afficher_tournees():
    ech = _source_echange()
    if ech is None:
        return
    n_pts = len(ech["points_vente"])
    st.markdown(f"**Scénario :** {ech['scenario']} · {len(ech['entrepots'])} entrepôts · {n_pts} points de vente"
                + (" · *modifié à la main*" if ech.get("modifiee_manuellement") else ""))

    with st.expander("Paramètres des tournées et des méthodes"):
        a, b, c = st.columns(3)
        vitesse = a.number_input("Vitesse moyenne (km/h)", 20, 120, int(PARAMS_DEFAUT["vitesse"]),
                                 help="Temps de trajet = distance / vitesse x facteur de congestion.")
        cmin = b.number_input("Congestion min", 1.0, 3.0, PARAMS_DEFAUT["cong_min"], 0.1)
        cmax = c.number_input("Congestion max", 1.0, 3.0, PARAMS_DEFAUT["cong_max"], 0.1,
                              help="Chaque arc reçoit un facteur tiré entre min et max (fixé par la graine) : "
                                   "c'est ce qui rend distance et temps différents.")
        service = a.number_input("Temps de service par arrêt (min)", 0, 120, int(PARAMS_DEFAUT["service"]))
        graine_m = b.number_input("Graine des matrices", 0, 9999, PARAMS_DEFAUT["graine_matrices"])
        graine = c.number_input("Graine des méthodes", 0, 999, PARAMS_DEFAUT["graine"])
        nb_lambda = a.slider("Somme pondérée : nombre de valeurs de λ", 5, 51, PARAMS_DEFAUT["nb_lambda"], 2)
        pop = b.slider("NSGA-II : taille de population", 20, 300, PARAMS_DEFAUT["pop"], 10)
        lim_ga = c.number_input("NSGA-II : limite de temps (s)", 1, 120, PARAMS_DEFAUT["limite_ga"])
        k_max = a.number_input("Méthode 3 exacte si arrêts ≤", 3, 15, PARAMS_DEFAUT["k_max_exact"],
                               help="Au-delà, la méthode 3 est la recherche locale de Pareto (le solveur serait trop lent).")
        lim_ex = b.number_input("Limite du solveur exact (s)", 5, 600, PARAMS_DEFAUT["limite_exact"])
        lim_pls = c.number_input("Limite recherche locale de Pareto (s)", 1, 120, PARAMS_DEFAUT["limite_pls"])
    params = {"vitesse": float(vitesse), "cong_min": float(cmin), "cong_max": float(max(cmax, cmin)),
              "service": float(service), "graine_matrices": int(graine_m), "nb_lambda": int(nb_lambda),
              "pop": int(pop), "limite_ga": int(lim_ga), "graine": int(graine), "k_max_exact": int(k_max),
              "limite_exact": int(lim_ex), "limite_pls": int(lim_pls)}

    if st.button("🚚 Calculer les tournées (3 méthodes par entrepôt)", type="primary", width="stretch"):
        cache = st.session_state.setdefault("cache_tournees", {})
        with st.spinner("Calcul des tournées..."):
            sous, res, recalc, reut = calculer_plan(ech, params, cache)
        st.session_state["plan"] = {"ech": ech, "sous": sous, "res": res, "params": params,
                                    "recalcules": recalc, "reutilises": reut}
        st.session_state["derniere_selection"] = {}
    plan = st.session_state.get("plan")
    if plan is None:
        st.info("Clique sur **Calculer les tournées**. Pour chaque entrepôt, trois méthodes de nature différente "
                "produisent un front de Pareto distance / temps.")
        return
    if plan["ech"]["scenario"] != ech["scenario"] or plan["params"] != params:
        st.warning("L'affectation ou les paramètres ont changé depuis le dernier calcul : clique sur « Calculer les "
                   "tournées ». Seuls les entrepôts concernés seront recalculés.")
    if plan["recalcules"] or plan["reutilises"]:
        st.caption(f"Dernier calcul : recalculés → {', '.join(plan['recalcules']) or 'aucun'} · "
                   f"réutilisés (inchangés) → {', '.join(plan['reutilises']) or 'aucun'}")

    sous, res = plan["sous"], plan["res"]
    pref = st.slider("Compromis par défaut pour tout le réseau : priorité distance ← → priorité temps", 0.0, 1.0, 0.5, 0.05, key="m2_pref",
                     help="Pour chaque entrepôt, la solution la plus proche de ce compromis est retenue, sauf si "
                          "tu cliques toi-même sur un point du front.")
    choix = choix_courants(pref)
    eid = st.selectbox("Entrepôt à examiner", list(res), format_func=lambda e: f"{e} {sous[e]['nom']} · {sous[e]['k']} arrêts")
    r, s = res[eid], sous[eid]

    st.markdown("**Qualité des trois méthodes sur cet entrepôt**")
    lignes = []
    for nom, m in r["methodes"].items():
        q = r["qualite"].get(nom, {})
        lignes.append({"Méthode": nom, "Solutions du front": q.get("points"),
                       "Hypervolume (0-1,21)": round(q.get("hypervolume", 0), 3),
                       "Contribution au front combiné (%)": round(q.get("contribution_%", 0), 1),
                       "Temps de réponse (s)": round(m["temps_s"], 3),
                       "Front exact": "Oui" if m.get("exact") else "Non"})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption("Hypervolume : surface « dominée » par le front (objectifs ramenés entre 0 et 1) ; plus il est grand, "
               "meilleur est le front. Contribution : part du front combiné (les 3 méthodes ensemble) que la méthode "
               "fournit. « Front exact » = Oui quand la méthode garantit d'avoir tout le front (énumération ou "
               "solveur terminé).")

    gauche, droite = st.columns([3, 2], gap="large")
    cle = f"front_{eid}_{r['signature'][:8]}"
    with gauche:
        st.markdown("**Front de Pareto : clique sur un point pour choisir ton compromis**")
        ev = st.plotly_chart(figure_front(r, choix[eid]), key=cle, on_select="rerun", selection_mode="points",
                             width="stretch")
        noms = list(r["methodes"])
        pts = (ev or {}).get("selection", {}).get("points", []) if isinstance(ev, dict) or hasattr(ev, "get") else []
        dernieres = st.session_state.setdefault("derniere_selection", {})
        if pts:
            p = pts[0]
            marque = (p.get("curve_number"), p.get("point_index"))
            if marque != dernieres.get(cle) and marque[0] is not None and marque[0] < len(noms):
                dernieres[cle] = marque
                sol = dict(r["methodes"][noms[marque[0]]]["front"][marque[1]], methode=noms[marque[0]])
                st.session_state.setdefault("surcharges", {})[eid] = {"sig": r["signature"], "sol": sol}
                st.rerun()
    with droite:
        sol = choix[eid]
        service = s["k"] * s["service"]
        a, b = st.columns(2)
        a.metric("Distance", f"{sol['f1']:.1f} km", border=True)
        b.metric("Temps total", f"{sol['f2'] + service:.0f} min", border=True,
                 help=f"Conduite {sol['f2']:.0f} min + service {service:.0f} min ({s['k']} arrêts).")
        st.caption(f"Solution retenue : {sol.get('methode', 'compromis')}.")
        if eid in st.session_state.get("surcharges", {}) and st.button("↩️ Revenir au compromis automatique", key=f"rz_{eid}"):
            del st.session_state["surcharges"][eid]
            st.rerun()
        liste = ["— choisir dans la liste —"] + [f"{i + 1}. {x['f1']:.1f} km · {x['f2']:.0f} min"
                                                  for i, x in enumerate(r["front_combine"])]
        pick = st.selectbox("Ou choisir dans le front combiné", liste, key=f"liste_{cle}",
                            help="Alternative au clic sur le graphique.")
        if pick != liste[0] and dernieres.get(f"liste_{cle}") != pick:
            dernieres[f"liste_{cle}"] = pick
            st.session_state.setdefault("surcharges", {})[eid] = {"sig": r["signature"],
                                                                  "sol": r["front_combine"][liste.index(pick) - 1]}
            st.rerun()
        st.markdown("**Séquence de visites**")
        st.dataframe(sequence(s, sol), hide_index=True, height=260, width="stretch")

    st.markdown("**Carte de la tournée**")
    st.plotly_chart(figure_tournees(sous, {eid: sol}, plan["ech"]), width="stretch")
    st.markdown("**Synthèse par entrepôt et totaux du réseau**")
    st.dataframe(synthese(sous, choix), hide_index=True, width="stretch")


# --------------------------------------------------------------------------- #
# Onglet 5 : plan final, scénarios, retour
# --------------------------------------------------------------------------- #
def afficher_plan(relancer_module1=None):
    plan = st.session_state.get("plan")
    if plan is None:
        st.info("Calcule d'abord les tournées dans l'onglet « 4 · Tournées ».")
        return
    ech, sous = plan["ech"], plan["sous"]
    pref = st.session_state.get("m2_pref", 0.5)
    choix = choix_courants(pref)
    t = totaux(sous, choix)

    st.markdown("**Indicateurs consolidés (Module 1 + Module 2)**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Coût d'affectation (M1)", f"{fmt(ech.get('cout_total') or 0)} TND", border=True)
    k2.metric("Distance totale (M2)", f"{fmt(t['distance_km'])} km", border=True)
    k3.metric("Temps total (M2)", f"{fmt(t['temps_total_min'], 0)} min", border=True,
              help="Somme des temps de conduite et de service de tous les véhicules.")
    k4.metric("Tournée la plus longue", f"{fmt(t['tournee_la_plus_longue_min'], 0)} min", border=True,
              help="Durée de la tournée la plus longue : c'est le temps nécessaire si les véhicules partent ensemble.")
    st.dataframe(synthese(sous, choix), hide_index=True, width="stretch")
    st.plotly_chart(figure_tournees(sous, choix, ech), width="stretch")

    st.markdown("**Exporter le plan de distribution**")
    c1, c2 = st.columns(2)
    c1.download_button("📥 Excel (synthèse, tournées, affectation)", exporter_excel(ech, sous, choix),
                       file_name=f"plan_{ech['scenario']}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    c2.download_button("📥 CSV des tournées", exporter_csv(sous, choix), file_name=f"plan_{ech['scenario']}.csv",
                       mime="text/csv", width="stretch")

    st.markdown("**Scénarios enregistrés**")
    a, b = st.columns([3, 1], gap="medium")
    nom = a.text_input("Nom du scénario", value=ech["scenario"], label_visibility="collapsed")
    if b.button("💾 Enregistrer", width="stretch"):
        chemin = sauver_scenario(resume_scenario(ech, sous, choix, nom))
        st.success(f"Scénario enregistré : {chemin}")
    scen = charger_scenarios()
    if len(scen) >= 1:
        df = pd.DataFrame([{"Scénario": s["nom"], "Coût d'affectation (TND)": s["cout_affectation"],
                            "Distance (km)": s["distance_km"], "Temps total (min)": s["temps_total_min"],
                            "Tournée la plus longue (min)": s["tournee_la_plus_longue_min"],
                            "Modifié à la main": "Oui" if s.get("modifiee") else "Non",
                            "Méthode de départ": s.get("methode_depart")} for s in scen])
        st.dataframe(df, hide_index=True, width="stretch")
        if len(scen) >= 2:
            f = go.Figure()
            for col, couleur in (("Distance (km)", "#22D3EE"), ("Temps total (min)", "#F59E0B")):
                f.add_bar(x=df["Scénario"], y=df[col], name=col, marker_color=couleur)
            f.update_layout(barmode="group", legend=dict(orientation="h", y=1.15))
            st.plotly_chart(style(f, 320), width="stretch")
        else:
            st.caption("Enregistre un deuxième scénario (par exemple après une modification manuelle) pour les comparer.")
    else:
        st.caption("Aucun scénario enregistré pour l'instant.")

    with st.expander("🔁 Retour vers le Module 1 (facultatif) : les coûts c_ij sont-ils réalistes ?"):
        st.caption("Coût supposé = demande × distance directe × coût unitaire. Coût de tournée = demande × distance "
                   "parcourue le long de la tournée jusqu'au point × coût unitaire (la marchandise voyage jusqu'à son "
                   "arrêt). Un facteur de 1,3 veut dire que la tournée coûte 30 % de plus que ce que le Module 1 supposait.")
        df = retour_couts(ech, sous, choix)
        st.dataframe(df, hide_index=True, width="stretch")
        gros = df[df["Écart (%)"].abs() > 15]
        if gros.empty:
            st.success("Les écarts sont faibles (moins de 15 %) : les coûts du Module 1 restent cohérents.")
        else:
            st.warning(f"Écart important pour : {', '.join(gros['Entrepôt'])}. Tu peux relancer le Module 1 avec des "
                       "coûts corrigés (les coûts c_ij de chaque entrepôt sont multipliés par son facteur).")
            if relancer_module1 is not None and st.button("♻️ Relancer le Module 1 avec les coûts corrigés"):
                relancer_module1({r["Entrepôt"]: r["Facteur"] for _, r in df.iterrows()})
                st.success("Module 1 relancé avec les coûts corrigés : va dans les onglets 2 et 3, puis valide à nouveau.")
