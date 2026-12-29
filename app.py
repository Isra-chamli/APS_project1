"""
Outil APS - Module 1 (affectation magasins -> entrepôts) + Module 2 (tournées bi-objectif)

Lancer :  python -m streamlit run app.py

Page organisée en 6 onglets :
  1. Paramètres  : choisir les données, régler les méthodes, lancer le calcul
  2. Comparaison : comparer les 3 méthodes (exacte, heuristique, algorithme génétique)
  3. Décision    : carte, charge des entrepôts, modification à la main, validation
  4. Tournées    : Module 2, front de Pareto distance/temps, choix d'un compromis, carte (tableau de bord 2)
  5. Plan final  : indicateurs consolidés, scénarios, export Excel/CSV, retour vers le Module 1
  6. Aide        : guide et lexique
La validation écrit le fichier d'échange pour le Module 2 (dossier echange/).
"""

import copy
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import statistics as stt

from donnees import MODELE_CSV_ENTREPOTS, MODELE_CSV_POINTS, generer_instance, instance_depuis_csv, petit_exemple
from echange import echange_vers_excel, ecrire_echange
from evaluation import charges, cout_total, depassement, indicateurs
from genetique import algorithme_genetique
from heuristique import resoudre_heuristique
from methode_exacte import resoudre_milp
from orlib import construire_instance, lire_orlib, valeur_originale
import ui_module2

st.set_page_config(page_title="Outil APS · Affectation et tournées", page_icon="📦", layout="wide",
                   initial_sidebar_state="collapsed")

TAILLES = {
    "Exemple (2 entrepôts, 5 magasins)": None,
    "Petite (3 entrepôts, 20 magasins)": (3, 20),
    "Moyenne (5 entrepôts, 50 magasins)": (5, 50),
    "Grande (10 entrepôts, 200 magasins)": (10, 200),
    "Personnalisée": "perso",
    "Fichier OR-Library (benchmark)": "orlib",
    "Données réelles (2 fichiers CSV)": "csv",
}
M_EXACTE, M_HEUR, M_GA = "Exacte (MILP)", "Heuristique (regret + RL)", "Algorithme génétique"
COULEUR_METHODE = {M_EXACTE: "#22D3EE", M_HEUR: "#F59E0B", M_GA: "#A78BFA"}
ICONE_METHODE = {M_EXACTE: "🧮", M_HEUR: "⚡", M_GA: "🧬"}
PALETTE = ["#22D3EE", "#F59E0B", "#A78BFA", "#34D399", "#FB7185", "#60A5FA", "#FBBF24", "#F472B6",
           "#2DD4BF", "#C084FC"]

st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1E293B 0%, #0F766E 55%, #7C3AED 120%);
       border-radius: 18px; padding: 26px 30px; margin-bottom: 14px;}
.hero h1 {margin: 0; font-size: 2rem; color: #fff;}
.hero p {margin: 6px 0 0 0; color: #D6E4F0; font-size: 1.02rem;}
.etapes {display: flex; gap: 10px; margin: 6px 0 18px 0; flex-wrap: wrap;}
.etape {background: #131C2E; border: 1px solid #243049; border-radius: 999px; padding: 6px 14px;
        color: #AEB8CC; font-size: .92rem;}
.etape b {color: #F59E0B;}
.carte-m {background: #131C2E; border: 1px solid #243049; border-radius: 16px; padding: 16px 18px; height: 100%;}
.carte-m.best {border: 2px solid #F59E0B; box-shadow: 0 0 0 3px rgba(245,158,11,.15);}
.carte-m .nom {font-size: .95rem; color: #AEB8CC;}
.carte-m .cout {font-size: 1.9rem; font-weight: 700; color: #fff; margin: 2px 0;}
.carte-m .detail {font-size: .88rem; color: #AEB8CC;}
.badge {display: inline-block; background: #F59E0B; color: #1a1200; border-radius: 999px; font-size: .75rem;
        font-weight: 700; padding: 2px 9px; margin-left: 6px;}
.badge.no {background: #FB7185; color: #2b0008;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Calculs
# --------------------------------------------------------------------------- #
def lancer_methodes(inst, lim_milp, lim_ga, graine_ga, pop_ga, nb_exec_ga=1):
    """Lance les 3 méthodes et renvoie un dict {nom: résultat}. L'algorithme génétique (stochastique) peut être
    lancé plusieurs fois : on garde la meilleure exécution et on note moyenne et écart-type."""
    runs = [algorithme_genetique(inst, taille_pop=pop_ga, limite_temps=lim_ga, graine=graine_ga + g)
            for g in range(max(1, nb_exec_ga))]
    runs_ok = [r for r in runs if r["cout"] is not None]
    if runs_ok:
        ga = dict(min(runs_ok, key=lambda r: r["cout"]))
        ga["temps_s"] = stt.mean(r["temps_s"] for r in runs)
        if len(runs) > 1:
            ga["remarque"] = (f"moy. {stt.mean(r['cout'] for r in runs_ok):.1f} / écart-type "
                              f"{stt.pstdev([r['cout'] for r in runs_ok]):.1f} sur {len(runs_ok)} exéc.")
    else:
        ga = runs[0]
    res = {M_EXACTE: resoudre_milp(inst, lim_milp), M_HEUR: resoudre_heuristique(inst), M_GA: ga}
    return {k: v for k, v in res.items() if v.get("affectation") is not None}


def tableau_comparaison(inst, res):
    reals = [v["cout"] for v in res.values() if depassement(inst, v["affectation"]) == 0]
    meilleur = min(reals) if reals else None
    lignes = []
    borne = res.get(M_EXACTE, {}).get("borne_inf")
    for nom, r in res.items():
        ind = indicateurs(inst, r["affectation"])
        realisable = ind["realisable"]
        ecart = None if (meilleur is None or not realisable) else 100 * (r["cout"] - meilleur) / meilleur
        lignes.append({
            "Méthode": nom if realisable else f"{nom} (non réalisable)",
            "Coût total (TND)": round(r["cout"], 1),
            "Écart (%)": None if ecart is None else round(ecart, 2),
            "Temps de réponse (s)": round(r["temps_s"], 4),
            "Entrepôts utilisés": ind["entrepots_utilises"],
            "Utilisation moy. (%)": ind["taux_utilisation_moyen_%"],
            "Distance moy. (km)": ind["distance_moyenne_km"],
            "Capacités OK": "Oui" if realisable else "Non",
            "Écart à la borne (%)": None if (borne is None or not realisable or abs(borne) < 1e-9)
            else round(100 * (r["cout"] - borne) / abs(borne), 2),
            "Remarque": r.get("remarque") or r.get("statut", ""),
        })
        if inst.get("maximisation"):
            lignes[-1]["Valeur d'origine (profit)"] = round(valeur_originale(inst, r["cout"]), 1)
    return pd.DataFrame(lignes).dropna(axis=1, how="all")


def etiquette(inst, j):
    e = inst["entrepots"][j]
    return f"{e['id']} {e['nom']}"


def fmt(x):
    return f"{x:,.1f}".replace(",", " ")


# --------------------------------------------------------------------------- #
# Graphiques (thème sombre)
# --------------------------------------------------------------------------- #
def style(fig, hauteur):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=hauteur, margin=dict(l=0, r=0, t=30, b=0), font=dict(color="#E6EAF2"))
    return fig


def figure_carte(inst, aff):
    E, P = inst["entrepots"], inst["points_vente"]
    fig = go.Figure()
    for j, e in enumerate(E):
        couleur = PALETTE[j % len(PALETTE)]
        mags = [i for i, a in enumerate(aff) if a == j]
        lats, lons = [], []
        for i in mags:
            lats += [P[i]["lat"], e["lat"], None]
            lons += [P[i]["lon"], e["lon"], None]
        if mags:
            fig.add_trace(go.Scattermap(lat=lats, lon=lons, mode="lines", line=dict(width=2, color=couleur),
                                        opacity=0.75, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scattermap(
            lat=[P[i]["lat"] for i in mags], lon=[P[i]["lon"] for i in mags], mode="markers",
            marker=dict(size=10, color=couleur), name=f"Magasins de {e['id']} {e['nom']}",
            text=[f"{P[i]['id']} - demande {P[i]['demande']}" for i in mags], hoverinfo="text"))
        fig.add_trace(go.Scattermap(
            lat=[e["lat"]], lon=[e["lon"]], mode="markers+text", marker=dict(size=22, color=couleur),
            text=[e["id"]], textposition="top right", textfont=dict(color="#fff"), showlegend=False,
            hovertext=f"{e['id']} {e['nom']} - capacité {e['capacite']}", hoverinfo="text"))
    lats = [p["lat"] for p in P] + [e["lat"] for e in E]
    lons = [p["lon"] for p in P] + [e["lon"] for e in E]
    ecart_lat = max((max(lats) - min(lats)) * 1.4, 0.2)
    ecart_lon = max((max(lons) - min(lons)) * 1.4, 0.2)
    zoom = max(4, min(11, min(math.log2(700 * 360 / (512 * ecart_lon)),
                              math.log2(520 * 360 / (512 * 1.22 * ecart_lat)))))
    fig.update_layout(
        map=dict(style="carto-darkmatter",
                 center=dict(lat=(max(lats) + min(lats)) / 2, lon=(max(lons) + min(lons)) / 2), zoom=zoom),
        margin=dict(l=0, r=0, t=0, b=0), height=520, paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.02, yanchor="top", font=dict(color="#E6EAF2")))
    return fig


def figure_charge(inst, aff):
    E = inst["entrepots"]
    ch = charges(inst, aff)
    noms = [f"{e['id']} {e['nom']}" for e in E]
    fig = go.Figure()
    fig.add_bar(y=noms, x=[e["capacite"] for e in E], name="Capacité", orientation="h", marker_color="#334155")
    fig.add_bar(y=noms, x=ch, name="Charge affectée", orientation="h",
                marker_color=["#FB7185" if ch[j] > E[j]["capacite"] else "#22D3EE" for j in range(len(E))],
                text=[f"{100 * ch[j] / E[j]['capacite']:.0f} %" for j in range(len(E))], textposition="auto")
    fig.update_layout(barmode="group", xaxis_title="Unités", legend=dict(orientation="h", y=1.15))
    return style(fig, max(260, 70 * len(E) + 120))


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.markdown("""
<div class="hero">
  <h1>📦 Outil APS · Distribution et tournées</h1>
  <p>Module 1 : affecter les magasins aux entrepôts · Module 2 : planifier les tournées · le décideur choisit.</p>
</div>
<div class="etapes">
  <span class="etape"><b>1</b> Paramètres</span>
  <span class="etape"><b>2</b> Comparaison</span>
  <span class="etape"><b>3</b> Décision</span>
  <span class="etape"><b>4</b> Tournées</span>
  <span class="etape"><b>5</b> Plan final</span>
  <span class="etape"><b>?</b> Aide</span>
</div>
""", unsafe_allow_html=True)

onglet_param, onglet_comp, onglet_dec, onglet_tour, onglet_plan, onglet_aide = st.tabs(
    ["⚙️ 1 · Paramètres", "📊 2 · Comparaison", "✅ 3 · Décision", "🚚 4 · Tournées", "🗺️ 5 · Plan final", "❓ Aide"])

# ------------------------------- Onglet 1 : paramètres ----------------------- #
with onglet_param:
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        with st.container(border=True):
            st.subheader("Les données")
            choix_taille = st.selectbox(
                "Taille du problème", list(TAILLES), index=1,
                help="Plus il y a de magasins, plus le problème est difficile. Commence par « Petite ». "
                     "« Exemple » est le petit cas vérifié à la main (2 entrepôts, 5 magasins).")
            taille = TAILLES[choix_taille]
            fichier, num_pb, est_max = None, 1, False
            if taille == "perso":
                a, b = st.columns(2)
                m = a.number_input("Entrepôts", 2, 20, 4, help="Nombre d'entrepôts.")
                n = b.number_input("Magasins", 5, 400, 30, help="Nombre de magasins à livrer.")
            elif taille == "orlib":
                fichier = st.file_uploader(
                    "Fichier OR-Library (.txt)", type=["txt"],
                    help="Télécharge un fichier sur le site de l'OR-Library (affectation généralisée) : "
                         "gapa à gapd sont des problèmes de minimisation, gap1 à gap12 de maximisation.")
                num_pb = st.number_input("Numéro du problème dans le fichier", 1, 100, 1,
                                         help="Un fichier contient plusieurs problèmes. Choisis lequel résoudre.")
                est_max = st.checkbox("Problème de maximisation (gap1 à gap12)",
                                      help="À cocher pour les fichiers gap1 à gap12 : ils cherchent à maximiser un "
                                           "profit. Le programme les transforme en minimisation.")
            elif taille == "csv":
                st.caption("Source C : données réelles (Kaggle, OpenStreetMap...). Colonnes attendues : "
                           "points → id, lat, lon, demande ; entrepôts → id, nom, lat, lon, capacite (facultative).")
                f_pts = st.file_uploader("CSV des points de vente", type=["csv"])
                f_ent = st.file_uploader("CSV des entrepôts", type=["csv"])
                d1, d2 = st.columns(2)
                d1.download_button("Modèle points", MODELE_CSV_POINTS, "modele_points.csv", "text/csv")
                d2.download_button("Modèle entrepôts", MODELE_CSV_ENTREPOTS, "modele_entrepots.csv", "text/csv")
            elif taille:
                m, n = taille
            taux = st.slider("Capacité totale / demande totale", 1.05, 2.0, 1.3, 0.05,
                             help="1,3 veut dire que les entrepôts ont 30 % de place en plus que la demande totale. "
                                  "Plus on s'approche de 1, plus c'est serré et difficile.",
                             disabled=taille is None or taille == "orlib")
            graine = st.number_input("Graine aléatoire (données)", 0, 9999, 42,
                                     disabled=taille is None or taille == "orlib",
                                     help="Un nombre qui fixe les données tirées au hasard. Même graine = mêmes données. "
                                          "Change-la pour tester d'autres données.")
    with droite:
        with st.container(border=True):
            st.subheader("Les méthodes")
            lim_milp = st.number_input("🧮 Limite de temps du solveur exact (s)", 1, 600, 60,
                                       help="Si le solveur n'a pas fini avant cette durée, il s'arrête et donne sa "
                                            "meilleure solution.")
            lim_ga = st.number_input("🧬 Limite de temps de l'algorithme génétique (s)", 1, 120, 10,
                                     help="Durée maximale de l'algorithme génétique. Il s'arrête aussi s'il ne "
                                          "progresse plus.")
            with st.expander("Réglages avancés de l'algorithme génétique"):
                pop_ga = st.slider("Taille de la population", 20, 200, 60, 10,
                                   help="Nombre de solutions gardées en même temps. Plus il y en a, plus on explore, "
                                        "mais plus c'est lent.")
                graine_ga = st.number_input("Graine de l'algorithme génétique", 0, 999, 0,
                                            help="Fixe les choix au hasard. Une autre graine peut donner un autre "
                                                 "résultat.")
                nb_exec_ga = st.slider("Nombre d'exécutions de l'algorithme génétique", 1, 10, 1,
                                       help="C'est une méthode au hasard : plusieurs exécutions (graines "
                                            "consécutives) donnent la meilleure, la moyenne et l'écart-type. "
                                            "Le protocole du cahier des charges demande 10 exécutions.")
            lancer = st.button("🚀 Lancer les 3 méthodes", type="primary", width="stretch")

    if lancer:
        inst = None
        if taille == "orlib":
            if fichier is None:
                st.warning("Dépose d'abord un fichier OR-Library dans le cadre « Les données ».")
            else:
                try:
                    problemes = lire_orlib(fichier.getvalue().decode("utf-8", errors="ignore"))
                    k = int(num_pb)
                    if k > len(problemes):
                        st.error(f"Ce fichier contient {len(problemes)} problème(s) : choisis un numéro entre 1 et "
                                 f"{len(problemes)}.")
                    else:
                        nom_fichier = fichier.name.rsplit(".", 1)[0]
                        inst = construire_instance(problemes[k - 1], f"{nom_fichier}_pb{k}", maximisation=est_max)
                except ValueError as e:
                    st.error(str(e))
        elif taille == "csv":
            if f_pts is None or f_ent is None:
                st.warning("Dépose les deux fichiers CSV (points de vente et entrepôts).")
            else:
                try:
                    inst = instance_depuis_csv(f_pts.getvalue().decode("utf-8-sig", errors="ignore"),
                                               f_ent.getvalue().decode("utf-8-sig", errors="ignore"), taux,
                                               nom=f_pts.name.rsplit(".", 1)[0])
                    net = inst["nettoyage"]
                    if net["points_retires"] or net["entrepots_retires"]:
                        st.info(f"Nettoyage : {net['points_retires']} point(s) et {net['entrepots_retires']} "
                                "entrepôt(s) retirés (doublons, coordonnées ou demandes invalides).")
                except (ValueError, KeyError) as e:
                    st.error(str(e))
        elif taille is None:
            inst = petit_exemple()
        else:
            inst = generer_instance(int(m), int(n), taux, int(graine))
        if inst is not None:
            with st.spinner("Calcul en cours..."):
                st.session_state["inst"] = inst
                st.session_state["res"] = lancer_methodes(inst, int(lim_milp), int(lim_ga), int(graine_ga), int(pop_ga), int(nb_exec_ga))
                st.session_state["params_m1"] = (int(lim_milp), int(lim_ga), int(graine_ga), int(pop_ga), int(nb_exec_ga))
            st.success("Calcul terminé. Ouvre l'onglet « 2 · Comparaison » pour voir les résultats.")
    if "res" not in st.session_state:
        st.info("**Pour commencer :** choisis « Petite » dans *Taille du problème*, puis clique sur **Lancer les 3 méthodes**.")

# Les onglets 2 et 3 ont besoin d'un résultat
if "res" not in st.session_state:
    with onglet_comp:
        st.info("Aucun résultat pour l'instant. Va dans l'onglet « 1 · Paramètres » et lance les méthodes.")
    with onglet_dec:
        st.info("Aucun résultat pour l'instant. Va dans l'onglet « 1 · Paramètres » et lance les méthodes.")
    inst = res = None
else:
    inst, res = st.session_state["inst"], st.session_state["res"]

# ------------------------------- Onglet 2 : comparaison ---------------------- #
if res is not None:
    E, P = inst["entrepots"], inst["points_vente"]
    with onglet_comp:
        st.markdown(f"**Instance :** {inst['nom']} · {len(E)} entrepôts · {len(P)} magasins · demande totale "
                    f"{sum(p['demande'] for p in P):g} · capacité totale {sum(e['capacite'] for e in E):g}")
        if inst.get("source") == "OR-Library":
            st.caption("Données OR-Library : la place prise par un magasin dépend de l'entrepôt, la colonne « Demande » "
                       "montre la moyenne. Il n'y a pas de coordonnées GPS, donc pas de carte."
                       + (" Problème de maximisation transformé en minimisation : profit d'origine = n × M − coût "
                          "(colonne « Valeur d'origine »)." if inst.get("maximisation") else ""))
        df = tableau_comparaison(inst, res)
        ok = df[df["Capacités OK"] == "Oui"]
        meilleur_cout = ok["Coût total (TND)"].min() if not ok.empty else None
        gagnantes = ok[ok["Coût total (TND)"] == meilleur_cout]["Méthode"].tolist() if not ok.empty else []
        if not ok.empty:
            if len(ok) > 1 and len(gagnantes) == len(ok):
                st.success(f"Égalité : les {len(ok)} méthodes trouvent le même coût, **{fmt(meilleur_cout)} TND**. "
                           "Seule la méthode exacte (MILP) prouve que c'est le meilleur possible.")
            else:
                st.success(f"Meilleure solution : **{' et '.join(gagnantes)}**, coût {fmt(meilleur_cout)} TND.")

        cartes = st.columns(len(res), gap="medium")
        for col, (nom, r) in zip(cartes, res.items()):
            ligne = df[df["Méthode"].str.startswith(nom)].iloc[0]
            realisable = ligne["Capacités OK"] == "Oui"
            meilleur = realisable and abs(r["cout"] - (meilleur_cout or 0)) < 1e-6 and len(gagnantes) < len(ok)
            badge = ('<span class="badge">meilleur</span>' if meilleur
                     else '' if realisable else '<span class="badge no">non réalisable</span>')
            ecart = "" if pd.isna(ligne.get("Écart (%)")) else f" · écart {ligne['Écart (%)']:.2f} %"
            col.markdown(f"""<div class="carte-m {'best' if meilleur else ''}">
              <div class="nom">{ICONE_METHODE[nom]} {nom}{badge}</div>
              <div class="cout">{fmt(r['cout'])} TND</div>
              <div class="detail">{r['temps_s']:.3f} s{ecart}</div></div>""", unsafe_allow_html=True)

        st.markdown("&nbsp;")
        st.caption("Le **coût** le plus bas est le meilleur. L'**écart** dit de combien une méthode est plus chère que "
                   "la meilleure (0 = c'est la meilleure). Le **temps** est le temps de calcul. "
                   "« Capacités OK » = aucun entrepôt n'est dépassé.")
        borne = res.get(M_EXACTE, {}).get("borne_inf")
        if borne is not None:
            st.caption(f"Borne inférieure (relaxation linéaire) : {fmt(borne)} TND. Aucune solution ne peut coûter moins ; "
                       "« Écart à la borne » majore donc l'écart à l'optimum (0 % = optimum prouvé).")
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("📥 Exporter la comparaison (CSV)", df.to_csv(index=False, encoding="utf-8-sig"),
                           file_name=f"comparaison_{inst['nom']}.csv", mime="text/csv")
        g1, g2 = st.columns(2)
        noms_court = df["Méthode"].tolist()
        couleurs = [COULEUR_METHODE[next(k for k in COULEUR_METHODE if nm.startswith(k))] for nm in noms_court]
        with g1:
            f = go.Figure(go.Bar(x=df["Coût total (TND)"], y=noms_court, orientation="h", marker_color=couleurs,
                                 text=df["Coût total (TND)"], textposition="auto"))
            f.update_layout(title="Coût total (TND)", yaxis=dict(autorange="reversed"))
            st.plotly_chart(style(f, 280), width="stretch")
        with g2:
            f = go.Figure(go.Bar(x=df["Temps de réponse (s)"], y=noms_court, orientation="h", marker_color=couleurs,
                                 text=df["Temps de réponse (s)"], textposition="auto"))
            f.update_layout(title="Temps de réponse (s)", yaxis=dict(autorange="reversed"))
            st.plotly_chart(style(f, 280), width="stretch")

# ------------------------------- Onglet 3 : décision ------------------------- #
    with onglet_dec:
        st.caption("À toi de choisir : (1) choisis une affectation proposée, (2) modifie-la si tu veux, "
                   "(3) vérifie la carte et la charge des entrepôts, (4) valide.")
        choix = st.radio("1 · Affectation proposée à examiner", list(res), horizontal=True,
                         help="Chaque méthode propose une affectation. La carte et les chiffres suivent ton choix.")
        base = res[choix]["affectation"]
        labels = [etiquette(inst, j) for j in range(len(E))]
        colg, cold = st.columns([2, 3], gap="large")
        with colg:
            st.markdown("**2 · Modifier à la main (facultatif)**")
            st.caption("Clique sur une case de la colonne « Entrepôt » pour changer l'entrepôt qui livre ce magasin.")
            table_edit = pd.DataFrame({"Magasin": [p["id"] for p in P], "Demande": [p["demande"] for p in P],
                                       "Entrepôt": [labels[a] for a in base]})
            edite = st.data_editor(
                table_edit, hide_index=True, height=360, key=f"editeur_{inst['nom']}_{choix}",
                disabled=["Magasin", "Demande"],
                column_config={"Entrepôt": st.column_config.SelectboxColumn("Entrepôt", options=labels, required=True)})
        aff = [labels.index(x) for x in edite["Entrepôt"]]
        modifiee = aff != list(base)
        ind = indicateurs(inst, aff)
        dep = depassement(inst, aff)
        with cold:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Coût (TND)", fmt(ind["cout_total"]), border=True,
                      delta=f"{ind['cout_total'] - round(cout_total(inst, base), 2):+.1f} vs proposition" if modifiee else None,
                      delta_color="inverse", help="Somme des coûts de livraison de tous les magasins. Plus c'est bas, mieux c'est.")
            k2.metric("Entrepôts", ind["entrepots_utilises"], border=True,
                      help="Nombre d'entrepôts qui livrent au moins un magasin.")
            k3.metric("Remplissage", f"{ind['taux_utilisation_moyen_%']} %", border=True,
                      help="Part de la capacité totale des entrepôts qui est utilisée.")
            k4.metric("Distance", "n/d" if ind["distance_moyenne_km"] is None else f"{ind['distance_moyenne_km']} km",
                      border=True, help="Distance moyenne entre un magasin et l'entrepôt qui le livre.")
            st.markdown("**Charge et capacité par entrepôt**")
            st.caption("Barre sombre : la capacité. Barre cyan : ce que l'entrepôt livre (le % est son taux de "
                       "remplissage). Une barre rose veut dire que la capacité est dépassée.")
            st.plotly_chart(figure_charge(inst, aff), width="stretch")
        if dep:
            ch = charges(inst, aff)
            trop = [f"{labels[j]} (+{ch[j] - E[j]['capacite']})" for j in range(len(E)) if ch[j] > E[j]["capacite"]]
            st.error("Capacité dépassée : " + ", ".join(trop) + ". Cette affectation ne peut pas être validée.")
        a_carte = all(p["lat"] is not None for p in P) and all(e["lat"] is not None for e in E)
        st.markdown("**3 · Carte de l'affectation**")
        if a_carte:
            st.caption("Chaque couleur est un entrepôt. Le gros rond est l'entrepôt, les petits ronds sont ses magasins, "
                       "et chaque trait relie un magasin à l'entrepôt qui le livre.")
            st.plotly_chart(figure_carte(inst, aff), width="stretch")
        else:
            st.info("Ce jeu de données n'a pas de coordonnées GPS : la carte n'est pas disponible.")
        st.markdown("**4 · Valider.** Le choix est enregistré dans un fichier que le Module 2 lira pour planifier "
                    "les tournées.")
        if st.button("✅ Valider cette affectation et la transmettre au Module 2", type="primary", disabled=dep > 0):
            scenario, chemin, contenu = ecrire_echange(inst, aff, choix, modifiee)
            st.session_state["ech_valide"] = contenu
            st.success(f"Affectation validée. Scénario : {scenario}. Fichier d'échange écrit : {chemin} "
                       "(dans le dossier du programme). Passe à l'onglet « 4 · Tournées » pour planifier les tournées.")
            st.download_button("📥 Télécharger le fichier d'échange (Excel)", echange_vers_excel(contenu),
                               file_name=f"{scenario}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ------------------------------- Onglets 4 et 5 : Module 2 -------------------- #
def relancer_module1(facteurs):
    """Retour Module 2 -> Module 1 : relance les 3 méthodes avec des coûts c_ij corrigés par entrepôt."""
    if inst is None:
        st.warning("Lance d'abord le Module 1 (onglet 1) pour pouvoir le relancer.")
        return
    nouveau = copy.deepcopy(inst)
    for i in range(len(nouveau["cout"])):
        for j, e in enumerate(nouveau["entrepots"]):
            nouveau["cout"][i][j] *= facteurs.get(e["id"], 1.0)
    nouveau["nom"] = inst["nom"].replace("_corrige", "") + "_corrige"
    p = st.session_state.get("params_m1", (60, 10, 0, 60, 1))
    st.session_state["inst"] = nouveau
    st.session_state["res"] = lancer_methodes(nouveau, *p)


with onglet_tour:
    ui_module2.afficher_tournees()
with onglet_plan:
    ui_module2.afficher_plan(relancer_module1)

# ------------------------------- Onglet aide --------------------------------- #
with onglet_aide:
    st.markdown("""
### Le problème
Une enseigne a des entrepôts et des magasins. Chaque magasin doit être livré par **un seul entrepôt**.
On cherche l'affectation qui coûte le moins cher, sans qu'un entrepôt dépasse sa capacité.

### Comment faire, en 4 étapes
1. Onglet **Paramètres** : choisis la taille du problème (commence par « Petite »).
2. Clique sur **Lancer les 3 méthodes**. Le calcul prend quelques secondes.
3. Onglet **Comparaison** : la meilleure méthode a le coût le plus bas.
4. Onglet **Décision** : choisis une affectation, modifie-la si tu veux, puis valide.
Cette affectation validée sera utilisée par le Module 2 (les tournées de livraison).
5. Onglet **Tournées** : calcule les tournées de chaque entrepôt (3 méthodes), clique sur un point du front de Pareto
   pour choisir ton compromis distance / temps.
6. Onglet **Plan final** : totaux du réseau, comparaison de scénarios, export Excel ou CSV.
   Si tu modifies l'affectation et valides à nouveau, seuls les entrepôts concernés sont recalculés.

### Lexique
- **Demande** : la quantité de marchandise qu'un magasin commande.
- **Capacité** : la quantité maximale qu'un entrepôt peut livrer.
- **Coût d'affectation** : ce que coûte la livraison d'un magasin par un entrepôt
  (demande × distance × 0,05 TND par unité et par km). TND = dinar tunisien.
- **Affectation** : la liste « quel entrepôt livre quel magasin ».
- **Exacte (MILP)** 🧮 : un solveur cherche la meilleure solution possible et le prouve.
- **Heuristique (regret + RL)** ⚡ : une règle simple et très rapide, sans garantie.
  RL = recherche locale (on essaie des petits changements pour améliorer).
- **Algorithme génétique** 🧬 : on garde une population de solutions, on croise les meilleures, on les mute un peu,
  et on recommence. Si un croisement dépasse une capacité, on répare la solution.
- **Écart (%)** : de combien une méthode est plus chère que la meilleure. 0 % = c'est la meilleure.
- **Temps de réponse** : le temps de calcul, en secondes.
- **Entrepôts utilisés** : le nombre d'entrepôts qui livrent au moins un magasin.
- **Utilisation moyenne** : la part de la capacité totale réellement utilisée.
- **Tournée** : le circuit d'un camion qui part de l'entrepôt, visite chaque magasin une fois et revient.
- **Distance / temps** : deux objectifs qui s'opposent un peu (le chemin le plus court n'est pas toujours le plus
  rapide, à cause de la congestion).
- **Front de Pareto** : les solutions qu'on ne peut pas améliorer sur la distance sans perdre sur le temps (et inversement).
  Le décideur choisit un point du front.
- **Somme pondérée** : on mélange distance et temps avec un poids λ et on fait varier λ de 0 à 1.
- **NSGA-II** : algorithme génétique spécialisé dans les fronts de Pareto.
- **ε-contrainte / recherche locale de Pareto** : méthode exacte (petites tournées) ou recherche de proche en proche
  (toutes tailles).
- **Hypervolume** : surface dominée par un front ; plus elle est grande, meilleur est le front.
- **Borne inférieure** : valeur qu'aucune solution ne peut battre ; sert à mesurer l'écart à l'optimum.
- **Graine aléatoire** : un nombre qui fixe les choix tirés au hasard. Même graine = mêmes résultats.
""")
