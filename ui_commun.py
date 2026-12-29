"""Éléments d'affichage communs aux deux modules (thème sombre)."""

import math

PALETTE = ["#22D3EE", "#F59E0B", "#A78BFA", "#34D399", "#FB7185", "#60A5FA", "#FBBF24", "#F472B6",
           "#2DD4BF", "#C084FC"]
COULEUR_M2 = ["#22D3EE", "#F59E0B", "#A78BFA"]          # une couleur par méthode du Module 2
SYMBOLE_M2 = ["circle", "diamond", "square"]


def style(fig, hauteur):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=hauteur, margin=dict(l=0, r=0, t=30, b=0), font=dict(color="#E6EAF2"))
    return fig


def fmt(x, nd=1):
    return f"{x:,.{nd}f}".replace(",", " ")


def centre_zoom(lats, lons):
    ecart_lat = max((max(lats) - min(lats)) * 1.4, 0.2)
    ecart_lon = max((max(lons) - min(lons)) * 1.4, 0.2)
    zoom = max(4, min(11, min(math.log2(700 * 360 / (512 * ecart_lon)),
                              math.log2(520 * 360 / (512 * 1.22 * ecart_lat)))))
    return dict(lat=(max(lats) + min(lats)) / 2, lon=(max(lons) + min(lons)) / 2), zoom
