# -*- coding: utf-8 -*-

from manim import *
import numpy as np
from manimpango import list_fonts

FOND = "#081322"
PANNEAU = "#101E32"
TRAIT = "#293C55"
CLAIR = "#F2F6FF"
GRIS = "#A6B7CE"
CYAN = "#5DE5F6"
ORANGE = "#FFAF6E"
VIOLET = "#BDB0FF"
VERT = "#68E3AD"
ROUGE = "#F48698"
POLICE = next((p for p in ('DejaVu Sans', 'Arial') if p in list_fonts()), 'Sans')


def texte(message, taille, x=0, y=0, couleur=CLAIR, gras=False, largeur=13):
    objet = Text(message, font=POLICE, font_size=taille, color=couleur,
                 weight=BOLD if gras else NORMAL)
    if objet.width > largeur:
        objet.scale_to_fit_width(largeur)
    return objet.move_to([x, y, 0])


def entete(scene, rubrique, titre, sous_titre):
    scene.camera.background_color = FOND
    haut = VGroup(
        texte(rubrique, 20, y=3.58, couleur=VIOLET, gras=True),
        texte(titre, 46, y=2.98, gras=True),
        texte(sous_titre, 23, y=2.40, couleur=GRIS),
        Line([-6.55, 2.08, 0], [6.55, 2.08, 0], color=TRAIT, stroke_width=2),
    )
    scene.play(FadeIn(haut, shift=UP * .12), run_time=.8)


def carte(x, y, largeur, hauteur):
    return RoundedRectangle(width=largeur, height=hauteur, corner_radius=.16,
                            color=TRAIT, stroke_width=1.4,
                            fill_color=PANNEAU, fill_opacity=1).move_to([x, y, 0])


GRAINE = 2026
TOKENS = ('Le', 'chat', 'noir', 'dort', 'sur', 'le', 'canapé')
PENTES = (0.16, 0.65)

def softmax(logits):
    """Normalise chaque ligne. Au moins une case doit être autorisée."""
    maximum = np.max(logits, axis=-1, keepdims=True)
    poids = np.exp(logits - maximum)
    return poids / poids.sum(axis=-1, keepdims=True)

def attention_alibi(Q, K, pente):
    """Scores, biais, masque et poids d’une tête d’auto-attention causale."""
    produit = Q @ K.T
    scores = produit / np.sqrt(Q.shape[-1])
    positions = np.arange(len(Q))
    distances = positions[:, None] - positions[None, :]
    futur = distances < 0
    biais = -pente * np.maximum(distances, 0)
    logits = np.where(futur, -np.inf, scores + biais)
    return produit, scores, biais, logits, softmax(logits), futur

def experience_alibi(pente):
    rng = np.random.default_rng(GRAINE)
    Q = rng.normal(0, .58, (len(TOKENS), 4))
    K = rng.normal(0, .58, (len(TOKENS), 4))
    return attention_alibi(Q, K, pente)


class PositionalEncodingComparison(Scene):
    def construct(self):
        entete(self, "LABORATOIRE DES POSITIONS  /  COMPARAISON",
               "Où agit la position ?", "Deux méthodes agissent à l’entrée. Les deux autres agissent dans l’attention.")
        centres = [-4.95, -1.65, 1.65, 4.95]
        noms = ["Appris", "Sinus / cosinus", "RoPE", "ALiBi"]
        zones = ["À l’entrée", "À l’entrée", "Sur Q et K", "Sur les scores"]
        formules = ["x + P[pos]", "x + PE(pos)", "R(mθ)q   et   R(nθ)k", "score − m × distance"]
        cartes = VGroup()
        for x, nom, zone, formule in zip(centres, noms, zones, formules):
            cartes.add(VGroup(carte(x, -.30, 3.12, 3.95),
                              texte(nom, 26, x, 1.25, gras=True, largeur=2.78),
                              texte(zone, 18, x, .74, VIOLET),
                              texte(formule, 20, x, -1.76, CLAIR, largeur=2.77)))
        self.play(FadeIn(cartes, shift=UP*.1))
        x = centres[0]
        table = VGroup(*(RoundedRectangle(width=.54, height=.32, corner_radius=.05,
                                         color=TRAIT, fill_color=FOND, fill_opacity=1)
                         .move_to([x-.82, .13-i*.42, 0]) for i in range(3)))
        jeton = texte("x", 27, x+.55, -.40, CYAN, gras=True)
        vecteur = table[1].copy().set_fill(VIOLET, opacity=.85).set_stroke(VIOLET)
        self.play(FadeIn(table), FadeIn(jeton))
        self.add(vecteur)
        self.play(vecteur.animate.move_to([x+.55, -.95, 0]), run_time=1)
        x = centres[1]
        t = np.linspace(-1.12, 1.12, 70)
        sinus = VMobject(color=VIOLET, stroke_width=3)
        sinus.set_points_as_corners(np.column_stack((x+t, -.42+.32*np.sin(5*t), t*0)))
        cosinus = VMobject(color=CYAN, stroke_width=2.5)
        cosinus.set_points_as_corners(np.column_stack((x+t, -.42+.32*np.cos(5*t), t*0)))
        aiguille = Line([x+.38, -.97, 0], [x+.38, .15, 0], color=GRIS, stroke_width=2)
        self.play(Create(sinus), Create(cosinus), run_time=1)
        self.play(Create(aiguille), run_time=.5)
        x = centres[2]
        o = np.array([x, -.47, 0])
        q = Arrow(o, o + RIGHT*.9, buff=0, color=CYAN)
        k = Arrow(o, o + UP*.65 + RIGHT*.25, buff=0, color=ORANGE)
        self.play(GrowArrow(q), GrowArrow(k), run_time=.7)
        self.play(Rotate(q, angle=1.05, about_point=o), Rotate(k, angle=.25, about_point=o), run_time=1.2)
        x = centres[3]
        barres = VGroup(*(Rectangle(width=.36, height=.82, color=CYAN, fill_opacity=.80,
                                   stroke_width=0).move_to([x+(i-1)*.59, -.60, 0])
                          for i in range(3)))
        self.play(FadeIn(barres), run_time=.65)
        self.play(*(barres[i].animate.stretch(1-.31*i, 1, about_edge=DOWN).set_color(ROUGE)
                    for i in (1, 2)), run_time=1.1)
        self.wait(3)



PAS = .49
NB = len(TOKENS)


def grille(x, y, titre, couleur):
    titres = VGroup(texte(titre, 23, x, y + 2.25, couleur, gras=True))
    cases = []
    for i in range(NB):
        p = (i - 3) * PAS
        titres.add(texte(str(i), 17, x + p, y + 1.94, GRIS))
        titres.add(texte(str(i), 17, x - 1.94, y - p, GRIS))
        ligne = VGroup()
        for j in range(NB):
            case = Square(side_length=PAS-.018, stroke_color=TRAIT, stroke_width=1.2,
                          fill_color=PANNEAU, fill_opacity=1)
            case.move_to([x+(j-3)*PAS, y-p, 0])
            ligne.add(case)
        cases.append(ligne)
    return titres, VGroup(*cases)


def valeurs(cases, matrice, teinte, mode="score", echelle=1.0):
    lignes = VGroup()
    for i, ligne in enumerate(cases):
        cellules = VGroup()
        for j, case in enumerate(ligne):
            valeur = matrice[i, j]
            x, y, _ = case.get_center()
            if not np.isfinite(valeur):
                fond = PANNEAU
                chaine = "−∞" if mode == "masque" else "×"
                couleur = GRIS
            else:
                intensite = min(abs(valeur)/echelle, 1)
                fond = interpolate_color(ManimColor(PANNEAU), ManimColor(teinte),
                                         (.08 + .72*intensite) if mode == "poids"
                                         else (.10 + .28*intensite))
                chaine = f"{100*valeur:.0f}%" if mode == "poids" else f"{valeur:.2f}"
                couleur = FOND if mode == "poids" and intensite > .61 else CLAIR
            remplissage = case.copy().set_fill(fond, opacity=1)
            cellules.add(VGroup(remplissage, texte(chaine, 14, x, y, couleur, largeur=PAS-.06)))
        lignes.add(cellules)
    return lignes


class ALiBiAttention(Scene):
    def construct(self):
        entete(self, "LABORATOIRE DES POSITIONS  /  ATTENTION",
               "Radiographie de l’attention", "Même contenu pour les deux têtes. Seule la pente change.")
        tokens = VGroup(*(texte(f"{i}  {mot}", 23, (i-3)*1.77, 1.68, VIOLET,
                                largeur=1.63) for i, mot in enumerate(TOKENS)))
        self.play(LaggedStart(*(FadeIn(t, shift=UP*.1) for t in tokens), lag_ratio=.13))
        produit, scores, biais_a, logits_a, poids_a, futur = experience_alibi(PENTES[0])
        _, _, biais_b, _, poids_b, _ = experience_alibi(PENTES[1])
        base = softmax(np.where(futur, -np.inf, scores))
        y = -1.0
        x1, x2, x3 = -4.55, 0, 4.55
        tit1, g1 = grille(x1, y, "Produits QK^T", CYAN)
        tit2, g2 = grille(x2, y, f"Biais  •  m = {PENTES[0]:g}", ROUGE)
        tit3, g3 = grille(x3, y, "Score + biais", VIOLET)
        pied = texte("Ligne i = requête   •   colonne j = clé   •   chaque case est un produit scalaire",
                     21, y=-3.53, couleur=GRIS)
        self.play(FadeIn(VGroup(tit1, g1, pied)))
        v1 = valeurs(g1, produit, CYAN, echelle=max(1, np.abs(produit).max()))
        self.play(LaggedStart(*(FadeIn(cellule, scale=.82) for ligne in v1 for cellule in ligne),
                              lag_ratio=.32), run_time=5.2)
        self.wait(2)
        echelle = max(1, np.abs(scores).max(), np.abs(logits_a[~futur]).max())
        s1 = valeurs(g1, scores, CYAN, echelle=echelle)
        self.play(Transform(v1, s1),
                  Transform(tit1[0], texte("Score QK^T / √d", 23, x1, y+2.25, CYAN, gras=True)),
                  Transform(pied, texte("On divise par √d, avec d = 4 dimensions par clé.", 22, y=-3.53)))
        self.wait(2)
        v2 = valeurs(g2, np.where(futur, np.nan, biais_a), ROUGE,
                     echelle=max(1, np.abs(biais_a).max()))
        self.play(FadeIn(VGroup(tit2, g2)),
                  Transform(pied, texte("Passé et présent  •  biais = −m(i − j)   |   ×  futur",
                                        22, y=-3.53)))
        self.play(LaggedStart(*(FadeIn(ligne) for ligne in v2), lag_ratio=.16), run_time=2)
        self.wait(2)
        sommes = valeurs(g3, np.where(futur, np.nan, scores + biais_a), VIOLET, echelle=echelle)
        masques = valeurs(g3, logits_a, VIOLET, "masque", echelle)
        self.play(FadeIn(VGroup(tit3, g3)),
                  Transform(pied, texte("On additionne les cases autorisées (j ≤ i).", 22, y=-3.53)))
        self.play(LaggedStart(*(FadeIn(cellules) for cellules in sommes), lag_ratio=.24), run_time=2)
        self.play(Transform(sommes, masques),
                  Transform(pied, texte("Masque causal  •  les scores du futur deviennent −∞.",
                                        22, y=-3.53)), run_time=1.5)
        self.wait(2)
        self.play(Transform(sommes, valeurs(g3, poids_a, CYAN, "poids")),
                  Transform(tit3[0], texte("Poids  •  softmax", 23, x3, y+2.25, CYAN, gras=True)),
                  Transform(pied, texte("Chaque ligne répartit 100 % entre les clés autorisées.", 22, y=-3.53)),
                  run_time=2.2)
        self.wait(2.5)

        labels = ["Sans biais", f"Tête A  •  m = {PENTES[0]:g}", f"Tête B  •  m = {PENTES[1]:g}"]
        donnees = [base, poids_a, poids_b]
        for t, x, label in zip((tit1, tit2, tit3), (x1, x2, x3), labels):
            t.generate_target()
            t.target[0].become(texte(label, 23, x, y+2.25, CYAN, gras=True))
        # On conserve une même échelle de couleur de 0 à 100 %.
        self.play(*(MoveToTarget(t) for t in (tit1, tit2, tit3)),
                  *(Transform(v, valeurs(g, p, CYAN, "poids"))
                    for v, g, p in zip((v1, v2, sommes), (g1, g2, g3), donnees)),
                  Transform(pied, texte("Même échelle  •  une case plus claire a un poids plus élevé.",
                                        22, y=-3.53)), run_time=2)
        cadres = VGroup(*(SurroundingRectangle(g[-1][0], buff=.025, color=VERT, stroke_width=2.6)
                          for g in (g1, g2, g3)))
        valeurs_lointaines = "    →    ".join(f"{100*p[-1,0]:.1f} %" for p in donnees)
        self.play(Create(cadres), Transform(pied, texte(
            f"canapé → Le (distance 6)   •   {valeurs_lointaines}", 23, y=-3.53, couleur=VERT)))
        self.wait(4)
        self.play(*(FadeOut(objet) for objet in list(self.mobjects)), run_time=.8)
        PositionalEncodingComparison.construct(self)

