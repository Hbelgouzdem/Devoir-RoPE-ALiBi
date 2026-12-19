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


M = 2
N = 4
DECALAGE = 5
FREQUENCES = (1.0, 0.18)
Q_DEMO = np.array([1.35, 0.15, 1.35, 0.15])
K_DEMO = np.array([0.85, 0.95, 0.85, 0.95])

def rotation_rope(vecteur, position, frequences):
    """Applique une rotation à chaque paire de coordonnées adjacentes."""
    v = np.asarray(vecteur, dtype=float)
    theta = np.asarray(frequences, dtype=float)
    if theta.ndim != 1 or v.shape[-1] != 2 * len(theta):
        raise ValueError("Il faut une fréquence par paire de coordonnées.")
    z = v[..., 0::2] + 1j * v[..., 1::2]
    tournes = z * np.exp(1j * np.asarray(position)[..., None] * theta)
    sortie = np.empty_like(v)
    sortie[..., 0::2] = tournes.real
    sortie[..., 1::2] = tournes.imag
    return sortie


def fleche(origine, bout, couleur):
    return Arrow(origine, bout, buff=0, color=couleur, stroke_width=5,
                 max_tip_length_to_length_ratio=.19)


def panneau_rope(x, titre, theta, position_q, position_k):
    panneau = carte(x, -.22, 5.95, 4.15)
    plan = NumberPlane(x_range=[-2, 2, 1], y_range=[-2, 2, 1],
                       x_length=2.8, y_length=2.8,
                       axis_config={"color": GRIS, "stroke_opacity": .60,
                                    "stroke_width": 1.4},
                       background_line_style={"stroke_color": TRAIT, "stroke_width": 1})
    plan.move_to([x, -.26, 0])
    origine = plan.c2p(0, 0)
    cercle = Circle(radius=.97, color=TRAIT, stroke_width=1.5).move_to(origine)
    q = always_redraw(lambda: fleche(
        origine, plan.c2p(*rotation_rope(Q_DEMO[:2], position_q.get_value(), [theta])), CYAN))
    k = always_redraw(lambda: fleche(
        origine, plan.c2p(*rotation_rope(K_DEMO[:2], position_k.get_value(), [theta])), ORANGE))

    def ecart():
        a = np.arctan2(Q_DEMO[1], Q_DEMO[0]) + position_q.get_value() * theta
        b = np.arctan2(K_DEMO[1], K_DEMO[0]) + position_k.get_value() * theta
        delta = (b - a + np.pi) % (2 * np.pi) - np.pi
        arc = Arc(radius=.39, start_angle=a, angle=delta, arc_center=origine,
                  color=VERT, stroke_width=3)
        return arc

    cadre = VGroup(panneau, plan, cercle, texte(titre, 23, x, 1.52, gras=True),
                   texte(f"θ = {theta:g} rad / position", 19, x, -1.92, VIOLET))
    return cadre, q, k, always_redraw(ecart)


class RoPERotation(Scene):
    def construct(self):
        entete(self, "LABORATOIRE DES POSITIONS  /  ROTATION",
               "RoPE et la translation", "Une position donne un angle. Un déplacement commun conserve l’écart.")
        m, n, decalage = M, N, DECALAGE
        pos_q, pos_k = ValueTracker(0), ValueTracker(0)
        gauche, q1, k1, arc1 = panneau_rope(-3.12, "Dimensions 0 et 1", FREQUENCES[0], pos_q, pos_k)
        droite, q2, k2, arc2 = panneau_rope(3.12, "Dimensions 2 et 3", FREQUENCES[1], pos_q, pos_k)
        legende = VGroup(texte("q  •  requête", 21, -4.6, -2.60, CYAN),
                         texte("arc  •  angle entre les vecteurs", 20, 0, -2.60, VERT),
                         texte("k  •  clé", 21, 4.6, -2.60, ORANGE))
        pied = texte("Au départ, q est à la position 0 dans les deux plans.", 25, y=-3.25)
        self.play(FadeIn(gauche), FadeIn(droite), FadeIn(legende), FadeIn(pied))
        self.play(GrowArrow(q1), GrowArrow(q2))
        self.wait(1.5)
        self.play(Transform(pied, texte(f"On place q en m = {m}  •  angle = mθ", 25, y=-3.25)))
        self.play(pos_q.animate.set_value(m), run_time=2.8)
        self.wait(1.5)
        self.play(GrowArrow(k1), GrowArrow(k2),
                  Transform(pied, texte(f"On place k en n = {n}  •  angle = nθ", 25, y=-3.25)))
        self.play(pos_k.animate.set_value(n), run_time=2.8)
        self.play(FadeIn(arc1), FadeIn(arc2))
        self.wait(2)
        avant = float(rotation_rope(Q_DEMO, m, FREQUENCES) @ rotation_rope(K_DEMO, n, FREQUENCES))
        apres = float(rotation_rope(Q_DEMO, m + decalage, FREQUENCES)
                      @ rotation_rope(K_DEMO, n + decalage, FREQUENCES))
        etiquette = texte(f"m = {m}    n = {n}    |    q̃ · k̃ = {avant:+.5f}", 25, y=-3.25, couleur=VERT)
        self.play(Transform(pied, etiquette))
        self.wait(2.5)
        etape = texte(f"Translation de {decalage:+d}   |   n − m = {n-m}   |   q̃ · k̃ = {avant:+.5f}",
                      25, y=-3.25, couleur=VERT)
        self.play(Transform(pied, etape))
        self.play(pos_q.animate.set_value(m+decalage), pos_k.animate.set_value(n+decalage),
                  run_time=4, rate_func=smooth)
        verdict = "invariant" if np.isclose(avant, apres, atol=1e-12, rtol=0) else "écart détecté"
        self.play(Transform(pied, texte(
            f"m = {m+decalage}    n = {n+decalage}    |    q̃ · k̃ = {apres:+.5f}  •  {verdict}",
            25, y=-3.25, couleur=VERT)))
        self.wait(3)
        formule = f"R((m{decalage:+d})θ)q · R((n{decalage:+d})θ)k = R(mθ)q · R(nθ)k"
        bilan = VGroup(texte(formule, 34, y=.85, couleur=VERT, gras=True),
                       texte("Dans chaque plan, le déplacement ajoute le même angle aux deux vecteurs.",
                             24, y=-.13),
                       texte(f"Écart absolu mesuré sur le produit scalaire en 4D  •  {abs(apres-avant):.1e}",
                             22, y=-1.05, couleur=GRIS))
        self.play(FadeOut(VGroup(gauche, droite, q1, q2, k1, k2, arc1, arc2, legende, pied)),
                  FadeIn(bilan, shift=UP*.12))
        self.wait(4)

