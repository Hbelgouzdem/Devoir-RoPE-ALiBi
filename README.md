# Le laboratoire des positions — RoPE et ALiBi

Ce devoir explore une question simple : **comment un Transformer tient-il compte de l’ordre des mots ?** « Le chien mord le facteur » et « Le facteur mord le chien » contiennent les mêmes mots, mais le sujet et l’objet changent de rôle.

## Télécharger ou ouvrir le notebook

- **[Télécharger le notebook .ipynb seul](https://raw.githubusercontent.com/Hbelgouzdem/Devoir-RoPE-ALiBi/main/Devoir_RoPE_ALiBi_Animations.ipynb)**.
- [Ouvrir le notebook sur GitHub](Devoir_RoPE_ALiBi_Animations.ipynb) ou [l’exécuter dans Google Colab](https://colab.research.google.com/github/Hbelgouzdem/Devoir-RoPE-ALiBi/blob/main/Devoir_RoPE_ALiBi_Animations.ipynb).
- [Télécharger le ZIP complet](https://github.com/Hbelgouzdem/Devoir-RoPE-ALiBi/raw/refs/heads/main/Livrables_RoPE_ALiBi/Livrables_RoPE_ALiBi.zip).

## Les quatre méthodes

| Méthode | Où intervient la position ? |
|---|---|
| Embeddings appris | Un vecteur appris pour chaque position est ajouté au vecteur du token. |
| Encodage sinusoïdal | Un vecteur calculé avec des sinus et des cosinus est ajouté au vecteur du token. |
| RoPE | Les requêtes et les clés tournent par paires de coordonnées. Leur produit scalaire dépend de l’écart entre les positions. |
| ALiBi | Chaque tête ajoute aux scores d’attention une pénalité proportionnelle à la distance. |

## Les deux expériences

**RoPE — Translation de +5 positions.** Les deux plans tournent à des vitesses différentes. Quand on décale les deux tokens de +5, chaque plan ajoute le même angle aux deux vecteurs. Leur écart d’angle et leur produit scalaire sont conservés. Dans l’exemple, l’écart numérique mesuré vaut environ **3,33 × 10⁻¹⁶**. [Vidéo RoPE — 34 s](Livrables_RoPE_ALiBi/RoPE_Animation.mp4)

**ALiBi — Radiographie de l’attention.** Avec « Le chat noir dort sur le canapé », l’animation construit la matrice QKᵀ, normalise les scores, ajoute le biais, masque les positions futures puis applique le softmax. Pour la requête « canapé », le poids de la clé « Le » passe de **12,8 %** sans biais à **7,2 %** avec la première pente et **0,8 %** avec la seconde. Les deux têtes utilisent les mêmes vecteurs pour isoler l’effet de la pente. La vidéo se termine par une comparaison des quatre méthodes. [Vidéo ALiBi — 50 s](Livrables_RoPE_ALiBi/ALiBi_Animation.mp4)

Les exemples utilisent des vecteurs synthétiques pour vérifier les propriétés du calcul. Évaluer la qualité sur de longues séquences demanderait de tester un modèle entraîné sur des textes.

## Reproduire les résultats

Dans Colab, lancer **Exécution → Tout exécuter**. Le notebook prépare Manim, exécute les tests, affiche les graphiques et les vidéos, puis exporte le ZIP. La cellule de paramètres permet de modifier les positions, le décalage, les fréquences et les pentes. Sélectionner la qualité **aperçu** pour accélérer le rendu.

Sous Jupyter local, utiliser un noyau avec Manim Community, NumPy et Matplotlib. Les deux scripts sont aussi directement exécutables avec Manim. [Script RoPE](Livrables_RoPE_ALiBi/RoPE_Animation.py) · [Script ALiBi](Livrables_RoPE_ALiBi/ALiBi_Animation.py)

Les **sept tests NumPy** ont été exécutés sous Jupyter local. Les deux vidéos en 720p totalisent **1 min 24 s**.

## Références

- Vaswani et al. — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Su et al. — [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Press, Smith et Lewis — [Train Short, Test Long](https://arxiv.org/abs/2108.12409)
- [Documentation de Manim Community](https://docs.manim.community/en/stable/)
