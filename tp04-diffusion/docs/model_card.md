# Fiche du modèle · Diffusion conditionnelle Fashion-MNIST

Le U-Net apprend à estimer le bruit sur des images Fashion-MNIST de 28 × 28 pixels pour quatre classes. Un checkpoint commun permet de comparer l’échantillonnage DDPM à 100 pas et DDIM à 10, 25, 50 ou 100 pas. Le guidage est évalué à 1 et 2 à partir de la même condition de classe.

## Données et évaluation

L’entraînement conserve uniquement les classes T-shirt / haut, pantalon, sac et bottine. Les détails de sélection et de séparation figurent dans la [fiche des données](../data/dataset_card.md). Un classifieur entraîné avec les données réelles mesure la cohérence de classe et fournit les caractéristiques de fidélité et de diversité. Les scores comparent les réglages dans la représentation de ce classifieur.

## Utilisation et limites

- Les images produites sont des exemples synthétiques Fashion-MNIST en niveaux de gris. Le modèle n’accepte pas de texte libre ni de nouvelles classes.
- Le guidage peut augmenter la cohérence avec la classe et modifier la variété des formes.
- La durée d’une génération dépend du matériel, du nombre de pas, du guidage et de la taille des lots.
- Les réglages, graines et mesures sont consignés dans les résultats. Une même graine fixe le bruit initial. DDPM utilise également du bruit dans ses transitions.
