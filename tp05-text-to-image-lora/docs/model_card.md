# Fiche du modèle · Adaptation LoRA texte-image

Le TP adapte une base compacte de diffusion texte-image à un domaine limité de portes marocaines sculptées. L’adaptation est évaluée à deux rangs et deux étapes d’apprentissage par rang. Les générations comparées partagent une description, une graine et les paramètres de la diffusion. Le [README](../README.md) identifie la base effectivement utilisée, la révision et les commandes de reproduction.

## Données et évaluation

Le [manifeste des données](../data/manifest.csv) fournit la provenance et les licences des photographies ainsi que leurs légendes. Un sous-ensemble est tenu à l’écart de l’apprentissage. L’évaluation compare les générations à des invites et des distracteurs, puis consulte leurs voisins dans les deux partitions. Les grilles permettent d’examiner les détails à côté des scores numériques.

## Portée

- Les sorties sont des images synthétiques. Le système peut produire des ornements ou des détails d’architecture absents des photos étudiées.
- Les scores CLIP donnent une approximation de l’alignement texte-image. Ils ne mesurent pas séparément chaque attribut demandé.
- La similitude à un voisin peut refléter le cadrage, le matériau ou les motifs récurrents. L’inspection de paires et la recherche de copies complètent le score d’embedding.
- Le réglage d’intensité LoRA change la contribution de l’adaptation au moment de la génération. La comparaison conserve les autres paramètres.
