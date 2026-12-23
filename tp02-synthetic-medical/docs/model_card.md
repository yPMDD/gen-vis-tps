# Fiche des modèles · DermaMNIST synthétique

## Usage prévu

Le CVAE et le GAN conditionnel génèrent des exemples RGB de 64 × 64 pour sept catégories de DermaMNIST. Le TP étudie l’effet de l’augmentation synthétique sur un classifieur et sur la performance de la classe rare. La démonstration affiche la classe demandée et marque chaque export comme synthétique. Les sorties sont destinées à l’expérimentation pédagogique et leur usage clinique est exclu.

## Données et comparaison

Le projet conserve les divisions officielles de DermaMNIST. Les générateurs et les classifieurs apprennent à partir de leurs ensembles d’entraînement respectifs, et l’évaluation des classifieurs utilise des images réelles. La [fiche des données](../data/dataset_card.md) décrit les étiquettes, les effectifs, la provenance et les conditions de réutilisation. Les paramètres et les graines figurent dans `configs/` et dans les journaux d’exécution.

## Évaluation et limites

- Le [tableau des classifieurs](../results/classifier_metrics.csv) compare des ensembles réels, rééchantillonnés, augmentés et synthétiques. Les métriques de la classe rare complètent les moyennes globales.
- L’[audit de copie](../results/copy_audit/summary.csv) compare les sorties aux images réelles d’entraînement. Sa couverture est limitée aux représentations et aux échantillons décrits dans le rapport.
- La résolution, le déséquilibre entre les classes et les données d’origine affectent les résultats. Les images peuvent contenir des structures artificielles et la classe demandée reste une condition de génération.
- Le classifieur, les observations sur les performances et les résultats TSTR sont propres à cette expérience DermaMNIST.

## Reproduction

Voir le [README du TP](../README.md), les notebooks numérotés et le [rapport](../report/rapport_tp02.pdf). Les mesures de temps et de mémoire sont associées à l’exécution locale enregistrée. L’exécution hébergée reste à vérifier.
