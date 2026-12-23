# Soutenance TP2 · 10 minutes

| Temps | Contenu | Support |
| --- | --- | --- |
| 0:00–1:00 | Présenter la question de recherche et la modalité dermoscopique. | Exemples générés portant la mention « synthétique ». |
| 1:00–2:30 | Expliquer les partitions officielles et le choix de la classe rare depuis l’entraînement. | Table de répartition par classe. |
| 2:30–4:00 | Présenter le CVAE et le GAN, ainsi que le rôle de l’étiquette. | Grille de générations et étape de génération dans le notebook. |
| 4:00–6:15 | Comparer les six bras, dont le rééchantillonnage réel et les deux variantes TSTR. | Tableau des métriques et courbes précision-rappel de la classe rare. |
| 6:15–7:45 | Montrer comment l’audit détecte les doublons exacts et examine les voisins proches. | Grille de couples généré-réel et résumé de l’audit. |
| 7:45–9:00 | Choisir la classe rare puis comparer les deux générateurs à graine fixe. | Application locale et vidéo de secours. |
| 9:00–10:00 | Conclure à partir des résultats mesurés et préciser les limites de généralisation. | Résumé du rapport et consignes de reproduction. |

## Questions à préparer

- Pourquoi mesurer la classe rare séparément ? La seule exactitude globale donne plus de poids aux classes fréquentes.
- Pourquoi le rééchantillonnage réel sert-il de témoin ? Il aide à distinguer l’effet du nombre d’exemples de l’effet de la génération.
- Que vérifie le scénario TSTR ? Il mesure la capacité d’un classifieur entraîné sur des images synthétiques à se transférer vers des images réelles.
- Que conclure à partir de voisins proches ? Une grande proximité mérite une inspection visuelle. Le résultat dépend de la représentation et du périmètre de recherche.
