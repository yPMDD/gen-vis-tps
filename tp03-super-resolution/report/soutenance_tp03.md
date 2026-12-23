# Soutenance TP3 · 10 minutes

| Temps | Contenu | Support |
| --- | --- | --- |
| 0:00–1:00 | Présenter le problème de super-résolution et l’ambiguïté des détails perdus. | Une paire basse et haute résolution. |
| 1:00–2:30 | Expliquer le sous-ensemble DIV2K, les patchs et la séparation de Set5 et Set14. | Schéma de fabrication d’une paire et fiche des données. |
| 2:30–4:15 | Décrire le bicubique, le CNN, le GAN et la diffusion conditionnelle. | Un résultat de chaque méthode pour la même entrée. |
| 4:15–6:30 | Comparer PSNR, SSIM, LPIPS, vitesse et mémoire en ×2 et ×4. | Tableaux de résultats et profils de calcul. |
| 6:30–8:00 | Analyser deux cas de détails apparents et les comparer à la vraie référence. | Catalogue de structures et fenêtres de zoom. |
| 8:00–9:15 | Charger la mire et montrer le facteur, le choix de méthode et le zoom synchronisé. | Démonstration locale ou vidéo. |
| 9:15–10:00 | Résumer les compromis et les limites du protocole. | Synthèse du rapport et chemin de reproduction. |

## Questions à préparer

- Que mesurent PSNR, SSIM et LPIPS et dans quel sens comparer leurs valeurs ?
- Comment une sortie peut-elle donner une impression de netteté tout en divergeant de la référence ?
- Quelle partie du coût est propre à l’échantillonnage itératif de la diffusion ?
- Quelles dégradations hors bicubique faudrait-il étudier ensuite ?
