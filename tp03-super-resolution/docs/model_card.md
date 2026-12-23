# Fiche des modèles · Super-résolution à faible coût

## Usage prévu

Le TP compare une interpolation bicubique, un CNN supervisé, un GAN et un modèle conditionnel de diffusion légère. Chaque méthode traite une entrée RGB et produit une image agrandie d’un facteur ×2 ou ×4. Les sorties servent à une comparaison pédagogique de la fidélité, du coût et des détails introduits.

## Données et portée

Les modèles utilisent le sous-ensemble DIV2K défini par le manifeste et la fiche des données. Les paires basses et hautes résolutions sont construites par réduction bicubique. Les jeux Set5 et Set14 sont tenus à l’écart de l’apprentissage. La [fiche des données](../data/dataset_card.md) décrit les sources et leurs conditions d’utilisation.

## Modèles et sélection

Le CNN prédit une correction résiduelle au bicubique. Le GAN affine ce CNN avec un discriminateur conditionné par l’image et le facteur. La diffusion prédit la vélocité du résidu bruité, puis applique le calendrier DDIM défini dans la [configuration](../configs/models.json). Le facteur est fourni à chaque réseau. Les poids retenus sur DIV2K validation et les paramètres employés sont consignés dans le [journal d’apprentissage](../results/training.json).

Les méthodes apprises travaillent sur des tuiles qui se recouvrent. Les sorties sont assemblées avec des poids continus dans les zones de recouvrement. La graine contrôle le bruit initial de la diffusion, y compris aux frontières des tuiles.

## Évaluation

Les résultats de test présentent PSNR, SSIM, LPIPS, latence et mémoire par méthode, facteur et jeu. Le catalogue des structures compare des fenêtres agrandies à leur référence et conserve les localisations dans le CSV correspondant. Les résultats supposent la dégradation bicubique simulée par le protocole.

## Limites

- Le flou du capteur, le bruit et la compression de vraies petites images peuvent s’écarter de la réduction utilisée ici.
- Les détails de texture peuvent être plausibles et s’écarter de la haute résolution connue. La présence d’un motif en sortie demande une vérification à partir d’une référence lorsqu’elle existe.
- Le coût de la diffusion dépend du nombre d’étapes et de la taille de l’image. La reproductibilité de cette exécution est documentée sur la machine locale.
