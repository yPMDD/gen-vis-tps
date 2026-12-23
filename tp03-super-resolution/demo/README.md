# Démonstration locale

Installez les dépendances et préparez les poids selon le [README du TP](../README.md). Depuis le dossier TP3, lancez l’application avec la commande suivante.

```powershell
python -m demo.app --device auto
```

Ouvrez `http://127.0.0.1:7860` et chargez une image basse résolution. Choisissez ×2 ou ×4 et affichez une méthode ou les quatre. Le curseur agrandit les vues à l’écran et leurs défilements sont synchronisés. Les liens PNG enregistrent les sorties à leur résolution native. L’interface réduit les entrées dont le grand côté dépasse 160 pixels, puis indique les dimensions effectivement traitées.

La [vidéo](demo_tp03.mp4) utilise une mire créée pour ce TP et montre les deux facteurs, les quatre méthodes et le zoom. Pour régénérer la vidéo, installez les outils de capture facultatifs.

```powershell
python -m pip install imageio-ffmpeg playwright
python -m playwright install chromium
python -m demo.record_demo --device auto
```
