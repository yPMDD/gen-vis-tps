# Démonstration locale

Depuis TP5, préparez le modèle et les poids LoRA selon le [README](../README.md), puis lancez l’application.

```powershell
python -m demo.app --device auto
```

Ouvrez `http://127.0.0.1:7860` et choisissez la description, la graine, l’adaptation et son intensité. Les deux sorties partagent l’invite, la graine, la résolution et le nombre d’étapes définis pour l’inférence. L’image de base peut être réutilisée si vous conservez la description et la graine. Chaque image peut être téléchargée en PNG.

La [vidéo](demo_tp05.mp4) affiche une paire base/LoRA, puis modifie l’intensité. Pour reproduire la capture, installez les outils de capture facultatifs.

```powershell
python -m pip install imageio-ffmpeg playwright
python -m playwright install chromium
python -m demo.record_demo --device auto
```
