# Démonstration locale

Depuis le dossier TP4, préparez les poids selon le [README](../README.md), puis lancez l’application.

```powershell
python -m demo.app --device auto
```

Ouvrez `http://127.0.0.1:7860`. Choisissez la classe, l’échantillonneur, le guidage et la graine. DDPM utilise 100 pas. DDIM propose 10, 25, 50 ou 100 pas. L’application indique le temps de calcul et permet d’enregistrer l’image produite à sa taille native de 28 × 28 pixels.

La [vidéo](demo_tp04.mp4) compare DDPM et DDIM, puis modifie le guidage et la classe. Pour régénérer la capture, installez les dépendances facultatives suivantes.

```powershell
python -m pip install imageio-ffmpeg playwright
python -m playwright install chromium
python -m demo.record_demo --device auto
```
