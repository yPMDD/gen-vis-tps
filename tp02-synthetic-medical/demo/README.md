# Démonstration locale

Installez l’environnement et créez ou récupérez les poids selon le [README du TP](../README.md). Depuis le dossier TP2, lancez l’application.

```powershell
python -m demo.app --device auto
```

Ouvrez `http://127.0.0.1:7860`. Choisissez une classe DermaMNIST, un générateur et une graine. Chaque image téléchargée comporte la mention « IMAGE SYNTHÉTIQUE ». L’agrandissement de l’aperçu conserve les pixels de l’image 64 × 64 générée par le modèle.

La [vidéo](demo_tp02.mp4) montre la génération de la même classe par les deux modèles. Pour la reproduire, installez les outils facultatifs de capture et exécutez la commande suivante depuis TP2.

```powershell
python -m pip install imageio-ffmpeg playwright
python -m playwright install chromium
python -m demo.record_demo --device auto
```
