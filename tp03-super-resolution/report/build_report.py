"""Composer le rapport TP3 à partir du benchmark final."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#332735")
ACCENT = colors.HexColor("#783c32")
MUTED = colors.HexColor("#68565c")
RULE = colors.HexColor("#decec9")
METHODS = {"bicubic": "Bicubique", "cnn": "CNN", "gan": "GAN", "diffusion": "Diffusion"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def french(value, precision=2):
    return f"{value:,.{precision}f}".replace(",", " ").replace(".", ",")


def footer(canvas, doc):
    width, _ = A4
    canvas.setStrokeColor(RULE)
    canvas.line(46, 43, width - 46, 43)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(46, 30, "GENVIS  /  TP3  /  SUPER-RÉSOLUTION")
    canvas.drawRightString(width - 46, 30, str(doc.page))


def table(rows, widths):
    result = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7efeb")]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]))
    return result


def build(output):
    results = ROOT / "results"
    cases = read_csv(results / "cases.csv")
    selected = read_csv(results / "hallucinations.csv")
    summary = read_csv(results / "summary.csv")
    eval_info = json.loads((results / "evaluation.json").read_text(encoding="utf-8"))
    training = json.loads((results / "training.json").read_text(encoding="utf-8"))
    config = training["config"]
    paths = sorted({row["dataset"] for row in cases})
    scales = sorted({int(row["scale"]) for row in cases})
    by_method = defaultdict(list)
    for row in cases:
        by_method[row["method"]].append(row)
    matched_keys = [{(row["dataset"], row["image"], row["scale"]) for row in rows} for rows in by_method.values()]
    if set(by_method) != set(METHODS) or scales != [2, 4] or len(paths) != 2 or any(keys != matched_keys[0] for keys in matched_keys):
        raise ValueError("Le benchmark doit comparer les quatre méthodes sur les deux jeux et les deux facteurs.")
    if sum(len(rows) for rows in by_method.values()) != len(matched_keys[0]) * len(METHODS):
        raise ValueError("Le benchmark contient des lignes répétées.")
    summary_by_case = {(row["dataset"], int(row["scale"]), row["method"]): row for row in summary}

    def average(method, key, scale=None):
        return mean(float(row[key]) for row in by_method[method] if scale is None or int(row["scale"]) == scale)

    top_psnr = max(METHODS, key=lambda method: average(method, "psnr_db"))
    top_lpips = min(METHODS, key=lambda method: average(method, "lpips"))
    claim = (f"Sur les cas agrégés, le meilleur PSNR moyen est celui de la méthode {METHODS[top_psnr]} "
             f"({french(average(top_psnr, 'psnr_db'))} dB). Le LPIPS moyen minimal est obtenu avec la méthode {METHODS[top_lpips]} "
             f"({french(average(top_lpips, 'lpips'), 3)}).")

    base = getSampleStyleSheet()
    styles = {
        "kicker": ParagraphStyle("Kicker", parent=base["Normal"], textColor=ACCENT, fontName="Helvetica-Bold", fontSize=10, leading=14, spaceAfter=9),
        "title": ParagraphStyle("Title", parent=base["Normal"], textColor=INK, fontName="Times-Roman", fontSize=40, leading=43, spaceAfter=16, alignment=TA_LEFT),
        "heading": ParagraphStyle("Heading", parent=base["Heading1"], textColor=INK, fontName="Times-Roman", fontSize=29, leading=33, spaceAfter=13),
        "sub": ParagraphStyle("Sub", parent=base["Heading2"], textColor=ACCENT, fontSize=13, leading=17, spaceBefore=9, spaceAfter=5),
        "body": ParagraphStyle("Body", parent=base["BodyText"], textColor=INK, fontSize=10.5, leading=15, spaceAfter=9),
        "small": ParagraphStyle("Small", parent=base["BodyText"], textColor=MUTED, fontSize=8.5, leading=12, spaceAfter=7),
    }
    story = []

    def p(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def grid(rows, widths):
        story.append(table(rows, widths))
        story.append(Spacer(1, 9))

    def start(number, heading):
        story.append(PageBreak())
        p(f"TP3  /  {number:02d}", "kicker")
        p(heading, "heading")

    def image(path, width, height):
        with Image.open(path) as preview:
            iw, ih = preview.size
        scale = min(width / iw, height / ih)
        story.append(ReportImage(str(path), width=iw * scale, height=ih * scale, hAlign="LEFT"))
        story.append(Spacer(1, 7))

    p("IA GÉNÉRATIVE VISUELLE  /  TRAVAIL PRATIQUE 03", "kicker")
    p("Super-résolution<br/>à faible coût", "title")
    p("Comparer la fidélité, le coût de calcul et les structures produites lors d’un agrandissement ×2 ou ×4.")
    p("Résumé", "sub")
    p(f"L’étude compare l’interpolation bicubique, un CNN supervisé, un GAN et une diffusion légère conditionnelle. Les tests utilisent les mêmes images Set5 et Set14, avec une basse résolution obtenue par réduction bicubique contrôlée. {claim} La latence et la mémoire donnent un second point de comparaison et un catalogue signale des structures absentes de la référence.")
    grid([
        ["Périmètre", "Valeur"],
        ["Jeux de test", ", ".join(paths)],
        ["Facteurs", "×2 et ×4"],
        ["Cas image et facteur distincts", len(matched_keys[0])],
        ["Mesures individuelles appariées", len(cases)],
        ["Exemples dans le catalogue", len(selected)],
    ], [275, 194])
    p("Question évaluée", "sub")
    p("Quelle méthode retrouve les structures de la référence dans ce protocole et quel coût accompagne l’ajout de détails visuellement perceptibles ?")

    start(2, "Données et construction des paires")
    p("Entraînement et validation", "sub")
    p(f"Le manifeste DIV2K sélectionne {training['train_source_images']} images d’entraînement et "
      f"{training['validation_source_images']} images de validation dans les partitions officielles. "
      f"Une banque compacte conserve {training['train_hr_patches']} patchs d’entraînement et "
      f"{training['validation_hr_patches']} patchs de validation de {config['patch_size']} pixels de côté. "
      "Les images sources sont décodées séparément, puis chaque patch est réduit aux deux facteurs.")
    p("Entrée et référence", "sub")
    p("Pour chaque référence haute résolution, l’entrée basse résolution est obtenue par une réduction bicubique d’un facteur 2 ou 4. La comparaison se fait à dimensions de sortie communes. Le rognage du bord de la largeur du facteur élimine une zone sensible aux conditions de bord avant le calcul des trois mesures de qualité.")
    data_rows = [["Jeu de test", "Images", "Facteurs", "Unités appariées"]]
    for name in paths:
        unique = {(image_id, scale) for dataset, image_id, scale in matched_keys[0] if dataset == name}
        data_rows.append([name, len({image_id for image_id, _ in unique}), "×2 et ×4", len(unique)])
    grid(data_rows, [120, 98, 113, 138])
    p("Jeux de test à part", "sub")
    p("Set5 et Set14 sont utilisés uniquement pour l’évaluation finale et la comparaison visuelle. La fiche des données documente la sélection des identifiants DIV2K, les téléchargements et les règles de redistribution. Le nombre d’images indépendantes demeure limité, ce qui rend le détail des cas important.")
    p("Les archives sources sont conservées localement. Les extraits présentés sont des figures d’évaluation attribuées aux jeux correspondants.", "small")

    start(3, "Quatre méthodes")
    p("Bicubique et CNN", "sub")
    p(f"L’interpolation bicubique est déterministe. Le CNN part de cette image et prédit une correction RGB avec "
      f"{config['cnn_blocks']} blocs résiduels et {config['cnn_width']} canaux internes. Le code du facteur "
      "conditionne le réseau, et l’apprentissage minimise l’erreur absolue sur le patch de référence.")
    p("GAN et diffusion conditionnelle", "sub")
    p(f"Le GAN initialise son générateur avec le CNN et ajoute une perte adversariale conditionnelle et une perte de gradient. "
      f"La diffusion apprend le résidu de la référence par rapport au bicubique, réorganisé à demi-résolution. Son U-Net "
      f"interne dispose d’un calendrier cosinus de {config['diffusion_timesteps']} pas d’apprentissage, puis génère "
      f"la correction en {config['diffusion_steps']} étapes DDIM conditionnées par l’image et le facteur.")
    epochs = training["selected_epochs"]
    p(f"Époques sélectionnées sur DIV2K validation. CNN {epochs['cnn']}, GAN {epochs['gan']}, diffusion {epochs['diffusion']}.", "small")
    image(results / "qualitative.png", 470, 330)
    p("Figure 1. Référence et sorties appariées sur le benchmark. La figure identifie les exemples et la fiche des données fournit les sources.", "small")

    start(4, "Fidélité des sorties")
    p("Le PSNR et le SSIM sont calculés sur la luminance BT.601 pleine échelle. Le LPIPS SqueezeNet mesure la distance de caractéristiques sur RGB, avec le même rognage et un calcul sur CPU. Les meilleurs scores de fidélité sont élevés pour PSNR et SSIM et faibles pour LPIPS.")
    for dataset in paths:
        p(dataset, "sub")
        quality = [["Facteur", "Méthode", "Images", "PSNR (dB)", "SSIM", "LPIPS"]]
        for scale in scales:
            for method, label in METHODS.items():
                row = summary_by_case[(dataset, scale, method)]
                quality.append([f"×{scale}", label, row["images"], french(float(row["mean_psnr_db"])),
                                french(float(row["mean_ssim"]), 3), french(float(row["mean_lpips"]), 3)])
        grid(quality, [62, 108, 62, 89, 74, 74])
    p("Chaque ligne résume les images de ce jeu, du même facteur et de la même méthode. Les scores individuels sont disponibles dans results/cases.csv.", "small")

    start(5, "Temps et mémoire")
    p("Les mesures portent sur des appels unitaires après échauffement, avec le temps de bout en bout. Le bicubique s’exécute sur CPU et les méthodes entraînées sur CUDA lors du benchmark local. Le LPIPS CPU est calculé hors de la durée de l’inférence. Les tailles d’images expliquent une partie de la variabilité.")
    costs = [["Facteur", "Méthode", "Latence médiane (ms)", "Allouée (MiB)", "Réservée (MiB)"]]
    for scale in scales:
        for method, label in METHODS.items():
            rows = [row for row in by_method[method] if int(row["scale"]) == scale]
            reserved = [float(row["reserved_vram_mib"]) for row in rows if row["reserved_vram_mib"]]
            allocated = [float(row["inference_vram_mib"]) for row in rows if row["inference_vram_mib"]]
            costs.append([f"×{scale}", label, french(median(float(row["ms"]) for row in rows)),
                          french(max(allocated)) if max(allocated, default=0) else "CPU",
                          french(max(reserved)) if max(reserved, default=0) else "CPU"])
    grid(costs, [62, 88, 120, 100, 99])
    p("Latence médiane et maxima de VRAM parmi les images des deux jeux de test. La colonne allouée représente le maximum d’allocations PyTorch supplémentaires pendant l’appel. La mémoire réservée comprend le cache d’allocation.", "small")
    peak = training["peak_vram_mib"]
    memory_profile = f" Le pic d’allocations PyTorch actives est de {french(peak)} MiB." if peak is not None else ""
    p(f"L’entraînement a duré {french(training['runtime_seconds'])} s sur {training['device']}.{memory_profile}")
    p("Lecture du coût", "sub")
    p("Les comparaisons de coût décrivent cette machine et les réglages enregistrés. Le CNN et le GAN utilisent un passage direct. La diffusion effectue plusieurs mises à jour du même patch et peut accorder plus de calcul aux grandes images.")

    start(6, "Catalogue des structures ajoutées")
    p("Un candidat est un contour prédit suffisamment fort sans contour de référence dans un rayon d’un pixel. Le seuil utilise le maximum entre 0,045 et le 85e centile de la magnitude Sobel normalisée de la référence. Le catalogue trie des fenêtres riches en candidats.")
    image(results / "hallucinations.png", 469, 420)
    p("Figure 2. Fenêtres dans la référence, le bicubique, le résultat appris et la carte de contours signalés. Les coordonnées et fractions sont disponibles dans results/hallucinations.csv.", "small")
    p("L’indicateur sert au repérage visuel. Un contour légèrement décalé peut apparaître parmi les candidats, et une texture sans bord net peut échapper au seuil. La référence et les sorties appariées permettent d’examiner chaque cas.")
    example = max(selected, key=lambda row: float(row["unsupported_edge_crop_fraction"]))
    p(f"La fenêtre la plus dense se trouve dans {example['dataset']}, image {example['image']}, "
      f"{METHODS[example['method']]} ×{example['scale']}. Les candidats occupent "
      f"{french(100 * float(example['unsupported_edge_crop_fraction']), 1)} % des pixels de cette fenêtre.", "small")

    start(7, "Reproduction et conclusion")
    p("Procédure de reproduction", "sub")
    p("Le README précise les versions et l’installation. Le dossier data/ contient le script de récupération et le manifeste. La configuration des modèles et leurs poids se chargent depuis le projet. Les cinq notebooks couvrent les données, le bicubique, l’entraînement, l’évaluation et l’inférence interactive.")
    p("L’application locale se lance avec <font face='Courier'>python -m demo.app</font>. Chargez une image, choisissez le facteur et affichez une méthode ou la comparaison complète. Le zoom et le défilement synchronisés facilitent l’inspection des mêmes régions. La vidéo emploie une mire créée pour ce TP.")
    p("Résultat et limites", "sub")
    for scale in scales:
        winner = max(METHODS, key=lambda method: average(method, "psnr_db", scale))
        baseline = average("bicubic", "psnr_db", scale)
        difference = average(winner, "psnr_db", scale) - baseline
        p(f"En ×{scale}, le PSNR moyen du bicubique vaut {french(baseline)} dB. "
          f"{METHODS[winner]} est en tête sur ce facteur, avec un écart de {french(difference)} dB.")
    p("Les mesures sont spécifiques à une dégradation bicubique, aux petites partitions de test et à l’espace de calcul des métriques. Des images provenant de capteurs, de compression forte ou d’un flou différent peuvent changer le classement. Les cartes de contours signalés sont un outil de revue des détails avec une référence disponible.")
    p("Pièces de référence", "sub")
    p("Le manifeste et la fiche des données précisent les jeux d’images. Les fiches des modèles décrivent les sorties et les restrictions de leur interprétation. Les fichiers de résultat des cas et d’agrégation permettent de vérifier les chiffres de ce rapport.")
    p(f"Exécution locale documentée dans results/evaluation.json. Appareil consigné pour l’inférence apprise : {eval_info.get('device', 'voir le journal d’exécution')}. Exécution Colab/Kaggle encore à confirmer.", "small")

    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=46, rightMargin=46, topMargin=52, bottomMargin=54,
                            title="Super-résolution à faible coût", author="GenVis TP3")
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "report/rapport_tp03.pdf")
    build(parser.parse_args().output)
