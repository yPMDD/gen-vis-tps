"""Composer le rapport TP4 à partir des résultats mesurés."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#2b2332")
ACCENT = colors.HexColor("#623c7d")
MUTED = colors.HexColor("#66566e")
RULE = colors.HexColor("#ded2e4")


def french(value, digits=2):
    return f"{float(value):,.{digits}f}".replace(",", " ").replace(".", ",")


def title(row):
    return f"{row['sampler'].upper()} {int(row['steps'])} pas"


def footer(canvas, doc):
    canvas.setStrokeColor(RULE)
    canvas.line(46, 43, A4[0] - 46, 43)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(46, 30, "GENVIS  /  TP4  /  DIFFUSION CONDITIONNELLE")
    canvas.drawRightString(A4[0] - 46, 30, str(doc.page))


def table(values, widths):
    result = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4edf7")]),
        ("LINEBELOW", (0, -1), (-1, -1), .5, RULE),
    ]))
    return result


def build(output):
    results = ROOT / "results"
    training = json.loads((results / "training.json").read_text(encoding="utf-8"))
    evaluation = json.loads((results / "evaluation.json").read_text(encoding="utf-8"))
    with (results / "summary.csv").open(encoding="utf-8", newline="") as handle:
        summary = list(csv.DictReader(handle))
    by_key = {(row["sampler"], int(row["steps"]), float(row["guidance"])): row for row in summary}
    if len(summary) != len(by_key) or not {("ddpm", 100, 1), *(("ddim", steps, 1) for steps in (10, 25, 50, 100))} <= by_key.keys():
        raise ValueError("Mesures DDPM et DDIM incomplètes ou répétées.")
    reference = by_key["ddpm", 100, 1]
    unguided = [row for row in summary if float(row["guidance"]) == 1 and row["sampler"] == "ddim"]
    best = min(unguided, key=lambda row: float(row["feature_frechet"]))
    fastest = min(unguided, key=lambda row: float(row["ms_per_image"]))
    speedup = float(reference["ms_per_image"]) / float(fastest["ms_per_image"])
    comparable = [row for row in unguided if float(row["class_accuracy"]) >= float(reference["class_accuracy"]) - .01
                  and float(row["feature_frechet"]) <= 1.05 * float(reference["feature_frechet"])]
    compromise = min(comparable, key=lambda row: float(row["ms_per_image"]), default=None)
    config = training["config"]

    styles = {
        "kicker": ParagraphStyle("Kicker", fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=ACCENT, spaceAfter=11),
        "title": ParagraphStyle("Title", fontName="Times-Roman", fontSize=43, leading=46, textColor=INK, spaceAfter=19),
        "heading": ParagraphStyle("Heading", fontName="Times-Roman", fontSize=29, leading=33, textColor=INK, spaceAfter=15),
        "sub": ParagraphStyle("Sub", fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=ACCENT, spaceBefore=8, spaceAfter=6),
        "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10.5, leading=15, textColor=INK, spaceAfter=9),
        "small": ParagraphStyle("Small", fontName="Helvetica", fontSize=8.5, leading=12, textColor=MUTED, spaceAfter=7),
    }
    story = []

    def p(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def grid(values, widths):
        story.append(table(values, widths))
        story.append(Spacer(1, 9))

    def start(number, heading):
        story.append(PageBreak())
        p(f"TP4  /  {number:02d}", "kicker")
        p(heading, "heading")

    def figure(name, max_width, max_height):
        path = results / name
        with Image.open(path) as preview:
            width, height = preview.size
        factor = min(max_width / width, max_height / height)
        story.append(ReportImage(str(path), width * factor, height * factor, hAlign="LEFT"))
        story.append(Spacer(1, 8))

    p("IA GÉNÉRATIVE VISUELLE  /  TRAVAIL PRATIQUE 04", "kicker")
    p("Accélérer la diffusion<br/>conditionnelle", "title")
    p("Comparaison de DDPM, DDIM et du guidage sur quatre classes Fashion-MNIST.")
    p("Résumé", "sub")
    p(f"Les réglages partagent un U-Net et des entrées appariées. Avec un guidage de 1, {title(fastest)} est "
      f"le plus rapide des réglages DDIM mesurés. Il atteint {french(fastest['ms_per_image'])} ms par image, "
      f"soit un facteur {french(speedup, 1)} par rapport à DDPM 100 pas. Parmi les réglages DDIM du même groupe, "
      f"{title(best)} obtient la distance de caractéristiques la plus faible, {french(best['feature_frechet'], 3)}.")
    grid([["Périmètre", "Valeur"], ["Résolution", "28 × 28 pixels, niveaux de gris"],
          ["Classes", "T-shirt / haut, pantalon, sac, bottine"],
          ["Images d’apprentissage", f"{training['train_images']:,}".replace(",", " ")],
          ["Configurations évaluées", str(len(summary))], ["Référence", "DDPM avec 100 transitions"]], [205, 262])
    p("Question évaluée", "sub")
    p("Combien de transitions peut-on retirer en conservant une classe reconnaissable, une distribution de formes plausible et un temps de génération utile ?")

    start(2, "Données et partitions")
    p("Sélection des classes", "sub")
    p("Les indices 0, 1, 8 et 9 de Fashion-MNIST sont remappés en indices locaux 0 à 3. Le vecteur de classe fourni au modèle suit cet ordre. Les pixels sont convertis dans l’intervalle de -1 à 1 pendant l’entraînement.")
    grid([["Classe locale", "Indice source", "Apprentissage", "Validation", "Test"],
          ["T-shirt / haut", 0, "4 000", 500, "1 000"], ["Pantalon", 1, "4 000", 500, "1 000"],
          ["Sac", 8, "4 000", 500, "1 000"], ["Bottine", 9, "4 000", 500, "1 000"],
          ["Total", "", "16 000", "2 000", "4 000"]], [124, 84, 96, 81, 82])
    p("Séparation entre les usages", "sub")
    p("La graine 42 fixe la sélection des classes dans le train officiel. La validation provient d’indices distincts du même ensemble d’origine. Le test conserve les quatre classes de la partition officielle de test. Ce dernier fournit les références pour les distances dans l’espace de caractéristiques.")
    p("La fiche du jeu indique la licence MIT de Fashion-MNIST et le manifeste conserve l’indice de chaque image. Les fichiers bruts et les poids sont préparés localement.", "small")

    start(3, "Apprendre à inverser le bruit")
    p("U-Net conditionné", "sub")
    p(f"Le modèle démarre avec {config['channels']} canaux, et utilise {french(training['parameter_count'], 0)} paramètres. "
      "Le pas de temps et l’étiquette de vêtement conditionnent les blocs du U-Net. L’apprentissage construit un état bruité à partir de l’image réelle et d’un bruit gaussien. Le réseau prédit la vélocité, une combinaison de la cible propre et du bruit, dont on peut retrouver les deux estimations au moment de générer.")
    p("Condition vide et guidage", "sub")
    p(f"La condition de classe est retirée de {french(100 * config['condition_dropout'], 0)} % des exemples à l’apprentissage. "
      "Au guidage 1, la génération emploie directement la prédiction conditionnelle. Au guidage 2, elle amplifie l’écart entre les prédictions conditionnelle et sans classe. Ce réglage requiert les deux prédictions à chaque transition.")
    grid([["Paramètre", "Valeur"], ["Nombre de transitions du calendrier", config["timesteps"]],
          ["Taille du lot d’apprentissage", config["batch_size"]], ["Époques prévues", config["epochs"]],
          ["Époque EMA retenue", training["selected_epoch"]],
          ["MSE minimale de validation", french(training["best_validation_velocity_mse"], 5)],
          ["Temps d’apprentissage (s)", french(training["seconds"])]], [272, 195])
    p("La sélection du checkpoint repose sur l’erreur de vélocité de validation des poids moyennés. Le démarrage comparatif des échantillonneurs se fait à partir de ce même fichier.", "small")

    start(4, "Comparer les échantillonneurs")
    p("DDPM parcourt les 100 pas et introduit du bruit dans ses transitions. DDIM peut sauter des pas et suit un trajet déterministe conditionné au bruit initial. La comparaison conserve les classes et les graines communes. Après échauffement, le débit en lot est mesuré séparément de la latence médiane de trois générations unitaires.")
    measurements = [["Méthode", "Pas", "Guid.", "Images", "Lot ms/i", "Seule ms", "VRAM¹", "Classe %", "Fréchet", "Disp."]]
    for row in summary:
        memory = row.get("peak_vram_mib", "")
        measurements.append([row["sampler"].upper(), row["steps"], french(row["guidance"], 0), row["samples"],
                             french(row["ms_per_image"]), french(row["single_image_ms"]), french(memory, 1) if memory else "-",
                             french(100 * float(row["class_accuracy"]), 1), french(row["feature_frechet"], 3),
                             french(row["diversity_ratio"], 3)])
    grid(measurements, [55, 29, 38, 43, 57, 57, 43, 54, 50, 41])
    p("¹ Pic d’allocations GPU actives en MiB pendant les appels. Classe indique l’accord avec le classifieur de référence. La dispersion est un rapport avec la dispersion de référence.", "small")
    p("Lire les trois critères", "sub")
    p(f"Le classifieur de référence obtient {french(100 * evaluation['reference_class_accuracy'], 2)} % d’exactitude sur "
      f"les {evaluation['reference_images']} images réelles de test. La distance de Fréchet compare les distributions "
      f"de ses caractéristiques à {evaluation['feature_dimension']} dimensions par classe, puis moyenne les distances. "
      "Un rapport de dispersion proche de 1 indique une dispersion comparable dans cet espace.")

    start(5, "Vitesse et qualité du résultat")
    figure("tradeoff.png", 469, 350)
    p("Figure 1. Temps par image et mesures de qualité pour les réglages testés. Le graphique provient du tableau de résultats.", "small")
    p("Groupe à guidage 1", "sub")
    p(f"{title(fastest)} obtient un accord de classe de {french(100 * float(fastest['class_accuracy']), 1)} % et "
      f"une distance de caractéristiques de {french(fastest['feature_frechet'], 3)}. La référence DDPM est à "
      f"{french(100 * float(reference['class_accuracy']), 1)} % et {french(reference['feature_frechet'], 3)}.")
    if compromise is not None:
        gain = float(reference["ms_per_image"]) / float(compromise["ms_per_image"])
        p(f"{title(compromise)} offre un compromis. Parmi les réglages DDIM dont l’accord reste à moins d’un point "
          f"de la référence et la distance à moins de 5 % au-dessus de celle-ci, il est le plus rapide. Il traite une "
          f"image en {french(compromise['ms_per_image'])} ms en lot, soit {french(gain, 1)} fois le débit DDPM.")
    else:
        p("Aucun réglage DDIM ne reste à la fois à moins d’un point de l’accord de référence et à moins de 5 % au-dessus de sa distance de caractéristiques.")

    start(6, "Échantillons et effet du guidage")
    figure("samples.png", 469, 430)
    p("Figure 2. Grille de vêtements synthétiques issue de l’évaluation. Les paramètres de chaque groupe sont indiqués dans la figure.", "small")
    if ("ddim", 25, 2) in by_key:
        weak = by_key["ddim", 25, 1]
        strong = by_key["ddim", 25, 2]
        p(f"Avec DDIM 25 pas, le guidage 1 donne {french(100 * float(weak['class_accuracy']), 1)} % d’accord et "
          f"un rapport de dispersion de {french(weak['diversity_ratio'], 3)}. Le guidage 2 donne "
          f"{french(100 * float(strong['class_accuracy']), 1)} % et {french(strong['diversity_ratio'], 3)}.")
    p("Les échantillons illustrent des silhouettes, des bords et des textures. La décision de classe reste celle d’un classifieur, et la dispersion agrégée peut masquer un manque de variété dans une sous-catégorie.", "small")

    start(7, "Reproduction et portée")
    p("Exécution locale", "sub")
    allocation = training.get("peak_vram_mib")
    memory = f" Le pic d’allocations PyTorch à l’apprentissage est de {french(allocation)} MiB." if allocation is not None else ""
    p(f"Le modèle a été entraîné sur {training['device']}.{memory} L’appareil d’évaluation est consigné dans le journal "
      f"d’exécution ({evaluation.get('device', 'voir results/evaluation.json')}). Le temps de la démonstration correspond à une seule image sur le matériel choisi.")
    p("Les commandes du README reproduisent le téléchargement, l’entraînement et l’évaluation. Les cinq notebooks parcourent le même chemin, des partitions de données jusqu’à la génération.")
    p("Démonstration", "sub")
    p("Lancez <font face='Courier'>python -m demo.app</font>, ouvrez la page locale, puis choisissez la classe, l’échantillonneur, le nombre de pas, le guidage et la graine. L’interface retourne une image exportable et son temps de génération.")
    p("Limites", "sub")
    p("Les conclusions portent sur quatre catégories et des images de 28 × 28 pixels. Les distances relatives dépendent du classifieur évaluateur et de la taille d’échantillon. Le temps dépend aussi du lot, des optimisations du matériel et du guidage. Les résultats rapportés proviennent de cette exécution locale.")
    p("Référence de données", "sub")
    p("Zalando Research, Fashion-MNIST, jeu MIT. Les références et le détail des fractions de partitions sont fournis dans data/dataset_card.md. Les chiffres par réglage se trouvent dans results/summary.csv.", "small")

    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=46, rightMargin=46, topMargin=52,
                                 bottomMargin=54, title="Accélérer la diffusion conditionnelle", author="GenVis TP4")
    document.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "report/rapport_tp04.pdf")
    build(parser.parse_args().output)
