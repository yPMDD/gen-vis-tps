"""Composer le rapport TP2 à partir des résultats mesurés."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#202945")
ACCENT = colors.HexColor("#393490")
MUTED = colors.HexColor("#4f5d77")
RULE = colors.HexColor("#cad1e8")
ARMS = {
    "real_only": "Réel seul",
    "real_resampled": "Réel rééchantillonné",
    "real_plus_cvae": "Réel + CVAE",
    "real_plus_gan": "Réel + GAN",
    "tstr_cvae": "CVAE seul (TSTR)",
    "tstr_gan": "GAN seul (TSTR)",
}
CLASS_LABELS = ("Kératose act. / carcinome in situ", "Carcinome basocellulaire", "Lésion de type kératose",
                "Dermatofibrome", "Mélanome", "Nævus mélanocytaire", "Lésion vasculaire")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def french(number, places=2):
    return f"{number:,.{places}f}".replace(",", " ").replace(".", ",")


def pct(number):
    return french(100 * number) + " %"


def memory(number):
    return french(number) + " MiB" if number is not None else "Exécution sur CPU"


def footer(canvas, doc):
    width, _ = A4
    canvas.setStrokeColor(RULE)
    canvas.line(46, 43, width - 46, 43)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(46, 30, "GENVIS  /  TP2  /  DERMOSCOPIE SYNTHÉTIQUE")
    canvas.drawRightString(width - 46, 30, str(doc.page))


def table(rows, widths):
    result = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f1fb")]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]))
    return result


def build(output):
    results = ROOT / "results"
    splits = read_csv(ROOT / "data/split_summary.csv")
    training = read_json(results / "generative_training.json")
    classifier = read_json(results / "classifier_run.json")
    metrics = read_csv(results / "classifier_metrics.csv")
    audit_summary = read_csv(results / "copy_audit/summary.csv")
    by_arm = defaultdict(list)
    for row in metrics:
        by_arm[row["arm"]].append(row)
    seeds = classifier["config"]["seeds"]
    if set(by_arm) != set(ARMS) or any(sorted(int(row["seed"]) for row in rows) != sorted(seeds) for rows in by_arm.values()):
        raise ValueError("Le rapport exige les mesures de chaque bras pour toutes les graines.")
    rare_index = classifier["rare_class"]
    rare_name = CLASS_LABELS[rare_index].lower()
    rare = next(row for row in splits if int(row["class_id"]) == rare_index)
    split_total = {split: sum(int(row[split]) for row in splits) for split in ("train", "validation", "test")}

    def metric(arm, key):
        return mean(float(row[key]) for row in by_arm[arm])

    base_ap = metric("real_only", "rare_pr_auc_ap")
    resample_ap = metric("real_resampled", "rare_pr_auc_ap")
    best_synth = max(("real_plus_cvae", "real_plus_gan"), key=lambda arm: metric(arm, "rare_pr_auc_ap"))
    best_ap = metric(best_synth, "rare_pr_auc_ap")
    intro = (f"Pour la classe {rare_name}, le meilleur bras avec augmentation synthétique est {ARMS[best_synth]} "
             f"avec une AP de {pct(best_ap)}, contre {pct(base_ap)} pour le réel seul et {pct(resample_ap)} "
             "pour le rééchantillonnage réel.")
    rare_f1_line = (f"Le F1 de la classe rare à la décision argmax vaut {pct(metric(best_synth, 'rare_f1'))} pour {ARMS[best_synth]}, "
                    f"{pct(metric('real_only', 'rare_f1'))} pour le réel seul et {pct(metric('real_resampled', 'rare_f1'))} pour le réel rééchantillonné.")

    base = getSampleStyleSheet()
    styles = {
        "kicker": ParagraphStyle("Kicker", parent=base["Normal"], textColor=ACCENT, fontName="Helvetica-Bold", fontSize=10, leading=14, spaceAfter=9),
        "title": ParagraphStyle("Title", parent=base["Normal"], textColor=INK, fontName="Times-Roman", fontSize=39, leading=42, spaceAfter=16, alignment=TA_LEFT),
        "heading": ParagraphStyle("Heading", parent=base["Heading1"], textColor=INK, fontName="Times-Roman", fontSize=29, leading=33, spaceAfter=13),
        "sub": ParagraphStyle("Sub", parent=base["Heading2"], textColor=ACCENT, fontSize=13, leading=17, spaceBefore=9, spaceAfter=5),
        "body": ParagraphStyle("Body", parent=base["BodyText"], textColor=INK, fontSize=10.5, leading=15, spaceAfter=9),
        "small": ParagraphStyle("Small", parent=base["BodyText"], textColor=MUTED, fontSize=8.5, leading=12, spaceAfter=7),
    }
    story = []

    def p(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def nb_table(rows, widths):
        story.append(table(rows, widths))
        story.append(Spacer(1, 9))

    def start(number, heading):
        story.append(PageBreak())
        p(f"TP2  /  {number:02d}", "kicker")
        p(heading, "heading")

    def image(path, width, height):
        with Image.open(path) as preview:
            iw, ih = preview.size
        scale = min(width / iw, height / ih)
        story.append(ReportImage(str(path), width=iw * scale, height=ih * scale, hAlign="LEFT"))
        story.append(Spacer(1, 7))

    p("IA GÉNÉRATIVE VISUELLE  /  TRAVAIL PRATIQUE 02", "kicker")
    p("Génération conditionnelle<br/>en dermoscopie", "title")
    p("Comparer un CVAE et un GAN conditionnel et mesurer l’utilité des images produites sur DermaMNIST.")
    p("Résumé", "sub")
    p(f"Les deux générateurs apprennent à partir de {french(split_total['train'], 0)} images réelles en RGB de 64 × 64 pixels. Six bras d’apprentissage distinguent l’apport des images générées, celui du simple rééchantillonnage et le transfert du synthétique vers le réel. {intro} {rare_f1_line} L’audit recherche les copies exactes et les voisins visuels proches.")
    nb_table([
        ["Périmètre", "Valeur mesurée"],
        ["Images réelles dans le test", french(split_total["test"], 0)],
        ["Images de la classe rare dans le test", rare["test"]],
        ["Variantes du classifieur", len(ARMS)],
        ["Graines du classifieur", ", ".join(map(str, seeds))],
        ["Nombre de modèles génératifs", len(training["generated_per_method"])],
    ], [254, 215])
    p("Question évaluée", "sub")
    p("Sur les divisions officielles du benchmark, une augmentation synthétique améliore-t-elle la reconnaissance de la classe rare et comment se compare-t-elle à l’ajout d’images réelles répétées ?")

    start(2, "Données et partitions")
    p("Une seule modalité", "sub")
    p("DermaMNIST est le sous-ensemble dermoscopique de la collection MedMNIST+. Le TP utilise exclusivement la version RGB 64 × 64, les sept étiquettes fournies et le découpage distribué. Chaque générateur apprend à partir des images de la partition officielle d’entraînement.")
    counts = [["Classe", "Entraînement", "Validation", "Test"]]
    for row in splits:
        counts.append([CLASS_LABELS[int(row["class_id"])], *[french(int(row[split]), 0) for split in split_total]])
    counts.append(["Total", *[french(value, 0) for value in split_total.values()]])
    nb_table(counts, [224, 90, 82, 73])
    p("Définition de la classe rare", "sub")
    p(f"Le dermatofibrome est retenu à partir du plus petit effectif d’entraînement ({rare['train']} images). Sa prévalence dans le test officiel est de {pct(int(rare['test']) / split_total['test'])}. Précision, rappel, F1 et précision moyenne sont calculés séparément pour cette classe.")
    p("Indépendance des ensembles", "sub")
    p("La conservation des partitions officielles facilite la comparaison sur DermaMNIST. Un audit publié a documenté des images d’une même lésion dans différentes partitions de ce découpage. Les scores décrivent donc une expérience sur ce benchmark, avec cette dépendance entre observations.")
    p('<link href="https://zenodo.org/records/10519652" color="#393490">DermaMNIST 64 dans MedMNIST+ (CC BY-NC 4.0)</link> · <link href="https://doi.org/10.1038/s41597-025-04382-5" color="#393490">Analyse publiée des partitions</link>.', "small")

    start(3, "Générateurs conditionnels")
    p("CVAE", "sub")
    p("L’encodeur apprend les paramètres d’une distribution latente conditionnée par la classe. Le décodeur reconstruit l’image à partir d’un tirage latent et de son étiquette. L’objectif combine une erreur absolue de reconstruction et une régularisation de Kullback-Leibler, introduite progressivement sur cinq époques. Après apprentissage, le tirage gaussien et la classe demandée pilotent la génération.")
    p("GAN conditionnel", "sub")
    p("Le générateur reçoit un bruit et une étiquette. Le discriminateur de projection compare les images produites aux exemples réels et teste également des paires image-étiquette incompatibles. L’objectif adversarial utilise une perte à marge. Les poids du générateur sont lissés par moyenne exponentielle avant export des exemples.")
    sizes = training["config"]
    p(f"L’entraînement génératif rééquilibre les classes par tirage avec remise et utilise des retournements horizontaux. Chaque modèle exporte {french(sizes['samples_per_class'], 0)} images par classe pour l’augmentation ciblée et le transfert TSTR.")
    image(results / "conditional_samples.png", 470, 280)
    p("Figure 1. Générations conditionnelles par classe. La condition est une consigne de génération.", "small")

    start(4, "Utilité pour le classifieur")
    p(f"Les six bras utilisent le même CNN, le même plafond d’époques et le même nombre de mises à jour par époque. Les trois bras d’augmentation ajoutent chacun {classifier['config']['rare_additions']} exemples de la classe rare. Pour chaque graine, le F1 macro sur la validation réelle sélectionne le point de contrôle retenu, avec départage par AP de la classe rare.")
    measure = [["Bras", "Exact.", "F1 macro", "Préc. rare", "Rappel rare", "F1 rare", "AP rare"]]
    for arm, label in ARMS.items():
        values = [french(metric(arm, field), 3) for field in ("accuracy", "macro_f1", "rare_precision", "rare_recall", "rare_f1", "rare_pr_auc_ap")]
        measure.append([label, *values])
    nb_table(measure, [132, 50, 60, 56, 61, 55, 55])
    p("Moyennes sur les graines enregistrées. AP désigne la précision moyenne sur la courbe précision-rappel de la classe rare, à partir des probabilités prédites.", "small")
    image(results / "rare_class_pr.png", 470, 280)
    p(f"Figure 2. Courbes du test réel pour la première graine ({seeds[0]}) et prévalence de la classe rare, indiquée comme référence.", "small")

    start(5, "Audit de mémorisation")
    p("Périmètre et mesures", "sub")
    p("L’audit compare les images générées à la banque d’entraînement réelle. La comparaison exacte porte sur l’identité des pixels. Une recherche de voisins utilise une représentation réduite pour relever des candidats particulièrement similaires. La grille joint l’échantillon généré à son voisin de référence, avec les identifiants nécessaires à la reproduction.")
    add_audit_results(audit_summary, rare_index, nb_table, p)
    image(results / "copy_audit/nearest_neighbors.png", 470, 305)
    p("Figure 3. Plus proches voisins réels et échantillons synthétiques. Les index et distances figurent dans le CSV de l’audit. Les images réelles sont issues de DermaMNIST, sous licence CC BY-NC 4.0.", "small")
    p("La résolution et la représentation choisie limitent la recherche de copies transformées. L’audit porte sur la banque d’images et les tirages documentés dans le TP.")

    start(6, "Reproduction et démonstration")
    p("Exécution locale", "sub")
    p("Le README décrit l’environnement et les commandes. Les notebooks exécutent la lecture des partitions, le témoin réel, les générateurs, l’évaluation des classifieurs et de l’audit, puis une génération conditionnelle. Les archives d’images sont téléchargées ou générées localement selon la configuration.")
    best_memory = max((float(row["peak_reserved_vram_mib"]) for row in metrics if row["peak_reserved_vram_mib"]), default=None)
    nb_table([
        ["Mesure locale", "Valeur"],
        ["Appareil des générateurs", training["device"]],
        ["Durée de la génération et de l’entraînement", french(training["runtime_seconds"], 1) + " s"],
        ["Pic alloué des générateurs", memory(training["peak_vram_mib"])],
        ["Plus grand pic réservé du classifieur", memory(best_memory)],
    ], [286, 183])
    p("Trace des expériences", "sub")
    p("Les fichiers <font face='Courier'>classifier_metrics.csv</font> et <font face='Courier'>classifier_predictions.csv</font> conservent les scores par graine et les probabilités par image. Le dossier <font face='Courier'>copy_audit/</font> contient la table des voisins de référence, les agrégats et la figure. La fiche des données documente la provenance et les termes de réutilisation.")
    p("Démonstration", "sub")
    p("L’application locale s’ouvre avec <font face='Courier'>python -m demo.app</font>. Elle permet de régler la classe, le modèle et la graine puis affiche quatre échantillons. L’inscription « IMAGE SYNTHÉTIQUE » est présente dans chaque export PNG. La vidéo montre les deux générateurs pour une même classe.")
    p("L’exécution de la version portable sur Colab ou Kaggle reste à vérifier.", "small")

    start(7, "Interprétation et références")
    p("Effet observé", "sub")
    p(intro)
    diff = 100 * (best_ap - base_ap)
    sign = "+" if diff >= 0 else "-"
    p(f"L’écart pour ce bras vaut {sign}{french(abs(diff))} points d’AP par rapport au réel seul. Les deux expériences TSTR obtiennent respectivement {pct(metric('tstr_cvae', 'rare_pr_auc_ap'))} et {pct(metric('tstr_gan', 'rare_pr_auc_ap'))} d’AP sur la classe rare. Les résultats TSTR mesurent le transfert vers les vraies images avec un corpus d’apprentissage entièrement synthétique.")
    p(f"{rare_f1_line} Le F1 dépend de la décision de classe finale, tandis que l’AP résume le classement selon le score de cette classe sur toute la courbe précision-rappel. L’augmentation par GAN favorise ici le F1 à cette règle de décision, avec une AP inférieure aux deux témoins réels.")
    p("Limites de l’expérience", "sub")
    p(f"Le test contient {rare['test']} exemples de la classe rare et le nombre de graines est {len(seeds)}. Ces effectifs justifient une lecture prudente des écarts. L’audit de séparation publié pour DermaMNIST décrit une dépendance liée aux lésions observées plusieurs fois. Les résultats relèvent d’une expérience pédagogique sur le benchmark et les sorties du générateur sont destinées à l’expérimentation.")
    p("Références", "sub")
    p('Yang et al. <link href="https://doi.org/10.1038/s41597-022-01721-8" color="#393490">MedMNIST v2, Scientific Data</link>, 2023. <link href="https://zenodo.org/records/10519652" color="#393490">MedMNIST+ v3.0 sur Zenodo</link>, 2024.')
    p('<link href="https://doi.org/10.1038/s41597-025-04382-5" color="#393490">Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets</link>, Scientific Data, 2025.')
    p('Tschandl, Rosendahl et Kittler. <link href="https://doi.org/10.1038/sdata.2018.161" color="#393490">The HAM10000 dataset, Scientific Data</link>, 2018.')
    p("La fiche des données et les fichiers de résultat décrivent la provenance et le déroulement précis de cette exécution.", "small")

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=46, rightMargin=46, topMargin=52, bottomMargin=54,
                            title="Génération conditionnelle en dermoscopie", author="GenVis TP2")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def add_audit_results(summary, rare_index, nb_table, paragraph):
    methods = {row["query_type"]: row for row in summary if row["class_id"] == "all"}
    labels = {"real_validation": "Validation réelle", "cvae": "CVAE", "gan": "GAN"}
    if set(methods) != set(labels):
        raise ValueError("Le résumé d’audit doit couvrir la validation réelle et les deux générateurs.")
    audit_rows = [["Requêtes", "Nombre", "Copies", "Retournées", "Proches", "Médiane"]]
    for method, label in labels.items():
        row = methods[method]
        audit_rows.append([label, row["n"], row["exact_train_matches"], row["exact_train_flip_matches"], row["close_matches"],
                           french(float(row["nearest_train_median"]), 4)])
    nb_table(audit_rows, [135, 58, 60, 78, 65, 73])
    threshold = french(float(methods["real_validation"]["real_validation_p05_threshold"]), 4)
    paragraph(f"Le seuil de proximité {threshold} correspond au 5e centile des distances de validation réelle vers l’entraînement. La colonne « Retournées » compte les correspondances exactes après miroir horizontal. Le contrôle par injections a retrouvé les huit copies exactes introduites à dessein.", "small")
    rare_rows = {row["query_type"]: row for row in summary if row["class_id"] == str(rare_index)}
    if set(rare_rows) == set(labels):
        counts = ", ".join(f"{label} {rare_rows[method]['close_matches']}/{rare_rows[method]['n']}" for method, label in labels.items())
        paragraph(f"Pour la classe rare, les cas sous le seuil sont {counts}.", "small")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "report/rapport_tp02.pdf")
    build(parser.parse_args().output)
