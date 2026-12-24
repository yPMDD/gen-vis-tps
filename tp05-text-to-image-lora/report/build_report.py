"""Générer le rapport TP5 à partir des mesures et figures locales."""

import argparse
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#30241e")
ACCENT = colors.HexColor("#97472e")
MUTED = colors.HexColor("#68554a")
RULE = colors.HexColor("#e0d2c3")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def french(value, digits=2):
    if value is None or value == "":
        return "-"
    return f"{float(value):,.{digits}f}".replace(",", " ").replace(".", ",")


def footer(canvas, doc):
    canvas.setStrokeColor(RULE)
    canvas.line(46, 43, A4[0] - 46, 43)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(46, 30, "GENVIS  /  TP5  /  ADAPTATION LORA")
    canvas.drawRightString(A4[0] - 46, 30, str(doc.page))


def table(values, widths):
    result = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7efe7")]),
        ("LINEBELOW", (0, -1), (-1, -1), .5, RULE),
    ]))
    return result


def build(output):
    results = ROOT / "results"
    training = json.loads((results / "training.json").read_text(encoding="utf-8"))
    evaluation = json.loads((results / "evaluation.json").read_text(encoding="utf-8"))
    config, protocol = training["config"], evaluation["config"]
    manifest = read_csv(ROOT / config["manifest"])
    cases = read_csv(results / "cases.csv")
    summary = read_csv(results / "summary.csv")
    split_counts = Counter(row["split"] for row in manifest)
    expected = {(variant, prompt["id"], str(seed)) for variant in protocol["variants"]
                for prompt in protocol["prompts"] for seed in protocol["seeds"]}
    if len(cases) != len(expected) or {(row["variant"], row["prompt_id"], row["seed"]) for row in cases} != expected:
        raise ValueError("Les générations de l’évaluation ne sont pas toutes appariées.")
    metrics = {row["variant"]: row for row in summary}
    base = metrics["base"]
    best = max((row for row in summary if row["variant"] != "base"), key=lambda row: float(row["mean_prompt_cosine"]))
    top1 = max(summary, key=lambda row: float(row["top1_prompt_rate"]))
    copies = sum(int(row["exact_train_matches"]) for row in summary)

    styles = {
        "kicker": ParagraphStyle("Kicker", fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=ACCENT, spaceAfter=11),
        "title": ParagraphStyle("Title", fontName="Times-Roman", fontSize=42, leading=45, textColor=INK, spaceAfter=18),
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
        p(f"TP5  /  {number:02d}", "kicker")
        p(heading, "heading")

    def figure(name, max_width, max_height):
        path = results / name
        with Image.open(path) as preview:
            width, height = preview.size
        factor = min(max_width / width, max_height / height)
        story.append(ReportImage(str(path), width * factor, height * factor, hAlign="LEFT"))
        story.append(Spacer(1, 8))

    p("IA GÉNÉRATIVE VISUELLE  /  TRAVAIL PRATIQUE 05", "kicker")
    p("Portes marocaines<br/>sculptées par LoRA", "title")
    p("Une adaptation texte-image mesurée sur des invites de descriptions architecturales.")
    p("Résumé", "sub")
    p(f"L’expérience compare {escape(config['base_model'])} à quatre checkpoints LoRA. "
      f"Le meilleur cosinus moyen parmi les adaptations revient à {best['variant']} avec "
      f"{french(best['mean_prompt_cosine'], 4)} contre {french(base['mean_prompt_cosine'], 4)} pour la base. "
      f"Le meilleur taux de première place est {french(100 * float(top1['top1_prompt_rate']), 1)} % pour {top1['variant']}.")
    grid([["Périmètre", "Valeur"], ["Archives photographiques sélectionnées", len(manifest)],
          ["Images réservées", evaluation["heldout_references"]], ["Configurations génératives", len(metrics)],
          ["Couples invite et graine", len(protocol["prompts"]) * len(protocol["seeds"])],
          ["Générations comparées", evaluation["cases"]]], [267, 200])
    p("Question évaluée", "sub")
    p("Le changement de rang et de durée rapproche-t-il les générations du domaine souhaité, et avec quels effets sur le respect de l’invite et la proximité d’une photographie d’apprentissage ?")

    start(2, "Corpus et partitions")
    p(f"Le domaine retenu est la porte marocaine en bois sculpté. Le manifeste recense {len(manifest)} photographies et "
      f"indique leur provenance, leur attribution et leur licence. Il affecte {split_counts['train']} photos à l’entraînement et "
      f"{evaluation['heldout_references']} photos à la vérification hors apprentissage.")
    p("Préparation", "sub")
    p(f"Les photographies sont normalisées à {config['resolution']} × {config['resolution']} pixels. Les légendes décrivent les matériaux, "
      "couleurs, motifs et éléments de cadrage. Cette variété oblige l’évaluation à comparer des invites proches, par exemple une porte dans une ruelle et une porte encadrée de zellige.")
    licenses = [["Licence dans le manifeste", "Nombre de photos"]]
    licenses.extend([[escape(key), count] for key, count in sorted(Counter(row["license"] for row in manifest).items())])
    grid(licenses, [337, 130])
    p("Provenance et limites", "sub")
    p("Le manifeste et la fiche des données donnent les sources détail par détail. Les exemples de référence du catalogue de voisins conservent leur crédit. Le domaine est étroit et l’échantillon ne couvre pas l’ensemble de l’artisanat marocain.")

    start(3, "Adaptation de la base")
    p(f"La base figée est {escape(config['base_model'])}, révision {escape(config['base_revision'][:12])}. "
      "La LoRA ajoute une correction de faible rang aux projections d’attention du U-Net. Les latents et les embeddings des légendes sont calculés une fois à partir de la base. Seuls les paramètres de l’adaptation sont mis à jour.")
    p(f"Les matrices visées sont {escape(', '.join(config['target_modules']))}. Le taux d’apprentissage est {french(config['learning_rate'], 5)}. "
      f"Chaque rang repart de la même base avec la graine {config['seed']}. Les deux points enregistrés d’un même rang proviennent d’une seule trajectoire d’apprentissage.")
    ranks = [["Rang", "Checkpoint", "Paramètres ajustés", "Secondes¹", "VRAM²"]]
    for run in training["runs"]:
        for checkpoint in run["checkpoints"]:
            ranks.append([run["rank"], checkpoint["variant"], french(run["trainable_parameters"], 0),
                          french(checkpoint["seconds"]), french(checkpoint["peak_reserved_mib"], 1)])
    grid(ranks, [58, 100, 135, 80, 94])
    p("¹ Durée cumulée depuis le lancement du rang. ² Pic réservé par PyTorch en MiB.", "small")
    p(f"Préparation et apprentissage ont duré {french(training['seconds'])} s sur {escape(training['device'])}. "
      f"La base est chargée dans le type {escape(training['frozen_base_dtype'])}, l’adaptation dans le type {escape(training['trainable_dtype'])}.")

    start(4, "Respect des descriptions")
    p(f"Les {len(protocol['prompts'])} descriptions et {len(protocol['seeds'])} graines sont partagées par toutes les configurations. "
      f"L’inférence d’évaluation fixe {protocol['steps']} pas et l’intensité LoRA à {french(protocol['strength'], 1)}. "
      f"CLIP classe chaque description attendue parmi {evaluation['candidate_prompts']} textes, y compris les distracteurs.")
    alignment = [["Variante", "Images", "Cosinus", "Rang moy.", "Top 1 %", "Marge"]]
    for row in summary:
        alignment.append([row["variant"], row["images"], french(row["mean_prompt_cosine"], 4),
                          french(row["mean_prompt_rank"]), french(100 * float(row["top1_prompt_rate"]), 1),
                          french(row["mean_prompt_margin"], 4)])
    grid(alignment, [103, 63, 84, 82, 70, 65])
    p("La marge est le cosinus de l’invite attendue moins le cosinus de la meilleure autre invite. Les distracteurs incluent notamment des entrées de verre, une surface carrelée sans porte et des portails métalliques. Le classement renseigne davantage sur la séparation des descriptions proches qu’un cosinus isolé.")
    p("Limite de lecture", "sub")
    p("Un modèle peut obtenir un score élevé grâce à la porte et à son environnement tout en manquant une couleur, un motif ou le matériau attendu. La grille appariée permet de relire les différences par invite.")

    start(5, "Comparer les générations à graine fixe")
    figure("prompt_grid.png", 467, 467)
    p(f"Figure 1. Les colonnes comparent la base et les quatre LoRA. Chaque ligne garde la même invite et la graine {protocol['seeds'][0]}. La seconde graine est incluse dans les mesures quantitatives.", "small")
    p("Le balayage compare la force de l’adaptation et le maintien de l’invite sans changer le texte ou la graine entre colonnes. Les éléments architecturaux ajoutés peuvent être plausibles tout en s’écartant de la description.", "small")

    start(6, "Voisins et généralisation")
    neighbors = [["Variante", "Train moy.", "Test moy.", "Train max.", "Hash min.", "Copies"]]
    for row in summary:
        neighbors.append([row["variant"], french(row["mean_nearest_train_cosine"], 3), french(row["mean_nearest_test_cosine"], 3),
                          french(row["most_similar_train_cosine"], 3), row["min_train_hash_distance"], row["exact_train_matches"]])
    grid(neighbors, [105, 74, 74, 74, 74, 66])
    p(f"Le cosinus moyen du voisin d’entraînement pour une véritable image réservée est "
      f"{french(evaluation['heldout_to_train_mean_cosine'], 3)}. La distance minimale en bits du hachage "
      f"d’apparence complète le cosinus CLIP. Le nombre de correspondances exactes en pixels est de {copies}.", "small")
    figure("nearest_neighbors.png", 465, 303)
    p("Figure 2. Cas au cosinus maximal avec l’entraînement pour chaque variante, accompagné de son voisin et de son crédit.", "small")
    p("Un voisin proche peut partager un cadre, un matériau ou un motif récurrent. L’analyse visuelle et les contrôles de pixels et de hachage sont nécessaires pour interpréter cette similarité.", "small")

    start(7, "Coût, démonstration et portée")
    compute = [["Variante", "Latence médiane (s)", "Allouée (MiB)", "Réservée (MiB)"]]
    for row in summary:
        compute.append([row["variant"], french(float(row["median_generation_ms"]) / 1000),
                        french(row["max_allocated_vram_mib"], 1), french(row["max_reserved_vram_mib"], 1)])
    grid(compute, [101, 132, 117, 117])
    p(f"Les générations d’évaluation utilisent {escape(evaluation['generation_device'])}. Les embeddings CLIP sont calculés sur {escape(evaluation['scoring_device'])}. Les temps décrivent les paramètres du benchmark, indépendamment des réglages modifiables de la démonstration.")
    p("Reproduction locale", "sub")
    p("Les cinq notebooks couvrent la préparation des données, la référence de base, l’entraînement, l’évaluation et la comparaison. L’application locale s’ouvre avec <font face='Courier'>python -m demo.app</font>. Elle applique le même texte et la même graine à la base et à l’adaptation, puis permet de modifier l’intensité LoRA.")
    p("Portée", "sub")
    p("Les textes considérés et les photographies réservées forment un petit ensemble. Les distances et classements ne suffisent pas à conclure sur toutes les architectures ou sur une éventuelle mémorisation. Les exemples sont synthétiques et peuvent introduire des détails architecturaux plausibles mais inexacts.")
    p("Références", "sub")
    p('<link href="https://arxiv.org/abs/2106.09685">Hu et al., LoRA (2022)</link><br/>'
      '<link href="https://huggingface.co/segmind/tiny-sd">Segmind, fiche Tiny-SD</link><br/>'
      '<link href="https://proceedings.mlr.press/v139/radford21a.html">Radford et al., CLIP (2021)</link>', "small")

    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=46, rightMargin=46, topMargin=52,
                                 bottomMargin=54, title="Portes marocaines sculptées par LoRA", author="GenVis TP5")
    document.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "report/rapport_tp05.pdf")
    build(parser.parse_args().output)
