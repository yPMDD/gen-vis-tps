"""Write the seven-page TP6 report from the measured runs."""

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer


def main():
    results = Path("results")
    shapes = json.loads((results / "shapes.json").read_text())
    scene = json.loads((results / "scene.json").read_text())
    full, small = (scene["summary"][name] for name in ("full", "compressed"))
    delta = 100 * (1 - small["bytes"] / full["bytes"])
    pages = [
        ("Deux expériences de vision 3D", [
            "Nous évaluons la génération de chaises et de tables sous forme de nuages de points, puis la reconstruction d’une scène photographiée par projection de gaussiennes.",
            f"La compression réduit la taille de la scène de {delta:.1f} %. Le PSNR moyen passe de {full['psnr_db']:.2f} à {small['psnr_db']:.2f} dB sur sept vues réservées.",
        ], None),
        ("Données et partitions", [
            "ModelNet10 fournit 850 objets indépendants. Le protocole sélectionne 350 objets par catégorie dans la partition officielle d’apprentissage et 75 par catégorie dans la partition officielle de test. Les surfaces sont échantillonnées à 1 024 points et normalisées.",
            "La séquence T-Rex de LLFF remplace la prise de vue par smartphone. Les 55 vues étalonnées comprennent 48 vues d’apprentissage et sept vues de test, choisies tous les huit fichiers. Le manifeste de vues conserve les poses et paramètres optiques.",
            "La calibration COLMAP est fournie avec les données. Elle utilise la séquence complète. Les pixels de test sont réservés pour l’évaluation du rendu.",
        ], None),
        ("Génération de nuages de points", [
            "L’encodeur effectue un maximum sur les caractéristiques des points. Un latent de dimension 32 et une classe conditionnent un décodeur de 1 024 coordonnées 3D. L’objectif associe Chamfer symétrique et pénalité KL.",
            *[f"{name.title()} · Chamfer minimum moyen {metrics['nearest_heldout_chamfer']:.4f}. "
              f"Couverture {metrics['heldout_coverage']:.1%}. Diversité par distance entre paires "
              f"{metrics['generated_pair_chamfer']:.4f}." for name, metrics in shapes["categories"].items()],
            "La couverture est la proportion des références distinctes désignées comme meilleur voisin. Elle dépend du nombre de tirages, limité à 32 par catégorie ici.",
        ], ("shape_gallery.png", 480, 240)),
        ("Reconstruction gaussienne", [
            "La scène est initialisée à partir de points observés dans au moins trois vues d’apprentissage. Les couleurs initiales sont lues dans les vues d’apprentissage.",
            "Le rendu projette les covariances 3D sur l’image et compose les opacités dans l’ordre de profondeur. Les positions, échelles, couleurs et opacités sont ajustées par descente de gradient sur les pixels.",
            f"L’ajustement utilise {scene['run']['steps']} pas à 160 × 120 pixels. La mémoire réservée atteint "
            f"{scene['run']['peak_reserved_mib']:.0f} Mio et l’ajustement dure {scene['run']['seconds']:.1f} secondes.",
        ], None),
        ("Compression et rendu réservé", [
            "La compression sélectionne 65 % des gaussiennes selon leur opacité et leur échelle, puis enregistre les paramètres en précision FP16 dans une archive compressée.",
            *[f"{label} · {data['splats']:.0f} gaussiennes, {data['bytes']:.0f} octets, {data['psnr_db']:.2f} dB, "
              f"{data['fps']:.1f} images/s et {data['peak_allocated_mib']:.0f} Mio alloués au maximum."
              for label, data in (("Complète", full), ("Compressée", small))],
            "Les deux variantes produisent les mêmes vues réservées avec la même résolution et le même moteur de rendu. L’image centrale montre un exemple du jeu de test.",
        ], ("scene_comparison.png", 480, 143)),
        ("Démonstration et limites", [
            "Le visualiseur permet de sélectionner et de faire pivoter un nuage généré. Le parcours vidéo de la scène compressée suit les caméras fournies.",
            "Les nuages ne portent pas de maillage, de texture ou de garantie de continuité. Un bon score de Chamfer peut coexister avec des pieds ou des dossiers incomplets.",
            "La scène est orientée vers l’avant et le rendu est basse résolution. Le modèle emploie des couleurs constantes par gaussienne, une géométrie à échelles diagonales et un nombre fixe de primitives.",
        ], None),
        ("Reproduction et références", [
            "Les scripts, partitions, graines et tableaux sont livrés avec le rapport. Les entrées volumineuses et les poids restent locaux et sont régénérables.",
            '<link href="https://modelnet.cs.princeton.edu/download.html">Wu et al., Princeton ModelNet</link>',
            '<link href="https://bmild.github.io/llff/">Mildenhall et al., Local Light Field Fusion</link>',
            '<link href="https://arxiv.org/abs/2308.04079">Kerbl et al., 3D Gaussian Splatting</link>',
            "Les rendus T-Rex utilisent la séquence distribuée sous CC BY 3.0. Les mesures ont été vérifiées sur le GPU local. Un lancement hébergé reste à vérifier.",
        ], None),
    ]
    ink = colors.HexColor("#192a35")
    accent = colors.HexColor("#2b665d")
    title = ParagraphStyle("title", fontName="Times-Roman", fontSize=32, leading=36, textColor=ink, spaceAfter=22)
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=17, textColor=ink, spaceAfter=14)
    kicker = ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=accent, spaceAfter=15)
    flow = []
    for index, (heading, paragraphs, figure) in enumerate(pages):
        if index:
            flow.append(PageBreak())
        flow.extend([Paragraph("GENVIS / TP6", kicker), Paragraph(heading, title)])
        flow.extend(Paragraph(content, body) for content in paragraphs)
        if figure:
            name, width, height = figure
            flow.extend([Spacer(1, 12), Image(str(results / name), width=width, height=height)])

    def footer(canvas, document):
        canvas.setStrokeColor(accent)
        canvas.line(50, 46, A4[0] - 50, 46)
        canvas.setFillColor(ink)
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(A4[0] - 50, 30, str(document.page))

    pdf = SimpleDocTemplate("report/rapport_tp06.pdf", pagesize=A4, leftMargin=50, rightMargin=50,
                            title="Génération et reconstruction 3D", author="GenVis TP6")
    pdf.build(flow, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    main()
