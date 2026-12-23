"""Screen generated DermaMNIST images against the official real splits."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.dataset import CLASS_NAMES, DEFAULT_PATH, load_split


METHODS = ("cvae", "gan")
RARE_CLASS = 3
QUERY_FIELDS = (
    "query_type", "sample_index", "class_id", "class_name", "image_sha256",
    "nearest_train_index", "nearest_train_class", "nearest_train_distance",
    "nearest_validation_index", "nearest_validation_class", "nearest_validation_distance",
    "exact_train_match", "exact_train_index", "exact_train_flip_match", "exact_train_flip_index",
    "below_validation_p05",
)


def image_features(images):
    """Embed aligned color at two scales and local luminance gradients."""
    features = []
    for array in images:
        image = Image.fromarray(array)
        coarse = np.asarray(image.resize((8, 8), Image.Resampling.BOX), dtype=np.float32) / 255
        fine = np.asarray(image.resize((16, 16), Image.Resampling.BOX), dtype=np.float32) / 255
        gray = fine @ np.array((0.299, 0.587, 0.114), dtype=np.float32)
        dx = np.diff(gray, axis=1, prepend=gray[:, :1])
        dy = np.diff(gray, axis=0, prepend=gray[:1, :])
        edges = np.hypot(dx, dy)
        blocks = [coarse, fine, edges]
        features.append(np.concatenate([x.ravel() / np.sqrt(x.size * len(blocks)) for x in blocks]))
    return np.asarray(features, dtype=np.float32)


def nearest_neighbors(queries, references, batch_size=128):
    """Return exact nearest reference indices and Euclidean feature distances."""
    ref_norm = np.einsum("ij,ij->i", references, references)
    best_indices = []
    best_distances = []
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        distances = np.einsum("ij,ij->i", batch, batch)[:, None] + ref_norm
        distances -= 2 * (batch @ references.T)
        indexes = distances.argmin(axis=1)
        best_indices.append(indexes)
        differences = batch - references[indexes]
        best_distances.append(np.linalg.norm(differences, axis=1))
    return np.concatenate(best_indices), np.concatenate(best_distances)


def image_digest(image):
    return sha256(image.tobytes()).hexdigest()


def audit_rows(kind, images, labels, train_labels, validation_labels, train_matches,
               validation_matches, train_digests, threshold):
    train_indices, train_distances = train_matches
    rows = []
    for index, image in enumerate(images):
        digest = image_digest(image)
        exact_train_index = train_digests.get(digest)
        flipped_train_index = None
        if exact_train_index is None:
            flipped_train_index = train_digests.get(image_digest(image[:, ::-1]))
        train_index = int(train_indices[index])
        label = int(labels[index])
        train_distance = float(train_distances[index])
        row = {"query_type": kind, "sample_index": index, "class_id": label,
               "class_name": CLASS_NAMES[label], "image_sha256": digest,
               "nearest_train_index": train_index, "nearest_train_class": int(train_labels[train_index]),
               "nearest_train_distance": train_distance, "exact_train_match": exact_train_index is not None,
               "exact_train_index": exact_train_index, "exact_train_flip_match": flipped_train_index is not None,
               "exact_train_flip_index": flipped_train_index,
               "below_validation_p05": train_distance < threshold}
        if validation_matches is not None:
            validation_indices, validation_distances = validation_matches
            validation_index = int(validation_indices[index])
            row.update(nearest_validation_index=validation_index,
                       nearest_validation_class=int(validation_labels[validation_index]),
                       nearest_validation_distance=float(validation_distances[index]))
        rows.append(row)
    return rows


def summarize(rows, threshold):
    summary = []
    for kind in ("real_validation", *METHODS):
        for label in ("all", *range(len(CLASS_NAMES))):
            selected = [row for row in rows if row["query_type"] == kind
                        and (label == "all" or row["class_id"] == label)]
            if not selected:
                continue
            distances = [row["nearest_train_distance"] for row in selected]
            p05, median, p95 = np.quantile(distances, (0.05, 0.5, 0.95))
            close = sum(row["below_validation_p05"] for row in selected)
            summary.append({"query_type": kind, "class_id": label,
                            "class_name": "all classes" if label == "all" else CLASS_NAMES[label],
                            "n": len(selected), "exact_train_matches": sum(row["exact_train_match"] for row in selected),
                            "exact_train_flip_matches": sum(row["exact_train_flip_match"] for row in selected),
                            "close_matches": close, "close_rate": close / len(selected),
                            "nearest_train_min": min(distances), "nearest_train_p05": float(p05),
                            "nearest_train_median": float(median), "nearest_train_p95": float(p95),
                            "real_validation_p05_threshold": threshold})
    return summary


def review_grid(output, rows, image_sets, train_images, validation_images):
    selected_rows = []
    for kind in (*METHODS, "real_validation"):
        ranked = sorted((row for row in rows if row["query_type"] == kind),
                        key=lambda row: (not (row["exact_train_match"] or row["exact_train_flip_match"]),
                                         row["nearest_train_distance"]))
        selected = ranked[:2]
        rare = next((row for row in ranked if row["class_id"] == RARE_CLASS and row not in selected), None)
        if rare is not None:
            selected.append(rare)
        selected_rows.extend(selected)

    chart = Image.new("RGB", (640, 98 + 100 * len(selected_rows)), "#ffffff")
    draw = ImageDraw.Draw(chart)
    draw.text((12, 8), "DermaMNIST 64 copy audit", fill="#102631")
    draw.text((12, 26), "Closest pairs and a dermatofibroma example per group", fill="#384952")
    draw.text((12, 44), "Real references: MedMNIST+ / HAM10000, CC BY-NC 4.0", fill="#384952")
    for x, title in ((12, "Query"), (181, "Query image"), (326, "Real train neighbor"), (480, "Real validation neighbor")):
        draw.text((x, 70), title, fill="#102631")

    for position, row in enumerate(selected_rows):
        kind = row["query_type"]
        index = row["sample_index"]
        neighbor = row["nearest_train_index"]
        validation_index = row.get("nearest_validation_index")
        y = 91 + position * 100
        if position % 2 == 0:
            draw.rectangle((0, y, chart.width, y + 99), fill="#f0f5f6")
        query_title = "Real validation" if kind == "real_validation" else f"{kind.upper()} synthetic"
        draw.text((12, y + 6), f"{query_title} #{index}", fill="#102631")
        draw.text((12, y + 25), f"Class {row['class_id']}", fill="#102631")
        if row["exact_train_match"]:
            draw.text((12, y + 47), "Exact train match", fill="#982512")
        elif row["exact_train_flip_match"]:
            draw.text((12, y + 47), f"Flipped train #{row['exact_train_flip_index']}", fill="#982512")
        chart.paste(Image.fromarray(image_sets[kind][index]), (181, y + 4))
        chart.paste(Image.fromarray(train_images[neighbor]), (326, y + 4))
        draw.text((326, y + 73), f"#{neighbor} d={row['nearest_train_distance']:.4f}", fill="#102631")
        if validation_index is not None:
            chart.paste(Image.fromarray(validation_images[validation_index]), (480, y + 4))
            draw.text((480, y + 73), f"#{validation_index} d={row['nearest_validation_distance']:.4f}", fill="#102631")
    chart.save(output)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_audit(data_path, synthetic_path, output):
    train_images, train_labels = load_split("train", data_path)
    validation_images, validation_labels = load_split("validation", data_path)
    train_features = image_features(train_images)
    validation_features = image_features(validation_images)
    train_digests = {image_digest(image): index for index, image in enumerate(train_images)}
    reference_matches = nearest_neighbors(validation_features, train_features)
    threshold = float(np.quantile(reference_matches[1], 0.05))
    rows = audit_rows("real_validation", validation_images, validation_labels, train_labels,
                      validation_labels, reference_matches, None, train_digests, threshold)
    image_sets = {"real_validation": validation_images}
    with np.load(synthetic_path, allow_pickle=False) as synthetic:
        for method in METHODS:
            images = synthetic[f"{method}_images"]
            labels = synthetic[f"{method}_labels"].ravel()
            if (images.dtype != np.uint8 or images.shape != (len(labels), 64, 64, 3) or not len(labels)
                    or not np.issubdtype(labels.dtype, np.integer)
                    or not ((0 <= labels) & (labels < len(CLASS_NAMES))).all()):
                raise ValueError(f"Unexpected generated images or labels for {method}")
            features = image_features(images)
            train_matches = nearest_neighbors(features, train_features)
            validation_matches = nearest_neighbors(features, validation_features)
            rows.extend(audit_rows(method, images, labels, train_labels, validation_labels, train_matches,
                                   validation_matches, train_digests, threshold))
            image_sets[method] = images

    summary = summarize(rows, threshold)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "nearest_neighbors.csv", rows, QUERY_FIELDS)
    write_csv(output / "summary.csv", summary, summary[0])
    review_grid(output / "nearest_neighbors.png", rows, image_sets, train_images, validation_images)
    for row in summary:
        if row["class_id"] == "all":
            print(f"{row['query_type']}: {row['exact_train_matches']} exact train matches, "
                  f"{row['exact_train_flip_matches']} exact flipped train matches, "
                  f"{row['close_matches']}/{row['n']} below validation p05 ({threshold:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--synthetic", type=Path, default=Path("data/raw/synthetic.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/copy_audit"))
    args = parser.parse_args()
    run_audit(args.data, args.synthetic, args.output)
