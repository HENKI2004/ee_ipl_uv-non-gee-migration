#Run and evaluate the local Sentinel-2 cloud-masking workflow
#Input and output paths are resolved relative to the repository so the
#script can be used without machine-specific path changes


from pathlib import Path
import csv

import numpy as np
import rasterio

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from ee_ipl_uv.local_multitemporal import LocalCloudMasking


# Set this path to the directory containing the local Sentinel-2 data
# Large raw and processed datasets are intentionally kept outside the repository
DATA_ROOT = Path("/path/to/SentinelSeminarData")

TIME_SERIES_DIR = DATA_ROOT / "Processed" / "time_series"
OUTPUT_DIR = DATA_ROOT / "Processed" / "cloud_masking"



def write_mask(
    output_path: Path,
    mask: np.ndarray,
    reference_path: Path,
) -> None:
    """Write a single-band mask using a reference raster profile."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(reference_path) as src:
        profile = src.profile.copy()

    profile.update(
        count=1,
        dtype=mask.dtype,
        compress="deflate",
        nodata=0,
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(mask, 1)


def evaluate_prediction(
    predicted_mask: np.ndarray,
    official_mask: np.ndarray,
    valid_mask: np.ndarray,
    label: str,
) -> dict:
    """
    Evaluate the predicted cloud mask against the official reference.

    Predicted mask:
        0 = clear
        1 = shadow
        2 = cloud

    Official Sentinel reference:
        0 = clear
        1 = cirrus
        2 = opaque cloud
    """
    prediction = predicted_mask[valid_mask] == 2

    if label == "all_clouds":
        truth = official_mask[valid_mask] > 0
    elif label == "opaque_only":
        truth = official_mask[valid_mask] == 2
    else:
        raise ValueError(
            "label must be 'all_clouds' or 'opaque_only'"
        )

    tp = int(np.sum(prediction & truth))
    fp = int(np.sum(prediction & ~truth))
    fn = int(np.sum(~prediction & truth))
    tn = int(np.sum(~prediction & ~truth))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn
        else 0.0
    )

    accuracy = (
        (tp + tn) / (tp + fp + fn + tn)
        if tp + fp + fn + tn
        else 0.0
    )

    return {
        "reference": label,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
        "predicted_cloud_fraction": float(np.mean(prediction)),
        "official_cloud_fraction": float(np.mean(truth)),
    }


def main() -> None:
    model = LocalCloudMasking(
        folder_path=TIME_SERIES_DIR,
        sat_system="sentinel",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Found {model.num_images} images.")

    for index, tif_path in enumerate(model.tif_files):
        print(index, Path(tif_path).name)

    # Background methods evaluated for Sentinel-2
    methods = [

        "linear",
        "percentile",
        "persistence",
    ]

    # Skip the first image because no earlier scene is available
    # Evaluate every scene that has at least one historical observation
    test_indices = list(range(1, model.num_images))

    all_results = []

    for method in methods:
        print("\n" + "#" * 70)
        print(f"METHOD: {method}")
        print("#" * 70)

        for image_index in test_indices:
            reference_path = Path(model.tif_files[image_index])

            print("\n" + "=" * 70)
            print(f"Processing: {reference_path.name}")
            print(f"Method:     {method}")
            print("=" * 70)

            real_rgb, predicted_mask, background_rgb = (
                model.compute_cloud_mask(
                    image_index=image_index,
                    method=method,
                    n_clusters=10,
                )
            )

            with rasterio.open(reference_path) as src:
                real_image_raw = src.read()

            official_mask = model.get_official_reference(
                real_image_raw
            )

           
            # Save visualization for report
            figure_dir = OUTPUT_DIR / "figures"
            figure_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            parts = reference_path.stem.split("_")

            if len(parts) > 1:
                date_string = parts[1]
            else:
                date_string = reference_path.stem

            # Reference mask:
            # 0 = clear, 1 = cirrus, 2 = opaque cloud
            reference_cmap = ListedColormap([
                "white",
                "lightskyblue",
                "red",
            ])

            # Predicted mask:
            # 0 = clear, 1 = shadow, 2 = cloud
            prediction_cmap = ListedColormap([
                "white",
                "dimgray",
                "darkorange",
            ])

            fig, axes = plt.subplots(
                2,
                2,
                figsize=(10, 10),
            )

            # Original RGB
            axes[0, 0].imshow(
                np.clip(real_rgb, 0, 1)
            )
            axes[0, 0].set_title("Original RGB")
            axes[0, 0].axis("off")

            # Predicted background
            axes[0, 1].imshow(
                np.clip(background_rgb, 0, 1)
            )
            axes[0, 1].set_title(
                f"Predicted Background ({method})"
            )
            axes[0, 1].axis("off")

            axes[1, 0].imshow(
                official_mask,
                cmap=reference_cmap,
                vmin=0,
                vmax=2,
                interpolation="nearest",
            )
            axes[1, 0].set_title("Reference Cloud Mask")
            axes[1, 0].axis("off")

            axes[1, 1].imshow(
                predicted_mask,
                cmap=prediction_cmap,
                vmin=0,
                vmax=2,
                interpolation="nearest",
            )
            axes[1, 1].set_title(
                f"Predicted Cloud Mask ({method})"
            )
            axes[1, 1].axis("off")

            fig.suptitle(
                f"Sentinel-2 Cloud Masking – {date_string}",
                fontsize=14,
            )

            plt.tight_layout(
                rect=(0, 0, 1, 0.96)
            )

            figure_path = (
                figure_dir
                / f"{date_string}_{method}_comparison.png"
            )

            plt.savefig(
                figure_path,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close(fig)

            print(
                f"Saved report figure: {figure_path}"
            )

            # Ignore pixels outside the area of interest
            valid_mask = real_image_raw[0] > 0

            result_all = evaluate_prediction(
                predicted_mask=predicted_mask,
                official_mask=official_mask,
                valid_mask=valid_mask,
                label="all_clouds",
            )

            result_opaque = evaluate_prediction(
                predicted_mask=predicted_mask,
                official_mask=official_mask,
                valid_mask=valid_mask,
                label="opaque_only",
            )

            parts = reference_path.stem.split("_")
            date_string = parts[1] if len(parts) > 1 else reference_path.stem

            for result in (result_all, result_opaque):
                result["date"] = date_string
                result["method"] = method
                result["n_clusters"] = 10
                all_results.append(result)

                print(f"\nReference: {result['reference']}")
                print(f"Precision: {result['precision']:.4f}")
                print(f"Recall:    {result['recall']:.4f}")
                print(f"F1-score:  {result['f1']:.4f}")
                print(f"IoU:       {result['iou']:.4f}")
                print(f"Accuracy:  {result['accuracy']:.4f}")
                print(
                    "Predicted cloud fraction: "
                    f"{result['predicted_cloud_fraction']:.4f}"
                )
                print(
                    "Official cloud fraction:  "
                    f"{result['official_cloud_fraction']:.4f}"
                )

    results_path = OUTPUT_DIR / "sentinel_method_comparison.csv"

    fieldnames = [
        "date",
        "method",
        "n_clusters",
        "reference",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1",
        "iou",
        "accuracy",
        "predicted_cloud_fraction",
        "official_cloud_fraction",
    ]

    with open(
        results_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print("\n" + "=" * 70)
    print(f"Evaluation written to: {results_path}")
    print(f"Number of result rows: {len(all_results)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
