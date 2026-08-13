#Prepare Sentinel-2 scenes for the local cloud-masking workflow
#Raw and generated data are kept in the local `data` directory, which
#should not be committed to the repository


from pathlib import Path
import numpy as np

from ee_ipl_uv.sentinel_prepare import (
    clip_array_to_aoi,
    find_band_files,
    find_classification_mask,
    find_safe_products,
    load_aoi,
    mosaic_bands,
    read_classification_mask,
    resample_to_reference,
    stretch_to_uint8,
    write_band,
    write_multiband,
    write_rgb,
    mosaic_classification_masks,
    clip_multiband_array_to_aoi,
    resample_multiband_to_reference,
)


# Set this path to the directory containing the local Sentinel-2 data
# Large raw and processed datasets are intentionally kept outside the repository
DATA_ROOT = Path("/path/to/SentinelSeminarData")

SCENES_ROOT = DATA_ROOT / "Scenes"
OUTPUT_DIR = DATA_ROOT / "Processed"
TIME_SERIES_DIR = OUTPUT_DIR / "time_series"

EXAMPLES_DIR = Path(__file__).resolve().parent
AOI_PATH = EXAMPLES_DIR / "Landkreis_Wuerzburg.geojson"


def process_date(
    scene_dir: Path,
    aoi,
) -> None:
    acquisition_date = scene_dir.name

    print("\n" + "=" * 70)
    print(f"Processing acquisition date: {acquisition_date}")
    print(f"Scene directory: {scene_dir}")
    print("=" * 70)

    safe_products = find_safe_products(scene_dir)

    if len(safe_products) != 2:
        raise ValueError(
            f"Expected exactly 2 SAFE products in {scene_dir}, "
            f"but found {len(safe_products)}."
        )

    print(f"Found {len(safe_products)} SAFE products.")

    bands = [
        "B02",
        "B03",
        "B04",
        "B08",
        "B11",
        "B12",
    ]

    processed_bands = {}
    processed_profiles = {}

    # Collect the classification masks for both SAFE products
    classification_mask_paths = []

    for safe_product in safe_products:
        mask_path = find_classification_mask(safe_product)
        classification_mask_paths.append(mask_path)

        print(f"  SAFE: {safe_product.name}")
        print(f"  Classification mask: {mask_path}")

    # Mosaic the classification masks into one raster
    classification_mosaic, classification_mosaic_profile = (
        mosaic_classification_masks(
            classification_mask_paths
        )
    )

    # Clip the classification mosaic to the area of interest
    classification_clipped, classification_clipped_profile = (
        clip_multiband_array_to_aoi(
            array=classification_mosaic,
            profile=classification_mosaic_profile,
            aoi=aoi,
        )
    )

    # Mosaic and clip each required spectral band.
    for band_name in bands:
        print(f"\nProcessing {band_name}...")

        band_paths = []

        for safe_product in safe_products:
            band_files = find_band_files(safe_product)
            band_paths.append(band_files[band_name])

        mosaic, mosaic_profile = mosaic_bands(
            band_paths
        )

        clipped, clipped_profile = clip_array_to_aoi(
            array=mosaic,
            profile=mosaic_profile,
            aoi=aoi,
        )

        processed_bands[band_name] = clipped
        processed_profiles[band_name] = clipped_profile

        print(f"  Shape: {clipped.shape}")

    # Align the classification masks to the 10 m B02 grid
    classification_10m, classification_10m_profile = (
        resample_multiband_to_reference(
            source_array=classification_clipped,
            source_profile=classification_clipped_profile,
            reference_array=processed_bands["B02"],
            reference_profile=processed_profiles["B02"],
        )
    )

    # Resample the 20 m SWIR bands to the common 10 m grid
    for band_name in ["B11", "B12"]:
        resampled, resampled_profile = (
            resample_to_reference(
                source_array=processed_bands[band_name],
                source_profile=processed_profiles[band_name],
                reference_array=processed_bands["B02"],
                reference_profile=processed_profiles["B02"],
            )
        )

        processed_bands[band_name] = resampled
        processed_profiles[band_name] = resampled_profile

    # Append the official opaque-cloud and cirrus masks
    processed_bands["OPAQUE"] = classification_10m[0]
    processed_bands["CIRRUS"] = classification_10m[1]

    processed_profiles["OPAQUE"] = (
        classification_10m_profile
    )
    processed_profiles["CIRRUS"] = (
        classification_10m_profile
    )

    band_order = [
        "B02",
        "B03",
        "B04",
        "B08",
        "B11",
        "B12",
        "OPAQUE",
        "CIRRUS",
    ]

    TIME_SERIES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    multiband_output_path = (
        TIME_SERIES_DIR
        / f"sentinel_{acquisition_date}_multiband.tif"
    )

    write_multiband(
        output_path=multiband_output_path,
        bands=processed_bands,
        band_order=band_order,
        profile=processed_profiles["B02"],
    )

    print(
        f"\nWritten: {multiband_output_path}"
    )


def main() -> None:
    aoi = load_aoi(AOI_PATH)

    if not SCENES_ROOT.is_dir():
        raise FileNotFoundError(
            f"Scenes root does not exist: "
            f"{SCENES_ROOT}"
        )

    scene_dirs = sorted(
        path
        for path in SCENES_ROOT.iterdir()
        if path.is_dir()
    )

    if not scene_dirs:
        raise FileNotFoundError(
            f"No date directories found in "
            f"{SCENES_ROOT}"
        )

    print(
        f"Found {len(scene_dirs)} date directories."
    )
    print(f"AOI CRS: {aoi.crs}")

    for scene_dir in scene_dirs:
        try:
            process_date(
                scene_dir=scene_dir,
                aoi=aoi,
            )
        except Exception as error:
            print(
                f"\nERROR while processing "
                f"{scene_dir.name}: {error}"
            )
            raise

    print("\nAll acquisition dates processed.")
    print(f"Output directory: {TIME_SERIES_DIR}")


if __name__ == "__main__":
    main()