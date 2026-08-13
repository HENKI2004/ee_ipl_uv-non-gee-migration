from pathlib import Path
import numpy as np
import rasterio
from rasterio.merge import merge
import geopandas as gpd
from rasterio.io import MemoryFile
from rasterio.mask import mask
from rasterio.warp import reproject, Resampling



REQUIRED_BANDS = {
    "B02": ("R10m", "*_B02_10m.jp2"),
    "B03": ("R10m", "*_B03_10m.jp2"),
    "B04": ("R10m", "*_B04_10m.jp2"),
    "B08": ("R10m", "*_B08_10m.jp2"),
    "B11": ("R20m", "*_B11_20m.jp2"),
    "B12": ("R20m", "*_B12_20m.jp2"),
}


def find_safe_products(scene_dir: str | Path) -> list[Path]:
    """
    Find all Sentinel-2 SAFE products inside a scene directory.

    Parameters
    ----------
    scene_dir:
        Directory containing one or more Sentinel-2 .SAFE products.

    Returns
    -------
    list[Path]
        Sorted list of SAFE product directories.
    """
    scene_dir = Path(scene_dir).expanduser().resolve()

    if not scene_dir.exists():
        raise FileNotFoundError(f"Scene directory does not exist: {scene_dir}")

    safe_products = sorted(scene_dir.glob("*.SAFE"))

    if not safe_products:
        raise FileNotFoundError(
            f"No .SAFE products found in scene directory: {scene_dir}"
        )

    return safe_products


def find_granule_dir(safe_product: str | Path) -> Path:
    """
    Find the granule directory inside a Sentinel-2 SAFE product.
    """
    safe_product = Path(safe_product)

    granule_dirs = [
        path
        for path in (safe_product / "GRANULE").iterdir()
        if path.is_dir()
    ]

    if len(granule_dirs) != 1:
        raise RuntimeError(
            f"Expected exactly one granule in {safe_product}, "
            f"but found {len(granule_dirs)}."
        )

    return granule_dirs[0]


def find_band_files(safe_product: str | Path) -> dict[str, Path]:
    """
    Find the required Sentinel-2 spectral band files in one SAFE product.
    """
    safe_product = Path(safe_product)
    granule_dir = find_granule_dir(safe_product)

    band_files: dict[str, Path] = {}

    for band_name, (resolution_dir, pattern) in REQUIRED_BANDS.items():
        search_dir = granule_dir / "IMG_DATA" / resolution_dir
        matches = list(search_dir.glob(pattern))

        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one file for {band_name} in {search_dir}, "
                f"but found {len(matches)}."
            )

        band_files[band_name] = matches[0]

    mask_file = granule_dir / "QI_DATA" / "MSK_CLASSI_B00.jp2"

    if not mask_file.exists():
        raise FileNotFoundError(
            f"Cloud classification mask not found: {mask_file}"
        )

    band_files["MSK_CLASSI"] = mask_file

    return band_files

def read_band(path: Path) -> tuple[np.ndarray, dict]:
    """
    Read a single raster band from a JP2 or GeoTIFF file.

    Parameters
    ----------
    path:
        Path to the raster file.

    Returns
    -------
    array:
        Two-dimensional NumPy array containing the pixel values.
    profile:
        Rasterio metadata profile, including CRS, transform and resolution.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Raster file not found: {path}")

    with rasterio.open(path) as src:
        if src.count != 1:
            raise ValueError(
                f"Expected a single-band raster, but {path.name} "
                f"contains {src.count} bands."
            )

        array = src.read(1)
        profile = src.profile.copy()

    return array, profile

def mosaic_bands(paths: list[Path]) -> tuple[np.ndarray, dict]:
    """
    Mosaic multiple single-band rasters.

    Parameters
    ----------
    paths:
        Paths to raster files that should be merged.

    Returns
    -------
    mosaic:
        Two-dimensional NumPy array containing the merged raster.
    profile:
        Updated Rasterio profile for the mosaic.
    """
    if not paths:
        raise ValueError("No raster paths were provided.")

    datasets = []

    try:
        for path in paths:
            path = Path(path)

            if not path.is_file():
                raise FileNotFoundError(f"Raster file not found: {path}")

            datasets.append(rasterio.open(path))

        mosaic_3d, transform = merge(datasets)

        # merge() returns shape: (bands, rows, columns)
        mosaic = mosaic_3d[0]

        profile = datasets[0].profile.copy()
        profile.update(
            height=mosaic.shape[0],
            width=mosaic.shape[1],
            transform=transform,
            count=1,
        )

    finally:
        for dataset in datasets:
            dataset.close()

    return mosaic, profile

def write_band(
    output_path: Path,
    array: np.ndarray,
    profile: dict,
) -> None:
    """
    Write a two-dimensional raster array to a single-band GeoTIFF.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if array.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional array, got shape {array.shape}."
        )

    output_profile = profile.copy()
    output_profile.update(
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=array.dtype,
        compress="deflate",
    )

    with rasterio.open(output_path, "w", **output_profile) as dst:
        dst.write(array, 1)

def load_aoi(path: Path):
    """
    Load the area of interest (AOI) from a GeoJSON or Shapefile.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    gdf = gpd.read_file(path)

    if gdf.empty:
        raise ValueError("AOI contains no geometries.")

    return gdf

def clip_array_to_aoi(
    array: np.ndarray,
    profile: dict,
    aoi: gpd.GeoDataFrame,
) -> tuple[np.ndarray, dict]:
    """
    Clip a two-dimensional raster array to an AOI.

    The AOI is automatically reprojected to the raster CRS.
    """
    if array.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional array, got shape {array.shape}."
        )

    raster_crs = profile.get("crs")

    if raster_crs is None:
        raise ValueError("Raster profile contains no CRS.")

    if aoi.crs is None:
        raise ValueError("AOI contains no CRS.")

    aoi_projected = aoi.to_crs(raster_crs)

    temporary_profile = profile.copy()
    temporary_profile.update(
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=array.dtype,
    )

    with MemoryFile() as memory_file:
        with memory_file.open(**temporary_profile) as dataset:
            dataset.write(array, 1)

            clipped_3d, clipped_transform = mask(
                dataset,
                aoi_projected.geometry,
                crop=True,
                nodata=0,
            )

    clipped = clipped_3d[0]

    clipped_profile = profile.copy()
    clipped_profile.update(
        height=clipped.shape[0],
        width=clipped.shape[1],
        transform=clipped_transform,
        count=1,
        nodata=0,
    )

    return clipped, clipped_profile

def write_rgb(
    output_path: Path,
    red: np.ndarray,
    green: np.ndarray,
    blue: np.ndarray,
    profile: dict,
) -> None:
    if not (red.shape == green.shape == blue.shape):
        raise ValueError("RGB arrays must have identical shapes.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_profile = profile.copy()
    output_profile.update(
        driver="GTiff",
        height=red.shape[0],
        width=red.shape[1],
        count=3,
        dtype=red.dtype,
        nodata=0,
        compress="deflate",
    )

    with rasterio.open(output_path, "w", **output_profile) as dst:
        dst.write(red, 1)
        dst.write(green, 2)
        dst.write(blue, 3)

def stretch_to_uint8(array: np.ndarray) -> np.ndarray:
    """
    Stretch valid pixels between the 2nd and 98th percentiles to 0–255.
    """
    valid = array[array > 0]

    if valid.size == 0:
        return np.zeros(array.shape, dtype=np.uint8)

    lower = np.percentile(valid, 2)
    upper = np.percentile(valid, 98)

    if upper <= lower:
        return np.zeros(array.shape, dtype=np.uint8)

    stretched = (
        array.astype(np.float32) - lower
    ) / (upper - lower)

    stretched = np.clip(stretched, 0, 1)
    stretched = stretched * 255

    stretched[array == 0] = 0

    return stretched.astype(np.uint8)


def resample_to_reference(
    source_array: np.ndarray,
    source_profile: dict,
    reference_array: np.ndarray,
    reference_profile: dict,
) -> tuple[np.ndarray, dict]:
    """
    Resample a raster array to the grid of a reference raster.
    """
    destination = np.zeros(
        reference_array.shape,
        dtype=source_array.dtype,
    )

    reproject(
        source=source_array,
        destination=destination,
        src_transform=source_profile["transform"],
        src_crs=source_profile["crs"],
        dst_transform=reference_profile["transform"],
        dst_crs=reference_profile["crs"],
        dst_width=reference_array.shape[1],
        dst_height=reference_array.shape[0],
        resampling=Resampling.bilinear,
        src_nodata=0,
        dst_nodata=0,
    )

    output_profile = source_profile.copy()
    output_profile.update(
        height=reference_array.shape[0],
        width=reference_array.shape[1],
        transform=reference_profile["transform"],
        crs=reference_profile["crs"],
        nodata=0,
    )

    return destination, output_profile


def write_multiband(
    output_path: Path,
    bands: dict[str, np.ndarray],
    band_order: list[str],
    profile: dict,
) -> None:
    """
    Write several equally aligned arrays to one multiband GeoTIFF.
    """
    if not band_order:
        raise ValueError("band_order must not be empty.")

    reference_shape = bands[band_order[0]].shape

    for band_name in band_order:
        if band_name not in bands:
            raise KeyError(f"Missing band: {band_name}")

        if bands[band_name].shape != reference_shape:
            raise ValueError(
                f"Band {band_name} has shape {bands[band_name].shape}, "
                f"expected {reference_shape}."
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_profile = profile.copy()
    output_profile.update(
        driver="GTiff",
        height=reference_shape[0],
        width=reference_shape[1],
        count=len(band_order),
        dtype=bands[band_order[0]].dtype,
        nodata=0,
        compress="deflate",
    )

    with rasterio.open(output_path, "w", **output_profile) as dataset:
        for index, band_name in enumerate(band_order, start=1):
            dataset.write(bands[band_name], index)
            dataset.set_band_description(index, band_name)


def find_classification_mask(safe_product: Path) -> Path:
    """
    Find the MSK_CLASSI_B00.jp2 file inside a SAFE product.
    """
    granule_dir = find_granule_dir(safe_product)
    mask_paths = list(
        granule_dir.glob("QI_DATA/MSK_CLASSI_B00.jp2")
    )

    if len(mask_paths) != 1:
        raise FileNotFoundError(
            f"Expected exactly one MSK_CLASSI_B00.jp2 in "
            f"{safe_product}, found {len(mask_paths)}."
        )

    return mask_paths[0]

def read_classification_mask(
    path: Path,
) -> tuple[np.ndarray, dict]:
    """
    Read all layers of MSK_CLASSI_B00.jp2.
    """
    with rasterio.open(path) as dataset:
        mask = dataset.read()
        profile = dataset.profile.copy()

    return mask, profile

def mosaic_classification_masks(
    paths: list[Path],
) -> tuple[np.ndarray, dict]:
    """
    Mosaic multiband MSK_CLASSI_B00 files.

    Returns an array with shape:
        (mask bands, height, width)
    """
    if not paths:
        raise ValueError("No classification mask paths provided.")

    datasets = []

    try:
        datasets = [rasterio.open(path) for path in paths]

        mosaic, transform = merge(
            datasets,
            indexes=[1, 2, 3],
            nodata=0,
        )

        profile = datasets[0].profile.copy()
        profile.update(
            height=mosaic.shape[1],
            width=mosaic.shape[2],
            transform=transform,
            count=mosaic.shape[0],
            dtype=mosaic.dtype,
            nodata=0,
        )

        return mosaic, profile

    finally:
        for dataset in datasets:
            dataset.close()

def clip_multiband_array_to_aoi(
    array: np.ndarray,
    profile: dict,
    aoi,
) -> tuple[np.ndarray, dict]:
    """
    Clip a multiband raster array to an AOI.

    Expected array shape:
        (bands, height, width)
    """
    if array.ndim != 3:
        raise ValueError(
            "Expected a three-dimensional array with shape "
            "(bands, height, width)."
        )

    aoi_projected = aoi.to_crs(profile["crs"])

    memory_profile = profile.copy()
    memory_profile.update(
        count=array.shape[0],
        height=array.shape[1],
        width=array.shape[2],
        dtype=array.dtype,
    )

    with MemoryFile() as memory_file:
        with memory_file.open(**memory_profile) as dataset:
            dataset.write(array)

            clipped, clipped_transform = mask(
                dataset,
                aoi_projected.geometry,
                crop=True,
                filled=True,
                nodata=0,
            )

    clipped_profile = memory_profile.copy()
    clipped_profile.update(
        height=clipped.shape[1],
        width=clipped.shape[2],
        transform=clipped_transform,
        count=clipped.shape[0],
        nodata=0,
    )

    return clipped, clipped_profile

def resample_multiband_to_reference(
    source_array: np.ndarray,
    source_profile: dict,
    reference_array: np.ndarray,
    reference_profile: dict,
) -> tuple[np.ndarray, dict]:
    """
    Resample a multiband raster to the exact grid of a reference raster.

    Uses nearest-neighbour resampling, which is appropriate for
    classification masks.
    """
    if source_array.ndim != 3:
        raise ValueError(
            "Expected source_array with shape "
            "(bands, height, width)."
        )

    destination = np.zeros(
        (
            source_array.shape[0],
            reference_array.shape[0],
            reference_array.shape[1],
        ),
        dtype=source_array.dtype,
    )

    for band_index in range(source_array.shape[0]):
        reproject(
            source=source_array[band_index],
            destination=destination[band_index],
            src_transform=source_profile["transform"],
            src_crs=source_profile["crs"],
            dst_transform=reference_profile["transform"],
            dst_crs=reference_profile["crs"],
            resampling=Resampling.nearest,
            src_nodata=0,
            dst_nodata=0,
        )

    destination_profile = source_profile.copy()
    destination_profile.update(
        height=reference_array.shape[0],
        width=reference_array.shape[1],
        transform=reference_profile["transform"],
        crs=reference_profile["crs"],
        count=source_array.shape[0],
        dtype=source_array.dtype,
        nodata=0,
    )

    return destination, destination_profile