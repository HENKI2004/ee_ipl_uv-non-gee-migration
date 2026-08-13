#Verify that all prepared Sentinel-2 rasters share the same grid

from pathlib import Path
import rasterio

# Set this path to the directory containing the local Sentinel-2 data
DATA_ROOT = Path("/path/to/SentinelSeminarData")

TIME_SERIES_DIR = DATA_ROOT / "Processed" / "time_series"

reference = None

for tif in sorted(TIME_SERIES_DIR.glob("*.tif")):
    with rasterio.open(tif) as src:
        print(f"\n{tif.name}")
        print(f"  bands      : {src.count}")
        print(f"  shape      : {src.height} x {src.width}")
        print(f"  resolution : {src.res}")
        print(f"  crs        : {src.crs}")

        current = (
            src.width,
            src.height,
            src.transform,
            src.crs,
        )

        if reference is None:
            reference = current
        elif current != reference:
            raise ValueError(
                f"{tif.name} has a different grid!"
            )

print("\nAll rasters share the same grid.")