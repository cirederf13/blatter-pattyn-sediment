"""Copernicus GLO-30 DEM (ESA, public, AWS open data), tile N45 E007, resampled onto the LV95 grids of fetch_swissalti.py.
It is used only where swissALTI3D has no data (Italy).  Writes data/swiss/copernicus_25m_<area>.npz."""
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
import blatter_flow as bf
URL = 'https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N45_00_E007_00_DEM/Copernicus_DSM_COG_10_N45_00_E007_00_DEM.tif'
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', AWS_NO_SIGN_REQUEST='YES'):
    with rasterio.open(URL) as src:
        for name, rs in (('gorner', 25), ('arolla5', 5)):
            g = np.load(bf._HERE / 'data' / 'swiss' / f'swissalti_{rs}m_{name}.npz'); ny, nx = g['dem'].shape
            dst = np.full((ny, nx), np.nan, 'float32')
            reproject(rasterio.band(src, 1), dst, dst_transform=from_origin(float(g['x0']), float(g['y1']), float(rs), float(rs)), dst_crs='EPSG:2056',
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
            sw = g['dem']; both = np.isfinite(sw) & np.isfinite(dst)
            print(name, 'valid cells', np.isfinite(dst).mean().round(2), 'mean (Swiss - Copernicus) where both:', np.nanmean(sw[both] - dst[both]).round(1), 'm, rms', np.sqrt(np.nanmean((sw[both] - dst[both]) ** 2)).round(1))
            np.savez_compressed(bf._HERE / 'data' / 'swiss' / f'copernicus_{rs}m_{name}.npz', dem=dst, x0=g['x0'], y1=g['y1'], res=float(rs))
