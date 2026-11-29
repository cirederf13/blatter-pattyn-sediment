"""Download swissALTI3D (swisstopo, 2019 edition, 2 m) over the Gornergletscher and Haut Glacier d'Arolla areas, resampled by reading
the cloud-optimised GeoTIFF tiles at reduced resolution (25 m for Gornergletscher, 5 m for the small Haut Glacier d'Arolla).
Writes data/swiss/swissalti_<res>m_<area>.npz (EPSG:2056)."""
import json, urllib.request, numpy as np, rasterio
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
import blatter_flow as bf
STAC = 'https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items'
AREAS = {'gorner': ((2619500, 1082500, 2636000, 1094500), 25),     # LV95 E_min, N_min, E_max, N_max, resolution (m)
         'arolla': ((2597000, 1087000, 2610000, 1096000), 25),
         'arolla5': ((2604000, 1088000, 2610000, 1093500), 5)}
def tiles(bbox):
    t = Transformer.from_crs(2056, 4326, always_xy=True)
    (lo0, la0), (lo1, la1) = t.transform(bbox[0], bbox[1]), t.transform(bbox[2], bbox[3])
    out = {}; url = f'{STAC}?bbox={lo0},{la0},{lo1},{la1}&limit=100'
    while url:
        d = json.load(urllib.request.urlopen(url, timeout=60))
        for f in d['features']:
            if '_2019_' not in f['id']: continue
            a = [v['href'] for k, v in f['assets'].items() if k.endswith('_2_2056_5728.tif')]
            if a: out[f['id']] = a[0]
        url = next((l['href'] for l in d['links'] if l['rel'] == 'next'), None)
    return out
def read(args):
    id_, href, npx = args
    e, n = (int(s) for s in id_.split('_')[-1].split('-'))
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
        with rasterio.open(href) as r:
            z = r.read(1, out_shape=(npx, npx), resampling=rasterio.enums.Resampling.average).astype('float32')
            nd = r.nodata
    if nd is not None: z[z == nd] = np.nan
    return e, n, z
for name, (bb, rs) in AREAS.items():
    npx = 1000 // rs
    T = tiles(bb); print(name, len(T), 'tiles', flush=True)
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(read, [(k, v, npx) for k, v in T.items()]))
    es = [r[0] for r in res]; ns = [r[1] for r in res]
    e0, n0 = min(int(bb[0] // 1000), min(es)), min(int(bb[1] // 1000), min(ns))                        # grid from the bounding box and the tiles, in km
    e1, n1 = max(int(-(-bb[2] // 1000)), max(es) + 1), max(int(-(-bb[3] // 1000)), max(ns) + 1)
    Z = np.full(((n1 - n0) * npx, (e1 - e0) * npx), np.nan, 'float32')
    for e, n, z in res: Z[(n1 - 1 - n) * npx:(n1 - n) * npx, (e - e0) * npx:(e - e0 + 1) * npx] = z
    np.savez_compressed(bf._HERE / 'data' / 'swiss' / f'swissalti_{rs}m_{name}.npz', dem=Z, x0=e0 * 1000.0, y1=n1 * 1000.0, res=float(rs))
    print(' saved', Z.shape, np.nanmin(Z), np.nanmax(Z), flush=True)
