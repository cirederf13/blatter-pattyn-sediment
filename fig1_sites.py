"""Fig. 1: study-site map: shaded topography off the ice, ice in blue with 200 m surface contours, the model flowline with kilometre ticks.
Panels: Haut Glacier d'Arolla (if its map data are present), Franz Josef Glacier, Gornergletscher.
The flowline is the one used for the model of each glacier."""
import numpy as np, matplotlib, matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from scipy.ndimage import gaussian_filter, median_filter, distance_transform_edt, map_coordinates
import rasterio, shapefile
import blatter_flow as bf

H = bf._HERE


def swiss_dem(name, rs=25):
    """swissALTI3D at rs m, with the Copernicus GLO-30 values (fetch_copernicus.py) where it has no data (Italy)."""
    d = np.load(H / 'data' / 'swiss' / f'swissalti_{rs}m_{name}.npz'); dem = d['dem'].copy()
    c = np.load(H / 'data' / 'swiss' / f'copernicus_{rs}m_{name}.npz')['dem']
    return np.where(np.isfinite(dem), dem, c), d


def fj_panel():
    """Franz Josef Glacier.  The model coordinate is the distance along the flow from the head (Anderson et al. 2014 profile), so the
    flowline is traced as the steepest descent of the smoothed ice surface from a start point in the n\'ev\'e, and the origin of the
    distance is shifted so that the DEM along the line best matches the surface of the model (rms of about 50 m)."""
    d = np.load(H / 'data' / 'franzjosef' / 'fj_map.npz')
    dem, mask, res = d['dem'], d['mask'], float(d['res'])
    ny, nx = dem.shape
    x = d['x0'] + res * (np.arange(nx) + .5); y = d['y1'] - res * (np.arange(ny) + .5)
    bad = ~np.isfinite(dem) | (dem <= 0)
    z = median_filter(dem[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))], size=5)
    gy_, gx_ = np.gradient(gaussian_filter(z, 10), res)                 # flow direction from the surface smoothed over 200 m
    def samp(a, px, py):
        return map_coordinates(a, [[(y[0] - py) / res], [(px - x[0]) / res]], order=1)[0]
    px, py = 440270.0, 5182830.0                                         # start in the n\'ev\'e (best fit of the model surface among trial starts)
    P = [(px, py)]
    for _ in range(2000):
        gx, gy = samp(gx_, px, py), -samp(gy_, px, py); n = np.hypot(gx, gy)
        if n < 1e-6: break
        px -= 20 * gx / n; py -= 20 * gy / n
        ci, ri = int(round((px - x[0]) / res)), int(round((y[0] - py) / res))
        if not (0 <= ri < ny and 0 <= ci < nx) or not mask[ri, ci]: break
        P.append((px, py))
    P = np.array(P); fx, fy = gaussian_filter(P[:, 0], 3, mode='nearest'), gaussian_filter(P[:, 1], 3, mode='nearest')
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(fx), np.diff(fy)))]
    xm, _, _, _, b, _, hb, _, _, _, _, _, _, _, _ = bf.bp_solution('load_franzjosef', bf.load_franzjosef, c_slide=bf.CS_FJ, shape=bf.SHAPE_FJ, nx=bf.NX_FJ)
    zl = np.array([map_coordinates(z, [[(y[0] - b_) / res], [(a_ - x[0]) / res]], order=1)[0] for a_, b_ in zip(fx, fy)])
    shifts = np.arange(-1500, 1501, 50.0)
    rms = [np.sqrt(np.nanmean((zl - np.interp(arc + sh, xm - xm[0], b + hb, right=np.nan)) ** 2)) for sh in shifts]
    sh = shifts[int(np.nanargmin(rms))]
    print(f'Franz Josef flowline: length {arc[-1]/1e3:.1f} km, model {(xm[-1]-xm[0])/1e3:.1f} km, shift {sh:.0f} m, rms {min(rms):.0f} m')
    return dict(name='Franz Josef Glacier', x=x, y=y, dem=dem, mask=mask, line=(fx, fy, (arc + sh) / 1e3), station=tuple(d['station']), res=res, crs=32759, lon_n=1)


def gorner_panel():
    from pyproj import Transformer
    from matplotlib.path import Path
    t = Transformer.from_crs(21781, 2056, always_xy=True)              # outline and flowline are in LV03, swissALTI3D in LV95
    dem, d = swiss_dem('gorner'); res = float(d['res']); ny, nx = dem.shape
    x = d['x0'] + res * (np.arange(nx) + .5); y = d['y1'] - res * (np.arange(ny) + .5)
    sh = shapefile.Reader(str(H / 'data' / 'gorner' / 'outline' / 'Gornergletscher_2018.shp')).shape(0)
    parts = list(sh.parts) + [len(sh.points)]
    X, Y = np.meshgrid(x, y); P = np.c_[X.ravel(), Y.ravel()]
    mask = np.zeros(X.size, bool)
    for a, b in zip(parts[:-1], parts[1:]):
        px, py = t.transform(*np.array(sh.points[a:b]).T)
        mask ^= Path(np.c_[px, py]).contains_points(P)
    a = np.loadtxt(H / 'data' / 'gorner' / 'gorner_flowline_xy.csv', delimiter=',', skiprows=1)
    # the coordinates of the reconstructed flowline are a raster staircase (back-and-forth steps near the head), so they are smoothed
    # as a function of the model distance, which keeps the distance of every tick
    dd = np.arange(0, a[-1, 0] + 1, 50.0)
    cx, cy = np.interp(dd, a[:, 0], a[:, 1]), np.interp(dd, a[:, 0], a[:, 2])
    cx, cy = gaussian_filter(cx, 8, mode='nearest'), gaussian_filter(cy, 8, mode='nearest')      # 400 m
    print(f'Gornergletscher flowline: distance {a[-1, 0]/1e3:.1f} km, path length of the raw coordinates {np.hypot(*np.diff(a[:, 1:3], axis=0).T).sum()/1e3:.1f} km, smoothed {np.hypot(np.diff(cx), np.diff(cy)).sum()/1e3:.1f} km')
    keep = dd >= 300                                  # the first 300 m at the divide have no defined flow direction in the reconstruction
    fx, fy = t.transform(cx[keep], cy[keep])
    a = np.c_[dd[keep], dd[keep], dd[keep]]
    return dict(name='Gornergletscher', x=x, y=y, dem=dem, mask=mask.reshape(X.shape), line=(fx, fy, a[:, 0] / 1e3), station=None, res=res, smooth=1.0, pad=500, blank=True, crs=2056)


def arolla_panel():
    """Haut Glacier d'Arolla: outline from OpenStreetMap (relation 14785812, (c) OpenStreetMap contributors, ODbL), swissALTI3D 2019.
    The flowline is the steepest descent of the smoothed surface from a start near the head, the one whose surface best fits the profile
    of the model, with the origin of the distance shifted to the best fit."""
    import json
    from pyproj import Transformer
    from matplotlib.path import Path
    t = Transformer.from_crs(4326, 2056, always_xy=True)
    dem, d = swiss_dem('arolla5', 5); res = float(d['res']); ny, nx = dem.shape
    x = d['x0'] + res * (np.arange(nx) + .5); y = d['y1'] - res * (np.arange(ny) + .5)
    X, Y = np.meshgrid(x, y); Pt = np.c_[X.ravel(), Y.ravel()]
    mask = np.zeros(X.size, bool)
    for m in json.load(open(H / 'data' / 'arolla' / 'osm_haut_arolla.json'))['elements'][0]['members']:
        px, py = t.transform([q['lon'] for q in m['geometry']], [q['lat'] for q in m['geometry']])
        mask ^= Path(np.c_[px, py]).contains_points(Pt)
    mask = mask.reshape(X.shape)
    bad = ~np.isfinite(dem)
    z = median_filter(dem[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))], size=3)
    gy_, gx_ = np.gradient(gaussian_filter(z, 150 / res), res)             # surface smoothed over 150 m
    def samp(a, px, py): return map_coordinates(a, [[(y[0] - py) / res], [(px - x[0]) / res]], order=1)[0]
    def trace(px, py):
        P = [(px, py)]
        for _ in range(1000):
            gx, gy = samp(gx_, px, py), -samp(gy_, px, py); n = np.hypot(gx, gy)
            if n < 1e-6: break
            px -= 20 * gx / n; py -= 20 * gy / n
            ci, ri = int(round((px - x[0]) / res)), int(round((y[0] - py) / res))
            if not (0 <= ri < ny and 0 <= ci < nx) or not mask[ri, ci]: break
            P.append((px, py))
        return np.array(P)
    xa, ba, ha = bf.load_arolla(); sm = xa - xa[0]
    rows, cols = np.where(mask & (z > 3000))
    best = None
    for k in np.random.default_rng(0).choice(len(rows), min(300, len(rows)), replace=False):
        P = trace(x[cols[k]], y[rows[k]]); arc = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        if arc[-1] < 2500: continue
        zl = np.array([samp(z, a_, b_) for a_, b_ in P])
        for sh in np.arange(-1500, 1501, 50.0):
            hm = np.interp(arc + sh, sm, ha, left=np.nan, right=np.nan)
            if np.isfinite(hm).sum() * 20 < 1500: continue              # at least 1.5 km of overlap with the model profile
            r = np.sqrt(np.nanmean((zl - hm) ** 2))
            if best is None or r < best[0]: best = (r, P, arc, sh)
    r, P, arc, sh = best
    print(f"Arolla flowline: length {arc[-1]/1e3:.1f} km, model {sm[-1]/1e3:.1f} km, shift {sh:.0f} m, rms {r:.0f} m")
    return dict(name="Haut Glacier d'Arolla", x=x, y=y, dem=dem, mask=mask, line=(gaussian_filter(P[:, 0], 3, mode='nearest'), gaussian_filter(P[:, 1], 3, mode='nearest'), (arc + sh) / 1e3),
                station=None, res=res, smooth=4.0, pad=500, blank=True, crs=2056)


def latlon_axes(ax, crs, lon_n=2):
    """Latitude and longitude ticks on the edges of a map in a projected coordinate system (the lines are where the meridians cross the
    bottom edge and the parallels cross the left edge)."""
    from pyproj import Transformer
    to = Transformer.from_crs(crs, 4326, always_xy=True)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    xs, ys = np.linspace(x0, x1, 400), np.linspace(y0, y1, 400)
    lon_b, _ = to.transform(xs, np.full_like(xs, y0)); _, lat_l = to.transform(np.full_like(ys, x0), ys)
    def ticks(v, n=2):
        span = abs(v.max() - v.min())
        step = next(st for st in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if span / st <= n + 1)
        return np.arange(np.ceil(v.min() / step) * step, v.max(), step)
    tl, tb = ticks(lat_l), ticks(lon_b, n=lon_n)
    ax.set_xticks(np.interp(tb, lon_b, xs) if lon_b[0] < lon_b[-1] else np.interp(tb, lon_b[::-1], xs[::-1]))
    ax.set_yticks(np.interp(tl, lat_l, ys) if lat_l[0] < lat_l[-1] else np.interp(tl, lat_l[::-1], ys[::-1]))
    ax.set_xticklabels([f'{abs(v):.2f}\u00b0{"E" if v >= 0 else "W"}' for v in tb], fontsize=11)
    ax.set_yticklabels([f'{abs(v):.2f}\u00b0{"N" if v >= 0 else "S"}' for v in tl], fontsize=11, rotation=90, va='center')
    ax.tick_params(length=4)


SPEED = {"Haut Glacier d'Arolla": ('load_arolla', bf.load_arolla, bf.CS_AROLLA, bf.SHAPE_AROLLA, bf.NX_AROLLA),
         'Franz Josef Glacier': ('load_franzjosef', bf.load_franzjosef, bf.CS_FJ, bf.SHAPE_FJ, bf.NX_FJ),
         'Gornergletscher': ('load_gorner', bf.load_gorner, bf.CS_GORNER, bf.SHAPE_GORNER, bf.NX_GORNER)}


def model_speed(name):
    """Modelled surface speed (m/yr) against the distance from the head (km)."""
    key, loader, cs, f, nx = SPEED[name]
    xm, _, _, _, _, _, _, _, _, _, _, _, U, _, _ = bf.bp_solution(key, loader, c_slide=cs, shape=f, nx=nx)
    return (xm - xm[0]) / 1e3, np.abs(U[:, -1])


def extend_to_divide(fx, fy, s, z, x, y, res, mask):
    """Continue the flowline uphill (steepest ascent of the surface smoothed over 150 m) until it leaves the ice, that is, up to the divide."""
    gy_, gx_ = np.gradient(gaussian_filter(z, 150 / res), res)
    def samp(a, px, py): return map_coordinates(a, [[(y[0] - py) / res], [(px - x[0]) / res]], order=1)[0]
    px, py = fx[0], fy[0]; up = []
    for _ in range(1500):
        gx, gy = samp(gx_, px, py), -samp(gy_, px, py); n = np.hypot(gx, gy)
        if n < 1e-6: break
        px += 20 * gx / n; py += 20 * gy / n
        ci, ri = int(round((px - x[0]) / res)), int(round((y[0] - py) / res))
        if not (0 <= ri < mask.shape[0] and 0 <= ci < mask.shape[1]) or not mask[ri, ci]: break
        up.append((px, py))
    if not up: return fx, fy, s
    up = np.array(up)[::-1]; arc = np.r_[0, np.cumsum(np.hypot(np.diff(up[:, 0]), np.diff(up[:, 1])))]
    d_last = np.hypot(up[-1, 0] - fx[0], up[-1, 1] - fy[0])
    s_up = s[0] - (arc[-1] - arc + d_last) / 1e3
    return np.r_[up[:, 0], fx], np.r_[up[:, 1], fy], np.r_[s_up, s]


def draw(ax, p, pad=1500, scale_km=2, mode='elev'):
    x, y, dem, mask = p['x'], p['y'], p['dem'], p['mask']
    ext = [x[0] - p['res'] / 2, x[-1] + p['res'] / 2, y[-1] - p['res'] / 2, y[0] + p['res'] / 2]
    bad = ~np.isfinite(dem) | (dem <= 0)
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    z = dem[tuple(idx)]                                   # voids take the value of the nearest valid cell
    z = median_filter(z, size=5)                          # removes the isolated spikes of the fused DEM
    zs = gaussian_filter(z, p.get('smooth', 1.5))
    hs = LightSource(azdeg=315, altdeg=40).hillshade(zs, vert_exag=1.5, dx=p['res'], dy=p['res'])
    hs = np.where(bad & p.get('blank', False), np.nan, hs)                         # no data (outside Switzerland) stays blank
    cm = plt.get_cmap('gray').copy(); cm.set_bad('0.93')
    ax.imshow(hs, extent=ext, cmap=cm, vmin=0.2, vmax=1.0, origin='upper', interpolation='bilinear')
    ice = np.ma.masked_where(~mask, np.ones_like(hs))
    ax.imshow(ice, extent=ext, cmap=ListedColormap(['#9ecae1']), alpha=0.75, origin='upper', interpolation='nearest')
    zi = np.where(mask, gaussian_filter(z, p.get('smooth', 1.5) * 2), np.nan)
    lev = np.arange(np.ceil(np.nanmin(zi) / 100) * 100, np.nanmax(zi), 100.0)       # contours every 100 m
    major = (lev % 500 == 0)
    if mode == 'elev':                                                              # coloured by elevation
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('vir', plt.get_cmap('viridis')(np.linspace(0.0, 0.82, 256)))   # purple to green, readable on the blue ice
        norm = plt.Normalize(lev.min(), lev.max())
        cols = [cmap(norm(v)) for v in lev]
    else:
        cols = '#2b5a8a'                                                            # neutral, the colour is on the flowline
    cs = ax.contour(x, y, zi, levels=lev, colors=cols, linewidths=np.where(major, 1.1, 0.5))
    ax.clabel(cs, levels=lev[major], fontsize=9, fmt='%d', inline=True)
    if mode == 'elev':
        cax = ax.inset_axes([0.60, 0.87, 0.36, 0.025])
        cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        st = 1000 if (lev.max() - lev.min()) > 2500 else 500
        cb.set_ticks(np.arange(np.ceil(lev.min() / st) * st, lev.max() + 1, st)); cb.ax.tick_params(labelsize=10, length=2)
        cb.ax.xaxis.set_label_position('top'); cb.set_label('surface elevation (m)', fontsize=11, labelpad=3)
        cb.ax.set_zorder(10)
    fx, fy, s = extend_to_divide(*p['line'], z, x, y, p['res'], mask)
    if mode == 'elev':
        ax.plot(fx, fy, color='#d95f02', lw=1.8)
    else:
        from matplotlib.collections import LineCollection
        sm, um = model_speed(p['name'])
        u = np.interp(s, sm, um, left=np.nan, right=np.nan)                          # no model value upstream of its head or beyond its end
        seg = np.stack([np.c_[fx[:-1], fy[:-1]], np.c_[fx[1:], fy[1:]]], axis=1)
        ax.plot(fx, fy, color='k', lw=4.2, solid_capstyle='butt', zorder=4)
        lc = LineCollection(seg, cmap='plasma', norm=matplotlib.colors.LogNorm(3, 600), linewidths=2.6, zorder=5)
        uu = 0.5 * (u[:-1] + u[1:]); ok = np.isfinite(uu)
        lc.set_array(np.where(ok, uu, np.nan)); lc.set_color([plt.get_cmap('plasma')(matplotlib.colors.LogNorm(3, 600)(v)) if o else (0.7, 0.7, 0.7, 1) for v, o in zip(uu, ok)])
        ax.add_collection(lc)
    if p['station'] is not None:
        ax.plot(*p['station'], marker='^', ms=8, mfc='k', mec='w', ls='none', zorder=6)
    xi, yi = np.where(mask)[1], np.where(mask)[0]
    gx = x[xi]; gy = y[yi]
    pad = p.get('pad', pad)
    ax.set_xlim(gx.min() - pad, gx.max() + pad); ax.set_ylim(gy.min() - pad, gy.max() + pad)
    ax.set_aspect('equal')
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    bx, by = x0 + 0.12 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.add_patch(plt.Rectangle((bx - 0.03 * (x1 - x0), by - 0.03 * (y1 - y0)), scale_km * 1e3 + 0.06 * (x1 - x0), 0.14 * (y1 - y0), fc='w', ec='none', alpha=0.75, zorder=7))
    ax.plot([bx, bx + scale_km * 1e3], [by, by], 'k', lw=4, zorder=8); ax.text(bx + scale_km * 500, by + 0.035 * (y1 - y0), f'{scale_km} km', ha='center', fontsize=12, zorder=8)
    latlon_axes(ax, p['crs'], p.get('lon_n', 2))
    ax.set_title({'Franz Josef Glacier': 'Franz Josef Glacier\nK\u0101 Roimata o\nHine Hukatere'}.get(p['name'], p['name']), fontsize=14)


if __name__ == '__main__':
    panels = [arolla_panel(), fj_panel(), gorner_panel()]
    probe = plt.figure(); asp = []
    for p in panels:
        ax = probe.add_subplot(111); draw(ax, p); asp.append(np.diff(ax.get_xlim())[0] / np.diff(ax.get_ylim())[0]); probe.clf()
    plt.close(probe)
    h = 3.1                                                  # the three boxes have the same height, and widths in proportion to the extent shown
    for mode, fname in (('elev', 'sites'), ('vel', 'sites_velocity')):
        fig = plt.figure(figsize=(h * sum(asp) + 1.6, h + 1.4))
        gs = fig.add_gridspec(1, 3, width_ratios=asp, wspace=0.45)
        axes = [fig.add_subplot(gs[i]) for i in range(3)]
        for ax, p, km in zip(axes, panels, (1, 2, 2)): draw(ax, p, scale_km=km, mode=mode)
        for ax, l in zip(axes, 'abc'): ax.text(.97, .02, f'({l})', transform=ax.transAxes, fontsize=17, fontweight='bold', va='bottom', ha='right', bbox=dict(fc='w', ec='none', alpha=0.75, pad=2), zorder=9)
        if mode == 'vel':
            cax = fig.add_axes([0.36, 0.045, 0.28, 0.035])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=matplotlib.colors.LogNorm(3, 600), cmap='plasma'), cax=cax, orientation='horizontal')
            cb.set_ticks([3, 10, 30, 100, 300]); cb.set_ticklabels(['3', '10', '30', '100', '300']); cb.ax.tick_params(labelsize=12); cb.set_label('modelled surface velocity (m yr$^{-1}$)', fontsize=13)
        plt.savefig(bf.FIG_DIR / f'{fname}.png', dpi=150, bbox_inches='tight'); plt.savefig(bf.FIG_DIR / f'{fname}.pdf', bbox_inches='tight')
        print('saved', fname)
