# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
"""Build 0.045-degree tiles using GSHHG and piecewise-constant elevation source pixels.

Areas use longitude * sin(latitude), proportional to spherical surface area.
Fine shoreline pixels are integrated exactly against target-cell fragments.
No elevation sign test, no global DEM load, no global point table.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import netCDF4
import geopandas as gpd
import shapely
from shapely.geometry import box
from shapely.strtree import STRtree
from scipy.sparse import csr_matrix
from rasterio.features import rasterize
from rasterio.transform import from_origin

RES = 0.045
FINE = 1 / 240
CELLS = 100
MIN_LAND_ELEVATION = -500
MAX_LAND_ELEVATION = 9000


def spherical_geometry(geom):
    return shapely.transform(geom, lambda xy: np.column_stack((xy[:, 0], np.sin(np.deg2rad(xy[:, 1])))))


def polygons_only(geom):
    """Discard zero-area lines/points created where polygons touch tile edges."""
    if geom.geom_type == 'Polygon': return geom
    parts=[]
    def collect(g):
        if g.geom_type == 'Polygon': parts.append(g)
        elif hasattr(g,'geoms'):
            for child in g.geoms: collect(child)
    collect(geom)
    return shapely.union_all(parts) if parts else shapely.Polygon()


def repair_antarctic_closure(geom,identifier):
    """Repair only artificial polar closure edges of GSHHG 2.3.7 cap halves."""
    if identifier not in ('4-E','4-W'): return geom
    cs=np.asarray(geom.exterior.coords)
    coast=cs[3:-1]
    if identifier=='4-E':
        assert abs(coast[0,0])<1e-8 and abs(coast[-1,0]-180)<1e-8
        ring=np.vstack((coast,[[180,-90],[0,-90]],coast[0]))
    else:
        assert abs(coast[0,0]+180)<1e-8 and abs(coast[-1,0])<.01
        ring=np.vstack((coast,[[0,coast[-1,1]],[0,-90],[-180,-90]],coast[0]))
    return shapely.Polygon(ring)


def overlaps(target, source):
    rows, cols, vals = [], [], []
    for i in range(len(target) - 1):
        lo = max(0, np.searchsorted(source, target[i], side='right') - 1)
        hi = min(len(source) - 1, np.searchsorted(source, target[i + 1], side='left') + 1)
        for j in range(lo, hi):
            v = min(target[i + 1], source[j + 1]) - max(target[i], source[j])
            if v > 1e-15:
                rows.append(i); cols.append(j); vals.append(v)
    return csr_matrix((vals, (rows, cols)), shape=(len(target)-1, len(source)-1))


class Coastlines:
    def __init__(self, root):
        self.layers = []
        self.invalid = {}
        for level in (1, 2, 3, 4, 5):
            path = root / 'GSHHS_shp/f' / f'GSHHS_f_L{level}.shp'
            if not path.exists():
                if level == 4: continue
                raise FileNotFoundError(path)
            frame = gpd.read_file(path)
            geoms = frame.geometry.to_numpy()
            bad = ~shapely.is_valid(geoms)
            self.invalid[level] = int(bad.sum())
            if level==5:
                for i,identifier in enumerate(frame['id']):
                    if identifier in ('4-E','4-W'):
                        geoms[i]=repair_antarctic_closure(geoms[i],identifier)
                bad=~shapely.is_valid(geoms)
            geoms[bad] = shapely.make_valid(geoms[bad])
            self.layers.append((level, geoms, STRtree(geoms)))

    def clip(self, bounds):
        region = box(*bounds)
        land = shapely.GeometryCollection()
        for level, geoms, tree in self.layers:
            idx = tree.query(region, predicate='intersects')
            if not len(idx): continue
            clipped = shapely.union_all(shapely.intersection(geoms[idx], region))
            land = land.difference(clipped) if level in (2, 4) else land.union(clipped)
        return polygons_only(shapely.make_valid(land))


def integrate_tile(dem, coast, ty, tx, tid=None):
    west, south = -180 + tx * 4.5, -90 + ty * 4.5
    east, north = west + 4.5, south + 4.5
    land = coast.clip((west, south, east, north))
    sy = np.linspace(south, north, 1081)
    sx = np.linspace(west, east, 1081)
    target_y = np.linspace(south, north, 101)
    target_x = np.linspace(west, east, 101)
    uy, target_uy = np.sin(np.deg2rad(sy)), np.sin(np.deg2rad(target_y))
    wy, wx = overlaps(target_uy, uy), overlaps(target_x, sx)
    total = np.diff(target_uy)[:, None] * np.diff(target_x)[None, :]
    iy, ix = ty * 1080, tx * 1080
    z = dem[iy:iy+1080, ix:ix+1080]
    valid = ~np.ma.getmaskarray(z) & np.isfinite(np.ma.getdata(z))
    land_valid = valid.copy()
    if tid is not None:
        identifiers = tid[iy:iy+1080, ix:ix+1080]
        # Polar GEBCO ice/land elevations use source codes such as 17/70,
        # not only 0 (verified in the actual 2026 TID grid). GSHHG still
        # supplies land geometry; do not discard valid polar land heights.
        latitude_centres=-90+(iy+np.arange(1080)+.5)*FINE
        polar=(np.abs(latitude_centres)>=60)[:,None]
        land_valid &= (~np.ma.getmaskarray(identifiers)) & ((np.ma.getdata(identifiers) == 0) | polar)
    z = np.asarray(np.ma.filled(z.astype(float), 0))
    # A land-elevation QC bound, never a land/water mask. Keep genuine
    # below-sea-level terrain; reject extreme bathymetric source artifacts.
    land_valid &= (z >= MIN_LAND_ELEVATION) & (z <= MAX_LAND_ELEVATION)
    # GEBCO latitude is ascending; rasterio arrays run from north to south.
    affine = from_origin(west, north, FINE, FINE)
    if land.is_empty:
        mask = np.zeros((1080, 1080), dtype=float)
        boundary = np.zeros((1080, 1080), dtype=bool)
    else:
        mask = rasterize([(land, 1)], out_shape=(1080,1080), transform=affine, dtype='uint8')[::-1].astype(float)
        boundary = rasterize([(land.boundary, 1)], out_shape=(1080,1080), transform=affine,
                             all_touched=True, dtype='uint8')[::-1].astype(bool)
    def reduce(a):
        return (wx @ (wy @ a).T).T
    area = reduce(mask)
    known_area = reduce(mask * land_valid)
    numerator = reduce(mask * land_valid * z)
    coverage_all = reduce(valid.astype(float)) / total
    # Replace centre-based coastal pixel contributions with polygon-clipped
    # areas of EACH source/target intersection, including sub-pixel islands.
    by, bx = np.where(boundary)
    ea_land = spherical_geometry(land)
    # Clip complex coastlines to 0.45-degree blocks before per-pixel work.
    # Block edges align with both grids (108 source / 10 target cells).
    # This avoids intersecting every tiny fragment with a huge archipelago.
    groups=(by//108)*10 + bx//108
    for group in np.unique(groups):
        block_y,block_x=divmod(int(group),10)
        select=groups==group
        rr,cc=by[select],bx[select]
        local_land=ea_land.intersection(box(sx[block_x*108],uy[block_y*108],sx[(block_x+1)*108],uy[(block_y+1)*108]))
        out_y, out_x, src_y, src_x, x0, x1, y0, y1 = ([] for _ in range(8))
        for r, c in zip(rr, cc):
            yl = max(0, int(math.floor((sy[r]-south)/RES + 1e-8)))
            yh = min(99, int(math.floor((sy[r+1]-south)/RES - 1e-8)))
            xl = max(0, int(math.floor((sx[c]-west)/RES + 1e-8)))
            xh = min(99, int(math.floor((sx[c+1]-west)/RES - 1e-8)))
            for oy in range(yl, yh+1):
                for ox in range(xl, xh+1):
                    out_y.append(oy); out_x.append(ox); src_y.append(r); src_x.append(c)
                    x0.append(max(sx[c], target_x[ox])); x1.append(min(sx[c+1], target_x[ox+1]))
                    y0.append(max(uy[r], target_uy[oy])); y1.append(min(uy[r+1], target_uy[oy+1]))
        if not out_y: continue
        fragments = shapely.box(x0, y0, x1, y1)
        exact = shapely.area(shapely.intersection(fragments, local_land))
        r, c = np.asarray(src_y), np.asarray(src_x)
        full = (np.asarray(x1)-x0) * (np.asarray(y1)-y0)
        delta = exact - full * mask[r,c]
        np.add.at(area, (out_y,out_x), delta)
        np.add.at(known_area, (out_y,out_x), delta * land_valid[r,c])
        np.add.at(numerator, (out_y,out_x), delta * land_valid[r,c] * z[r,c])
    lf = np.clip(area / total, 0, 1)
    # Remove only floating point cancellation, far below the encoded precision.
    area[lf < 1e-10] = 0
    lf[lf < 1e-10] = 0
    land_cov = np.divide(known_area, area, out=coverage_all.copy(), where=area > 0)
    land_cov = np.clip(land_cov, 0, 1)
    mean = np.divide(numerator, known_area, out=np.zeros_like(area), where=known_area > 0)
    state = np.zeros((100,100), dtype=np.uint8)
    state[(area == 0) & (coverage_all > 1-1e-7)] = 1
    good_land = (area > 0) & (land_cov > 1e-7) & np.isfinite(mean)
    state[good_land] = 2
    elev = np.full((100,100), -32768, dtype=np.int16)
    if np.any((mean[good_land] < -32767) | (mean[good_land] > 32767)):
        raise ValueError('Elevation cannot be represented as int16')
    elev[good_land] = np.rint(mean[good_land]).astype(np.int16)
    encoded_cov = np.rint(land_cov*255).astype(np.uint8)
    encoded_cov[good_land] = np.maximum(encoded_cov[good_land], 1)
    return dict(elevation=elev, land_fraction=np.rint(lf*65534).astype(np.uint16),
                coverage=encoded_cov, classification=state)

