# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  shapefile_utils.py
# Purpose    : Build and verify the station reference in EPSG:4326.
# How to use : ncObj.define_domain(16, 14, 102, 105)  # Before conversion
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon

def polygons_from_custom_xy_string(df_column):
    return [Polygon(np.asarray(row.split(), dtype=float).reshape(-1, 2)) for row in df_column]

### METHOD :: Estimate corners from neighbouring centres before cropping
def grid_edges(values):
    edge = np.asarray(values, dtype=float)
    for axis in (0, 1):
        edge = np.moveaxis(edge, axis, 0)
        if len(edge) < 2:
            raise ValueError("Need at least two input rows and columns to estimate cell edges")
        mid = (edge[1:] + edge[:-1]) / 2
        edge = np.concatenate([2*edge[:1]-mid[:1], mid, 2*edge[-1:]-mid[-1:]])
        edge = np.moveaxis(edge, 0, axis)
    return edge

def define_stations(self, lat, lon):
    from .convert import topology_control, nc2wth
    topology_control.load_topology(self)
    mask = np.ones(lat.shape, dtype=bool)
    south, north, west, east = self.GB_lonlatbox.values()
    if south is not None:
        mask = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
    iy, ix = np.where(mask)
    order  = np.lexsort((lon[iy,ix], -lat[iy,ix]))
    points = []
    for i, j in zip(iy[order], ix[order]):
        height = topology_control.get_topo(self, lat[i,j], lon[i,j])
        if np.isfinite(height):
            points.append((i, j, height))
    if not points or len(points) > 65535:
        raise ValueError("Select a domain with 1 to 65535 land stations for four-digit IDs")
    iy, ix, height = map(np.asarray, zip(*points))
    ids = [nc2wth.num_of_grid(self, k) for k in range(len(points))]
    ref = pd.DataFrame(dict(Grid_NO=ids, Latitude=lat[iy,ix], Longitude=lon[iy,ix],
                            Input_FDD=ids, WSTA=ids))
    if ref.duplicated(["Latitude","Longitude"]).any():
        raise ValueError("Duplicate station coordinates")
    self.latlon_convert = ref
    self.GB_elevation   = height
    self.GB_grid_index  = (iy, ix)
    self.load_topo      = True

    # Keep the historical reference when converting a projection.
    file = Path(self.GB_output_path) / "shp" / "referance_polygon.shp"
    if file.exists():
        old = gpd.read_file(file)
        if (old.crs is None or old.crs.to_epsg() != 4326 or
            old.Grid_NO.tolist() != ids or old.WSTA.tolist() != ids or
            not np.allclose(old[["Latitude","Longitude"]], ref[["Latitude","Longitude"]],
                            atol=1.e-6, rtol=0) or not old.geometry.is_valid.all()):
            raise ValueError("Station reference differs. Use a separate output directory.")
        ref["geometry"] = old.geometry
        return
    if self.GB_experiment == "projection":
        raise FileNotFoundError("Historical shapefile required to verify station IDs")
    yy = grid_edges(lat).clip(-90,90)
    xx = grid_edges(np.rad2deg(np.unwrap(np.deg2rad(lon.astype(float)), axis=1)))
    shapes = []
    for i,j in zip(iy,ix):
        corners = [(i,j),(i,j+1),(i+1,j+1),(i+1,j)]
        vertices = [(xx[y,x],yy[y,x]) for y,x in corners]
        shapes.append(Polygon(vertices))
    polygon = gpd.GeoDataFrame(ref, geometry=shapes, crs="EPSG:4326")
    if not polygon.is_valid.all() or not polygon.geometry.covers(
            gpd.GeoSeries(gpd.points_from_xy(ref.Longitude, ref.Latitude), crs=polygon.crs)).all():
        raise ValueError("Invalid cell geometry or station outside cell")
    file.parent.mkdir(parents=True, exist_ok=True)
    polygon.to_file(file, index=False)
    self.latlon_convert = polygon

