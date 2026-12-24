# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  coordinates.py
# Purpose    : Read geographic grids or transform projected centres to WGS84.
# How to use : ncObj.define_coordinates("y", "x", "time", proj="EPSG:3857")
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

import re
import numpy as np
import xarray as xr
from pyproj import Transformer

### METHOD :: Define latitude, longitude and time in the input file
def define_coordinates(self, x="lat", y="lon", t="time", proj=None):
    if proj is None and (x, y) == ("x", "y"):
        x, y = "lat", "lon"
    self.GB_climate_coordinates_name = {"lat":x, "lon":y, "time":t}
    self.GB_projection = None
    if proj is not None:
        if isinstance(proj, str):
            proj = re.sub(r"\s*=\s*", "=", proj.strip())
            if not proj.startswith(("+", "proj=")) and " +" in proj:
                proj = "+proj=" + proj
            proj = re.sub(r"\+\s+([a-zA-Z])", r"+\1", proj)
        self.GB_projection = Transformer.from_crs(proj, "EPSG:4326", always_xy=True)

def define_domain(self, la1=0, la2=0, lo1=0, lo2=0):
    if not (-90 <= la2 <= la1 <= 90 and lo1 <= lo2):
        raise ValueError("Use north, south, west, east bounds")
    self.GB_lonlatbox = {"lat_min":la2, "lat_max":la1, "lon_min":lo1, "lon_max":lo2}

### METHOD :: Transform cell centres without resampling weather values
def read_grid(self, ds):
    name = self.GB_climate_coordinates_name
    lat, lon = xr.broadcast(ds[name["lat"]], ds[name["lon"]])
    if lat.ndim != 2:
        raise ValueError("Expected a two-dimensional climate grid")
    yy, xx = lat.values, lon.values
    proj   = getattr(self, "GB_projection", None)
    if proj is not None:
        xx, yy = proj.transform(xx, yy, errcheck=True)
        # Compare the two coordinate sources before selecting any land stations.
        for north, east in (("lat","lon"), ("latitude","longitude")):
            if north not in ds or east not in ds:
                continue
            if (north,east) == (name["lat"],name["lon"]):
                continue
            ref_y,ref_x = xr.broadcast(ds[north],ds[east])
            if set(ref_y.dims) != set(lat.dims):
                continue
            ref_y = ref_y.transpose(*lat.dims).values
            ref_x = ref_x.transpose(*lat.dims).values
            delta = (xx-ref_x+180.) % 360. - 180.
            if not (np.all(np.abs(yy-ref_y) <= 1.e-4) and np.all(np.abs(delta) <= 1.e-4)):
                raise ValueError("Projected coordinates disagree with %s/%s by more than "
                                 "0.0001 degree. Use the geographic coordinates directly "
                                 "or verify the projection and grid origin." % (north,east))
    if not (np.isfinite(xx).all() and np.isfinite(yy).all() and
            (abs(yy) <= 90).all() and (xx >= -180).all() and (xx <= 360).all()):
        raise ValueError("Check coordinate names and projection")
    return lat.dims, yy, xx

