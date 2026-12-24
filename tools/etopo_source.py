# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
"""Read official ETOPO elevation and SID tiles for spherical integration."""
import argparse
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import time
import numpy as np
import rasterio
from rasterio.windows import Window

from land_integrator import Coastlines, integrate_tile

NY, NX, SOURCE_TILE = 43200, 86400, 3600
LAND_SIDS = (9,10,11)
MIXED_SIDS = (*LAND_SIDS,13)
FRACTION_INTEGRATION_TOLERANCE = 1e-4  # 0.01 percentage point, 1% of the retained-land threshold.


def horizontal_epsg(crs):
    from pyproj import CRS
    parsed=CRS.from_user_input(crs)
    parts=parsed.sub_crs_list if parsed.is_compound else [parsed]
    horizontal=[part for part in parts if part.is_geographic or part.is_projected]
    return horizontal[0].to_epsg() if len(horizontal)==1 else None


class SourceTiles:
    """Expose north-up ETOPO GeoTIFFs as a south-up global pixel array."""
    def __init__(self, raw, kind, cache_size=12):
        self.raw=Path(raw);self.kind=kind;self.cache=OrderedDict();self.cache_size=cache_size

    def filename(self,row,col):
        north=90-row*15;west=-180+col*15
        coordinate=f"{'N' if north>=0 else 'S'}{abs(north):02}{'E' if west>=0 else 'W'}{abs(west):03}"
        folder='etopo_surface' if self.kind=='elevation' else 'etopo_sid'
        suffix='surface' if self.kind=='elevation' else 'surface_sid'
        return self.raw/folder/f'ETOPO_2022_v1_15s_{coordinate}_{suffix}.tif'

    def dataset(self,row,col):
        key=(row,col)
        if key not in self.cache:
            ds=rasterio.open(self.filename(row,col))
            assert ds.width==ds.height==SOURCE_TILE and ds.count==1
            assert horizontal_epsg(ds.crs)==4326
            np.testing.assert_allclose(tuple(ds.transform)[:6],(1/240,0,-180+col*15,0,-1/240,90-row*15),rtol=0,atol=1e-10)
            self.cache[key]=ds
            if len(self.cache)>self.cache_size:self.cache.popitem(last=False)[1].close()
        self.cache.move_to_end(key)
        return self.cache[key]

    def __getitem__(self,key):
        ys,xs=key
        assert ys.step in (None,1) and xs.step in (None,1)
        assert 0<=ys.start<ys.stop<=NY and 0<=xs.start<xs.stop<=NX
        north_start,north_stop=NY-ys.stop,NY-ys.start
        result=np.ma.masked_all((ys.stop-ys.start,xs.stop-xs.start),dtype=np.float32)
        for row in range(north_start//SOURCE_TILE,(north_stop-1)//SOURCE_TILE+1):
            top=max(north_start,row*SOURCE_TILE);bottom=min(north_stop,(row+1)*SOURCE_TILE)
            for col in range(xs.start//SOURCE_TILE,(xs.stop-1)//SOURCE_TILE+1):
                left=max(xs.start,col*SOURCE_TILE);right=min(xs.stop,(col+1)*SOURCE_TILE)
                window=Window(left-col*SOURCE_TILE,top-row*SOURCE_TILE,right-left,bottom-top)
                block=self.dataset(row,col).read(1,window=window,masked=True)
                result[top-north_start:bottom-north_start,left-xs.start:right-xs.start]=block
        return result[::-1]


class FixedWindow:
    def __init__(self, key, value):self.key=key;self.value=value
    def __getitem__(self,key):
        assert [(s.start,s.stop) for s in key]==[(s.start,s.stop) for s in self.key]
        return self.value


def sid_guard(values,allowed):
    mask=np.ma.getmaskarray(values)|~np.isfinite(np.ma.getdata(values))|~np.isin(np.ma.getdata(values),allowed)
    # The existing integrator accepts code 0 plus valid unmasked polar values.
    # Map the SID availability predicate to a masked boolean adapter; never
    # interpret ETOPO SID numeric codes as GEBCO TID codes.
    return np.ma.array(np.zeros(values.shape,dtype=np.uint8),mask=mask)

