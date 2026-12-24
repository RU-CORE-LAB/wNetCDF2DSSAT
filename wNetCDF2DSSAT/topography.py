# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  topography.py
# Purpose    : Read the ETOPO 2022 land elevation for a climate grid centre.
# How to use : ncObj.define_topography(land_fraction_threshold=0.01)
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

"""Offline, bounded-memory lookup of the containing 0.045 degree cell."""
from collections import OrderedDict
from pathlib import Path
import json
import math
import numpy as np


class TopographyDatabase:
    def __init__(self, directory, land_fraction_threshold=0.01, cache_tiles=8):
        self.directory = Path(directory)
        self.threshold = float(land_fraction_threshold)
        if not 0 < self.threshold <= 1:
            raise ValueError("land_fraction_threshold must be in (0, 1]")
        if cache_tiles < 1:
            raise ValueError("cache_tiles must be positive")
        self.cache_tiles = int(cache_tiles)
        self.cache = OrderedDict()
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        m = self.manifest
        if (m['nx'], m['ny'], m['resolution'], m['tile_cells']) != (8000, 4000, 0.045, 100):
            raise ValueError("Unsupported topography grid")
        if m.get("dataset") != "ETOPO2022" or m.get("schema") != 2:
            raise ValueError("Expected an ETOPO 2022 schema 2 database")
        if m.get('complete') is not True:
            raise ValueError("Topography database is incomplete; regional builds cannot be used globally")
        self.stats = dict(evaluated=0, land=0, water=0, unknown=0, tile_reads=0)

    def query(self, lat, lon):
        """Return classification, land fraction, elevation and DEM land coverage.

        Water includes inland lakes. Missing tiles and absent DEM land
        coverage are unknown, never ocean. Partial coverage is reported.
        Longitude wraps; +90 belongs to
        the northernmost cell. Edges otherwise belong to the east/north cell.
        """
        self.stats['evaluated'] += 1
        lat, lon = float(lat), float(lon)
        result = dict(classification='unknown', land_fraction=float('nan'),
                      elevation=float('nan'), coverage=0.0)
        if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90:
            lon = (lon + 180) % 360 - 180
            x = min(7999, int(math.floor(round((lon + 180) / 0.045, 10))))
            y = min(3999, int(math.floor(round((lat + 90) / 0.045, 10))))
            key = (y // 100, x // 100)
            if key not in self.cache:
                filename = self.directory / "tiles" / f"{key[0]:02d}" / f"t_{key[0]:02d}_{key[1]:02d}.npz"
                if filename.is_file():
                    with np.load(filename, allow_pickle=False) as tile:
                        self.cache[key] = {name: tile[name] for name in ('elevation', 'land_fraction', 'coverage', 'classification')}
                    self.stats['tile_reads'] += 1
                    if len(self.cache) > self.cache_tiles:
                        self.cache.popitem(last=False)
            if key in self.cache:
                self.cache.move_to_end(key)
                tile = self.cache[key]
                ij = (y % 100, x % 100)
                lf = int(tile['land_fraction'][ij])
                cov = int(tile['coverage'][ij])
                elev = int(tile['elevation'][ij])
                state = int(tile['classification'][ij])
                if lf != 65535:
                    result['land_fraction'] = lf / 65534.0
                result['coverage'] = cov / 255.0
                if state == 1 and lf != 65535:
                    result['classification'] = 'water'
                elif state == 2 and elev != -32768 and lf != 65535:
                    if result['land_fraction'] >= self.threshold:
                        result.update(classification='land', elevation=float(elev))
                    else:
                        result['classification'] = 'water'
        self.stats[result['classification']] += 1
        return result

    def elevation(self, lat, lon):
        return self.query(lat, lon)['elevation']
