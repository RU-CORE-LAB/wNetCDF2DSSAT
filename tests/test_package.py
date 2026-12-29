# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  test_package.py
# Purpose    : Regression checks for the development package.
# How to use : python -m unittest discover -v -s tests
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

import hashlib
import unittest
from pathlib import Path
import wNetCDF2DSSAT as package
from wNetCDF2DSSAT.convert import WTH, mainDefind, getFileProcess

class TestPackage(unittest.TestCase):
    def test_api(self):
        self.assertIs(WTH, package.WTH)
        obj = WTH()
        obj.define_coordinates("latitude", "longitude", "date")
        self.assertEqual(obj.GB_climate_coordinates_name["time"], "date")
        obj.define_domain(20, 5, 95, 110)
        self.assertEqual(obj.GB_lonlatbox["lat_min"], 5)
        self.assertEqual(getFileProcess.convert_to_dt("2000-02-29 00:00:00").day, 29)
        self.assertEqual(mainDefind.polygons_from_custom_xy_string(["0 0 1 0 1 1"])[0].area, 0.5)
        with self.assertRaises(ValueError):
            obj.define_topography(backend="legacy")

    def test_tiles(self):
        obj = WTH()
        obj.topo()
        db = obj._topography
        root = Path(package.__file__).parent / "topology"
        self.assertEqual(db.directory, root / "etopo2022")
        self.assertFalse(list(root.rglob("*.nc")))
        hashes = db.manifest["tile_sha256"]
        self.assertEqual(len(hashes), 3200)
        self.assertEqual(len(list(root.rglob("*.npz"))), 3200)
        for name, digest in hashes.items():
            self.assertEqual(hashlib.sha256((db.directory / name).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(db.elevation(13.75, 100.5), 4)
        self.assertEqual(db.query(0, -140)["classification"], "water")
