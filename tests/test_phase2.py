# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  test_phase2.py
# Purpose    : Regression checks for the development package.
# How to use : python -m unittest discover -v -s tests
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import xarray as xr
from wNetCDF2DSSAT import WTH, QC
from wNetCDF2DSSAT.calendar_utils import check_month
from wNetCDF2DSSAT.bias_correction import METHODS, correct, enforce_consistency
from wNetCDF2DSSAT.coordinates import read_grid

class TestPhase2(unittest.TestCase):
    def test_calendar(self):
        for cal, n in [("360_day",30), ("365_day",28), ("standard",29)]:
            dates = xr.date_range("2000-02-01",periods=n,calendar=cal,use_cftime=True)
            time = xr.Dataset(coords={"time":dates}).time
            check_month(time,2000,2)
            with self.assertRaises(ValueError):
                check_month(time[:-1],2000,2)
            with self.assertRaises(ValueError):
                check_month(time[[0,0,*range(2,n)]],2000,2)

    def test_coordinates(self):
        obj = WTH()
        obj.define_coordinates("y","x","time",proj="merc + lat_ts = 6.50 + lon_0 = 118.00 + ellps = sphere + units = m + no_defs")
        dims, lat, lon = read_grid(obj,xr.Dataset(coords={"x":[0,1000],"y":[0,1000]}))
        self.assertAlmostEqual(lon[0,0],118)
        self.assertAlmostEqual(lat[0,0],0)
        self.assertGreater(lon[0,1],118)
        self.assertGreater(lat[1,0],0)

    def test_bias(self):
        time = xr.date_range("2001-01-01", periods=365)
        obs = xr.DataArray(np.arange(730).reshape(365,2)/100+280,
                           coords={"time":time},dims=("time","station"),name="tas")
        for method in METHODS:
            with self.subTest(method=method):
                obj = WTH()
                obj.bias_correction(method, group="time.month" if method in METHODS[:3] else "")
                hist = (obs+2).rename("tas")
                result = correct(obs,hist,hist,obj.GB_OBS_bias_option)
                np.testing.assert_allclose(result,obs.values,atol=0.03)
        with self.assertRaises(ValueError):
            obj.bias_correction("variance_scaling",kind="*")

    def test_bias_consistency(self):
        import pandas as pd
        obj = WTH()
        obj.bias_correction("linear_scaling")
        self.assertEqual(obj.GB_OBS_rain_kind,"*")
        obj.bias_correction("variance_scaling")
        self.assertEqual(obj.GB_OBS_rain_kind,"+")
        with self.assertRaises(ValueError):
            obj.bias_correction("variance_scaling",rain_kind="*")
        obj.bias_correction("quantile_mapping",rain_kind="+")
        self.assertEqual(obj.GB_OBS_rain_kind,"+")
        obj.GB_climate_variable_name = dict(rain="pr",tmean="tas",tmin="tasmin",tmax="tasmax")
        obj.GB_model_detail = {"scenario":"historical"}
        obj.startYear = obj.endYear = 2001
        obj.latlon_convert = pd.DataFrame({"Grid_NO":["0001","0002"]})
        output = dict(pr=np.array([[-1./86400,2./86400]]),
                      tas=np.array([[300.,298.]]),
                      tasmin=np.array([[301.,290.]]),
                      tasmax=np.array([[299.,305.]]))
        with TemporaryDirectory() as folder:
            obj.GB_output_path = folder
            enforce_consistency(obj,output,[np.datetime64("2001-01-01")])
            np.testing.assert_allclose(output["pr"],[[0,2./86400]])
            np.testing.assert_allclose(output["tas"],[[300,298]])
            np.testing.assert_allclose(output["tasmin"],[[300,290]])
            np.testing.assert_allclose(output["tasmax"],[[300,305]])
            report = pd.read_csv(next(Path(folder).glob("bias_consistency*.csv")))
            self.assertEqual(len(report),3)
            self.assertEqual(set(report.variable),{"pr","tasmin","tasmax"})

    def test_report(self):
        with TemporaryDirectory() as work:
            file = Path(work)/"00010001.WTH"
            body = "@ INSI LAT LONG\n 0001 15 102\n@  DATE T2M TMAX TMIN TDEW RH2M RAIN WIND SRAD\n"
            body += "2000001 25 30 20 26 101 550 2 -99\n"*2
            file.write_text(body)
            report = QC("360_day",2000,2000).check_directory(work,Path(work)/"qc.csv")
            self.assertEqual(report["flags"]["DATE_MISSING"],359)
            self.assertEqual(report["flags"]["DATE_DUPLICATE"],1)
            for flag in ["TDEW_GT_T2M_REVIEW","RH2M_RANGE","RAIN_HIGH_REVIEW","SRAD_MISSING"]:
                self.assertEqual(report["flags"][flag],2)
            self.assertEqual(file.read_text(),body)


    def test_missing_temperature(self):
        from wNetCDF2DSSAT.convert import nc2wth
        import pandas as pd
        with TemporaryDirectory() as folder:
            obj = nc2wth()
            obj.GB_output_path = folder+"/"
            obj.GB_model_detail = {"model-name":"TEST","model-simulation":"RegCM","scenario":"historical"}
            obj.GB_climate_variable_name = dict(tmean="tas", tmax="tasmax", tmin="tasmin",
                                               rh="hurs", rain="pr", wind="sfcWind", rad="rsds")
            obj.startYear = obj.endYear = 2000
            obj.experiment_process = "historical"
            obj.latlon_convert = pd.DataFrame([["0001",15.,102.]], columns=["Grid_NO","Latitude","Longitude"])
            time = pd.date_range("2000-01-01",periods=366,name="time")
            frame = pd.DataFrame(dict(lat=15.,lon=102.,topo=50.,tas=25.,tasmax=30.,tasmin=20.,
                                      hurs=.8,pr=2.,sfcWind=3.,rsds=15.), index=time)
            frame.loc[time[0],"tas"] = np.nan
            obj.GB_dataset_1y = frame
            obj.convert2wth(2000)
            events = QC("standard",2000,2000).check_file(next(Path(folder).rglob("*.WTH")))
            self.assertEqual({e["flag"] for e in events},{"T2M_MISSING","TDEW_MISSING"})
            self.assertEqual(obj.TAV["0001"],25.)

    def test_conflicting_projection(self):
        obj = WTH()
        obj.define_coordinates("y","x","time",proj="EPSG:3857")
        ds = xr.Dataset(coords={"x":[0.,1000.],"y":[0.,1000.]})
        dims,yy,xx = read_grid(obj,ds)
        ds = ds.assign_coords(lat=(dims,yy),lon=(dims,xx))
        read_grid(obj,ds)
        ds["lat"] = ds.lat + 6.5
        with self.assertRaisesRegex(ValueError,"disagree"):
            read_grid(obj,ds)
