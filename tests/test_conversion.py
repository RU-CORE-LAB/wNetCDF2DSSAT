# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  test_conversion.py
# Purpose    : Regression checks for the development package.
# How to use : python -m unittest discover -v -s tests
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import numpy as np
import xarray as xr
from wNetCDF2DSSAT import WTH

class TestConversion(unittest.TestCase):
    def test_bias_pipeline(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            values = dict(tas=300,tasmin=296,tasmax=304,pr=1/86400,
                          hurs=75,rsds=200,sfcWind=2)
            for year,period in [(2000,"historical"),(2001,"projection")]:
                for month in range(1,13):
                    start = "%04d-%02d-01" % (year,month)
                    days = xr.date_range(start,periods=1,calendar="noleap",use_cftime=True)[0].daysinmonth
                    time = xr.date_range(start,periods=days,calendar="noleap",use_cftime=True)
                    for name,value in values.items():
                        path = root/period/name
                        path.mkdir(parents=True,exist_ok=True)
                        temp = name.startswith("tas")
                        data = np.full((days,2,2),float(value)+(year-2000 if temp else 0.0))
                        ds = xr.Dataset({name:(("time","lat","lon"),data)},
                                        coords={"time":time,"lat":[14.,15.],"lon":[102.,103.]})
                        ds.to_netcdf(path/("%s_%02d.nc"%(name,month)),engine="scipy")
                        if year==2000 and (temp or name=="pr"):
                            obs = root/"obs"/name
                            obs.mkdir(parents=True,exist_ok=True)
                            ds[name] = ds[name]-2 if temp else ds[name]*86.4
                            ds.to_netcdf(obs/("%s_2000_%02d.nc"%(name,month)),engine="scipy")
                obj = WTH()
                obj.define_input_path(root/period)
                obj.define_description("RegCM","test",period)
                obj.define_climate_variable("tas","tasmax","tasmin","hurs","pr","sfcWind","rsds")
                obj.define_reanalysis_path(root/"obs")
                obj.define_reanalysis_coordinates("lat","lon")
                obj.define_reanalysis_variable("tas","tasmax","tasmin","pr")
                obj.bias_correction("linear_scaling",group="month")
                obj.convert2dssat(root/"out",period,year,year,qc=True)
                self.assertFalse(obj.qc_report[0]["flags"])
                file = next((root/"out"/"test"/("%s_%s-%s"%(period,year,year))).glob("*.WTH"))
                rows = file.read_text().split("@  DATE")[1].splitlines()[1:]
                self.assertEqual(len(rows),365)
                self.assertAlmostEqual(float(rows[0].split()[1]),298+year-2000-273.15,delta=.051)
                self.assertEqual(float(rows[0].split()[6]),1.0)

