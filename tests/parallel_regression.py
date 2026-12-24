# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  parallel_regression.py
# Purpose    : Regression checks for the development package.
# How to use : python -m unittest discover -v -s tests
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

"""Serial/parallel byte equivalence across calendars and accumulation modes."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cftime
import numpy as np
import pandas as pd

from wNetCDF2DSSAT.convert import nc2wth
from wNetCDF2DSSAT.parallel import validate_workers


def writer(folder, workers, period, single):
    obj = nc2wth()
    obj.GB_output_path = str(folder) + "/"
    obj.GB_model_detail = {"model-simulation": "RegCM", "model-name": "test", "scenario": period}
    obj.GB_climate_variable_name = dict(tmean="tas", tmax="tasmax", tmin="tasmin",
                                      rh="hurs", rain="pr", wind="sfcWind", rad="rsds")
    obj.experiment_process = period
    obj.startYear, obj.endYear = 2000, 2001
    obj.time_in_file, obj.workers = single, workers
    obj.latlon_convert = pd.DataFrame([(f"{i+1:04X}", 10.+i, 100.+i) for i in range(20)],
                                     columns=["Grid_NO", "Latitude", "Longitude"])
    obj.tb_historical_global_T = pd.DataFrame(dict(INSI=obj.latlon_convert.Grid_NO,
                                                TAV=np.full(20, 20.), TAMP=np.full(20, 4.)))
    return obj


def annual_frame(year, calendar):
    times = xr_dates(year, calendar)
    frames = []
    for lat, lon in [(10.+i, 100.+i) for i in range(20)]:
        temperature = 20 + np.sin(np.arange(len(times)) / len(times) * 2 * np.pi) * 4
        frames.append(pd.DataFrame(dict(lat=lat, lon=lon, topo=100., tas=temperature,
                                       tasmax=temperature+5, tasmin=temperature-5, hurs=.8,
                                       pr=2., sfcWind=3., rsds=15.), index=pd.Index(times, name="time")))
    return pd.concat(frames)


def xr_dates(year, calendar):
    start = cftime.datetime(year, 1, 1, calendar=calendar)
    days = int(cftime.date2num(cftime.datetime(year+1, 1, 1, calendar=calendar),
                              f"days since {year}-01-01", calendar=calendar))
    return cftime.num2date(np.arange(days), f"days since {year}-01-01", calendar=calendar,
                          only_use_cftime_datetimes=True)


class ParallelTests(unittest.TestCase):
    def test_invalid_worker_counts(self):
        for value in [0, -1, True, 1.5, "4", None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_workers(value)
        self.assertEqual(validate_workers(1), 1)
        with patch.dict("os.environ", {"SLURM_CPUS_PER_TASK": "1"}):
            with self.assertRaises(ValueError):
                validate_workers(2)

    def test_serial_parallel_equivalence(self):
        for calendar in ["proleptic_gregorian", "noleap", "360_day"]:
            for period, single in [("historical", False), ("historical", True), ("projection", False)]:
                with self.subTest(calendar=calendar, period=period, single=single), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    serial, parallel = [writer(root/name, n, period, single)
                                        for name, n in [("serial", 1), ("parallel", 2)]]
                    for year in [2000, 2001]:
                        frame = annual_frame(year, calendar)
                        for obj in [serial, parallel]:
                            obj.GB_dataset_1y = frame
                            obj.convert2wth(year)
                    self.assertEqual(serial.TAV, parallel.TAV)
                    self.assertEqual(serial.TAMP, parallel.TAMP)
                    self.assertEqual(list(serial.TAV), list(parallel.TAV))
                    expected = {f.relative_to(root/"serial"): f.read_bytes() for f in (root/"serial").rglob("*.WTH")}
                    actual = {f.relative_to(root/"parallel"): f.read_bytes() for f in (root/"parallel").rglob("*.WTH")}
                    self.assertTrue(expected)
                    self.assertEqual(expected, actual)


if __name__ == "__main__":
    unittest.main()


