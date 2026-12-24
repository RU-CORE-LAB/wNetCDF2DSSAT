# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  bias_correction.py
# Purpose    : Adjust rain and temperature using observed and simulated series.
# How to use : ncObj.bias_correction("linear_scaling", group="time.month", kind="+")
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

from pathlib import Path
import csv
import numpy as np
import xarray as xr
from cmethods import adjust
from . import climate_input

METHODS = ("linear_scaling", "variance_scaling", "delta_method",
           "quantile_mapping", "quantile_delta_mapping")

def bias_correction(self, bias_method="quantile_mapping", n_quantiles=1000, group="", kind="+",
                    rain_kind="auto"):
    # Default to additive temperature and multiplicative precipitation.
    # Variance scaling in python-cmethods only accepts additive adjustment.
    if rain_kind == "auto":
        rain_kind = "+" if bias_method == "variance_scaling" else "*"
    if rain_kind not in ("+", "*"):
        raise ValueError("rain_kind must be 'auto', '+' or '*'")
    if bias_method not in METHODS or kind not in ("+", "*"):
        raise ValueError("Check the bias method and kind")
    if bias_method == "variance_scaling" and (kind != "+" or rain_kind != "+"):
        raise ValueError("python-cmethods supports only additive variance scaling")
    if bias_method in METHODS[3:]:
        if group or type(n_quantiles) is not int or n_quantiles < 2:
            raise ValueError("Quantile methods require n_quantiles >= 2 and no group")
        options = dict(n_quantiles=n_quantiles)
    else:
        if group not in ("", "month", "time.month"):
            raise ValueError("Use group='time.month' for monthly scaling")
        options = dict(group="time.month")
    self.GB_OBS_bias_status = True
    self.GB_OBS_bias_option = dict(method=bias_method, kind=kind, **options)
    self.GB_OBS_rain_kind = rain_kind

### METHOD :: Read ERA5 temperatures (K) or precipitation increments (m)
def read_observation(self, key, year, month, dates):
    var  = self.GB_OBS_variables_name[key]
    file = Path(self.GB_OBS_path) / var / ("%s_%04d_%02d.nc" % (var, year, month))
    ref  = self.latlon_convert
    axes = self.GB_OBS_coordinates_name
    with xr.open_dataset(file) as ds:
        data = ds[var].rename({axes["lat"]:"lat", axes["lon"]:"lon"})
        data = data.interp(lat=xr.DataArray(ref.Latitude.values, dims="station"),
                           lon=xr.DataArray(ref.Longitude.values, dims="station"))
        if not data.indexes["time"].is_unique or not data.indexes["time"].is_monotonic_increasing:
            raise ValueError("Unordered or duplicate observation times in %s" % file)
        from datetime import timedelta
        stamps = data.indexes["time"]
        if len(stamps) < 2:
            raise ValueError("Incomplete observation file %s" % file)
        interval = stamps[1] - stamps[0]
        if (interval <= timedelta(0) or interval > timedelta(days=1)
                or timedelta(days=1) % interval != timedelta(0)
                or any(b-a != interval for a,b in zip(stamps,stamps[1:]))
                or len(stamps) != len(set((d.year,d.month,d.day) for d in stamps)) * (timedelta(days=1)//interval)):
            raise ValueError("Incomplete observation intervals in %s" % file)
        daily = data.resample(time="1D")
        if key == "pr":
            data = daily.sum(skipna=False) * 1000 / 86400
        else:
            data = daily.mean(skipna=False)
        # Match month/day explicitly. Do not invent February 30.
        index = {(d.year,d.month,d.day):i for i,d in enumerate(data.indexes["time"])}
        try:
            rows = [index[(d.year,d.month,d.day)] for d in xr.DataArray(dates,dims="time",coords={"time":dates}).indexes["time"]]
        except KeyError as error:
            raise ValueError("Missing observation day %s. Supply calendar-aligned observations." % error) from error
        return data.transpose("time","station").values[rows]

### METHOD :: Apply correction by station block across the full period
def correct(obs, hist, proj, options):
    if options["method"] == "delta_method":
        if not np.array_equal(obs.time.dt.month.values, proj.time.dt.month.values):
            raise ValueError("Delta method needs matching observation and projection month lengths")
    if any(not np.isfinite(data.values).all() for data in (obs,hist,proj)):
        raise ValueError("Bias input contains missing data. Check coverage and observation grid")
    result = adjust(obs=obs, simh=hist, simp=proj, **options)[proj.name]
    result = result.transpose("time","station").sortby("time")
    if not result.time.equals(proj.time) or not np.isfinite(result.values).all():
        raise ValueError("Invalid corrected values or dates for %s" % proj.name)
    # At probability 1 the last histogram bin can exceed the observed maximum.
    # Use the observed upper endpoint, retaining the model change for QDM.
    method = options["method"]
    if method in METHODS[3:]:
        upper = obs.max("time")
        limit = hist.max("time")
        if method == "quantile_delta_mapping":
            future = proj.max("time")
            if options["kind"] == "+":
                upper = upper + (future-limit)
            else:
                upper = xr.where(limit > 0, upper*future/limit.where(limit > 0), result.max("time"))
            limit = future
        # A constant series has no distinct upper rank.
        varying = hist.max("time") > hist.min("time")
        if method == "quantile_delta_mapping":
            varying = varying & (future > proj.min("time"))
        result = xr.where((proj >= limit) & varying, upper, result)
    return result.values

def prepare(self, files, work):
    cache = Path(self.GB_output_path) / "bias_reference"
    historical = self.GB_experiment == "historical"
    if historical:
        cache.mkdir(exist_ok=False)
    months = [(y,m) for y in range(self.startYear,self.endYear+1) for m in range(1,13)]
    output = {}
    for field, key in (("rain","pr"),("tmean","tas"),("tmax","tmax"),("tmin","tmin")):
        var = self.GB_climate_variable_name[field]
        options = self.GB_OBS_bias_option.copy()
        if field == "rain":
            options["kind"] = self.GB_OBS_rain_kind
        print("Bias correction", var, options, flush=True)
        times = []
        for year, month in months:
            dates, values = climate_input.read_month(self, files[var,year,month], var)
            times.extend(dates)
            if len(times) == len(dates):
                from .calendar_utils import month_days
                size = sum(month_days(y,m,self.GB_calendar) for y,m in months)
                shape = (size,len(self.latlon_convert))
                def create(path):
                    return np.lib.format.open_memmap(path, mode="w+", dtype=float, shape=shape)
                model = create((cache if historical else work) / (var+".npy"))
                if historical:
                    obs = create(cache / ("obs_"+var+".npy"))
                output[var] = create(work / ("adjusted_"+var+".npy"))
            rows = slice(len(times)-len(dates),len(times))
            model[rows] = values
            if historical:
                obs[rows] = read_observation(self,key,year,month,dates)
        if historical:
            hist = model
            base = times
            if field == "rain":
                xr.Dataset(coords={"time":times}).to_netcdf(cache/"time.nc")
        else:
            hist = np.load(cache/(var+".npy"),mmap_mode="r")
            obs  = np.load(cache/("obs_"+var+".npy"),mmap_mode="r")
            with xr.open_dataset(cache/"time.nc") as ds:
                base = ds.time.values
        for i in range(0,shape[1],64):
            def block(data, time):
                return xr.DataArray(data[:,i:i+64],dims=("time","station"),
                                    coords={"time":time},name=var)
            output[var][:,i:i+64] = correct(block(obs,base), block(hist,base),
                                             block(model,times), options)
    enforce_consistency(self, output, times)
    return output



### METHOD :: Enforce physical consistency and report every altered value
def enforce_consistency(self, output, times):
    names = self.GB_climate_variable_name
    rain = output[names["rain"]]
    mean = output[names["tmean"]]
    maximum = output[names["tmax"]]
    minimum = output[names["tmin"]]
    # Preserve corrected mean temperature. Limit extrema to the mean only
    # where independently corrected temperatures violate their ordering.
    report = Path(self.GB_output_path) / (
        "bias_consistency_%s_%s-%s.csv" % (
            self.GB_model_detail["scenario"], self.startYear, self.endYear))
    counts = {"rain":0, "tmin":0, "tmax":0}
    stations = self.latlon_convert.Grid_NO.tolist()
    with report.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date","station","variable","unit","before","after"])
        for first in range(0, rain.shape[1], 64):
            cols = slice(first, first+64)
            for key, data, bound, mask, unit in (
                ("rain",rain,0,rain[:,cols]<0,"mm/day"),
                ("tmin",minimum,mean[:,cols],minimum[:,cols]>mean[:,cols],"degC"),
                ("tmax",maximum,mean[:,cols],maximum[:,cols]<mean[:,cols],"degC")):
                block = data[:,cols]
                rows, points = np.where(mask)
                counts[key] += len(rows)
                for row, point in zip(rows, points):
                    before = float(block[row,point])
                    after = float(bound if key=="rain" else bound[row,point])
                    if key=="rain":
                        before, after = before*86400, after*86400
                    else:
                        before, after = before-273.15, after-273.15
                    writer.writerow([str(times[row])[:10],stations[first+point],
                                     names[key],
                                     unit,before,after])
                if key == "rain":
                    np.maximum(block, 0, out=block)
                elif key == "tmin":
                    np.minimum(block, bound, out=block)
                else:
                    np.maximum(block, bound, out=block)
    print("Bias physical consistency", counts, "report", report, flush=True)
