# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  climate_input.py
# Purpose    : Index monthly files and read matching land stations.
# How to use : ncObj.define_input_path("data/historical")  # Before conversion
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

from pathlib import Path
import numpy as np
import xarray as xr
from . import calendar_utils, coordinates, shapefile_utils

### METHOD :: Index monthly files by the first native date
def get_file_list(self, start_year, end_year):
    files = {}
    for var in self.GB_climate_variable_name.values():
        folder = Path(self.GB_input_path) / var
        for file in sorted(folder.glob("*.nc")):
            if var not in file.name:
                continue
            with xr.open_dataset(file) as ds:
                time = ds[self.GB_climate_coordinates_name["time"]]
                year = int(time.dt.year.values[0])
                if not start_year <= year <= end_year:
                    continue
                month = int(time.dt.month.values[0])
                key   = (var, year, month)
                if key in files:
                    raise ValueError("Duplicate monthly file: %s" % file)
                try:
                    cal = calendar_utils.check_month(time, year, month)
                except ValueError as error:
                    raise ValueError("%s: %s" % (file, error)) from error
                if self.GB_calendar is None:
                    self.GB_calendar = cal
                if cal != self.GB_calendar:
                    raise ValueError("Mixed model calendars in %s" % file)
                files[key] = file
        for year in range(start_year, end_year+1):
            for month in range(1,13):
                if (var, year, month) not in files:
                    raise FileNotFoundError("%s missing %04d-%02d" % (folder, year, month))
    return files

### METHOD :: Read each daily variable at exactly the same station centres
def read_month(self, file, var):
    with xr.open_dataset(file) as ds:
        dims, lat, lon = coordinates.read_grid(self, ds)
        if not self.load_topo:
            shapefile_utils.define_stations(self, lat, lon)
            self.GB_grid = (lat,lon)
        elif not all(np.array_equal(a,b) for a,b in zip(self.GB_grid,(lat,lon))):
            raise ValueError("Climate grid mismatch in %s" % file)
        name = self.GB_climate_coordinates_name["time"]
        data = ds[var]
        extra = set(data.dims) - {name, *dims}
        if extra:
            data = data.squeeze(dim=list(extra), drop=True)
        data = data.transpose(name, *dims)
        iy, ix = self.GB_grid_index
        # Subset before loading the weather array into memory.
        y0,y1 = iy.min(), iy.max()+1
        x0,x1 = ix.min(), ix.max()+1
        values = data[:,y0:y1,x0:x1].values[:,iy-y0,ix-x0]
        return ds[name].dt.floor("D").values, values

