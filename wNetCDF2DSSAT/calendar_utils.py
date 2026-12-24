# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  calendar_utils.py
# Purpose    : Validate daily dates using the model calendar.
# How to use : from wNetCDF2DSSAT.calendar_utils import check_month
#              check_month(ds.time, 2000, 2)
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

from datetime import datetime
import cftime
import numpy as np

### METHOD :: Keep the original model calendar
def calendar_name(name):
    name = {"365_day":"noleap", "gregorian":"standard"}.get(name, name)
    if name not in ("standard", "proleptic_gregorian", "noleap", "360_day"):
        raise ValueError("Unsupported calendar: %s" % name)
    return name

def month_days(year, month, calendar):
    return cftime.datetime(year, month, 1, calendar=calendar_name(calendar)).daysinmonth

def check_month(time, year, month):
    calendar = calendar_name(time.dt.calendar)
    days     = np.arange(1, month_days(year, month, calendar) + 1)
    if (not np.array_equal(time.dt.day.values, days)
            or not (time.dt.year.values == year).all()
            or not (time.dt.month.values == month).all()):
        raise ValueError("Expected one daily value in order for %04d-%02d (%s)" %
                         (year, month, calendar))
    return calendar

def convert_to_dt(x):
    if isinstance(x, cftime.datetime):
        return x
    return datetime.strptime(str(x), '%Y-%m-%d %H:%M:%S')

