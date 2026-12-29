# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  quality_control.py
# Purpose    : Report WTH date and weather flags without changing data.
# How to use : from wNetCDF2DSSAT import QC
#              QC("360_day", 2000, 2000).check_directory("out", "review.csv")
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

from pathlib import Path
import csv
import io
from collections import Counter
from functools import lru_cache
import numpy as np
from .calendar_utils import calendar_name, month_days

NAMES  = "T2M TMAX TMIN TDEW RH2M RAIN WIND SRAD".split()
LIMITS = dict(RAIN=500, WIND=100, SRAD=50)

@lru_cache(maxsize=32)
def expected(start, end, cal):
    return np.concatenate([year*1000 + np.arange(1, 1 + sum(
        month_days(year, m, cal) for m in range(1,13))) for year in range(start,end+1)])


def screen(body, dates, limits):
    a=np.loadtxt(io.BytesIO(body),comments=None,ndmin=2)
    if a.shape[1]!=9 or not np.isfinite(a[:,0]).all() or not np.equal(a[:,0],np.floor(a[:,0])).all():
        raise ValueError('Invalid WTH columns or date')
    day=a[:,0].astype(np.int64)
    if not np.array_equal(day,dates):
        for d in np.setdiff1d(dates,day):yield int(d),'DATE_MISSING',''
        for d in np.setdiff1d(day,dates):yield int(d),'DATE_OUTSIDE_CALENDAR',''
        u,n=np.unique(day,return_counts=True)
        for d in u[n>1]:yield int(d),'DATE_DUPLICATE',str(n[u==d][0])
        for i in np.flatnonzero(np.diff(day)<0)+1:yield int(day[i]),'DATE_ORDER',''
    x=a[:,1:].T
    valid=np.isfinite(x)&(x!=-99)
    def flag(mask,name,*cols):
        for i in np.flatnonzero(mask):
            yield int(day[i]),name,' '.join(str(x[j,i]) for j in cols)
    for j,name in enumerate(NAMES):
        yield from flag(x[j]==-99,name+'_MISSING',j)
        yield from flag(~np.isfinite(x[j]),name+'_NONFINITE',j)
    for left,right in [(2,0),(0,1),(2,1)]:
        yield from flag(valid[left]&valid[right]&(x[left]>x[right]),NAMES[left]+'_GT_'+NAMES[right],left,right)
    yield from flag(valid[3]&valid[0]&(x[3]>x[0]+0.100001),'TDEW_GT_T2M_REVIEW',3,0)
    yield from flag(valid[4]&((x[4]<0)|(x[4]>100)),'RH2M_RANGE',4)
    for j,name in enumerate(NAMES[5:],5):
        yield from flag(valid[j]&(x[j]<0),name+'_NEGATIVE',j)
        yield from flag(valid[j]&(x[j]>limits[name]),name+'_HIGH_REVIEW',j)


### CLASS :: Check generated weather files without editing any weather value
class QC:
    def __init__(self, calendar="standard", start_year=None, end_year=None, **limits):
        self.calendar = calendar_name(calendar)
        self.start    = start_year
        self.end      = end_year
        if set(limits) - set(LIMITS) or any(not np.isfinite(v) or v < 0 for v in limits.values()):
            raise ValueError("Use non-negative RAIN, WIND or SRAD limits")
        self.limits = {**LIMITS, **limits}

    def check_file(self, filename):
        file = Path(filename)
        head, sep, data = file.read_bytes().partition(b"@  DATE")
        columns, _, body = data.partition(b"\n")
        if not sep or columns.decode().split() != NAMES or not body.strip():
            raise ValueError("Invalid weather file: %s" % file)
        header = head.split(b"@ INSI")
        if len(header) != 2 or len(header[1].splitlines()) < 2:
            raise ValueError("Invalid station header: %s" % file)
        station = header[1].splitlines()[1].split()[0].decode()
        if station != file.stem[:4]:
            raise ValueError("Station ID differs from filename: %s" % file)
        start = self.start or int(body.lstrip()[:4])
        end   = self.end or int(body.rstrip().splitlines()[-1].lstrip()[:4])
        dates = expected(start, end, self.calendar)
        return [dict(file=str(file), station=station, date=day, flag=flag, value=value)
                for day, flag, value in screen(body, dates, self.limits)]

    def check_directory(self, folder, report=None):
        from contextlib import nullcontext
        files = sorted(Path(folder).rglob("*.WTH"))
        if not files:
            raise FileNotFoundError("No WTH files in %s" % folder)
        counts = Counter()
        if report and (Path(report).suffix.lower() != ".csv" or Path(report).is_symlink()):
            raise ValueError("Use a separate CSV report file")
        with (open(report, "x", newline="", encoding="utf-8") if report else nullcontext()) as f:
            if f:
                writer = csv.DictWriter(f, fieldnames=["file","station","date","flag","value"])
                writer.writeheader()
            for file in files:
                events = self.check_file(file)
                counts.update(row["flag"] for row in events)
                if f:
                    writer.writerows(events)
        return dict(files=len(files), flags=dict(counts), report=str(report) if report else None)
