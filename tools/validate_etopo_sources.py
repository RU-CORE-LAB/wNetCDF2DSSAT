# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
"""Validate copied official sources without trusting transfer sizes alone."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile
import numpy as np
import rasterio
from etopo_source import horizontal_epsg


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve();raw=root/'raw'
    state=json.loads((raw/'download_state.json').read_text());start=time.monotonic();results={}
    for index,(key,metadata) in enumerate(sorted(state.items()),1):
        key=key.replace('\\','/');file=raw/key
        assert file.stat().st_size==metadata['bytes'],file
        h=hashlib.sha256()
        with file.open('rb') as stream:
            while block:=stream.read(8*1024*1024):h.update(block)
        assert h.hexdigest()==metadata['sha256'],file
        results[key]=dict(bytes=file.stat().st_size,sha256=h.hexdigest(),url=metadata['url'],publisher_reference_checksum=metadata['publisher_reference_checksum'])
        if file.suffix=='.tif':
            with rasterio.open(file) as ds:
                assert ds.width==ds.height==3600 and ds.count==1 and horizontal_epsg(ds.crs)==4326
                if key.startswith('etopo_surface/'):
                    from pyproj import CRS
                    crs=CRS.from_user_input(ds.crs)
                    assert crs.is_compound and any(part.is_vertical and part.to_epsg()==3855 for part in crs.sub_crs_list)
                assert abs(ds.res[0]-1/240)<1e-12 and abs(ds.res[1]-1/240)<1e-12
                # GeoTIFF filenames and transforms must agree independently.
                import re
                m=re.search(r'_([NS])(\d{2})([EW])(\d{3})_',file.name)
                north=int(m[2])*(1 if m[1]=='N' else -1);west=int(m[4])*(1 if m[3]=='E' else -1)
                np.testing.assert_allclose([ds.bounds.left,ds.bounds.top,ds.bounds.right,ds.bounds.bottom],[west,north,west+15,north-15],rtol=0,atol=1e-9)
        if index%50==0:print('Verified',index,'/',len(state),round(time.monotonic()-start,1),'seconds',flush=True)
    assert len(results)==578,len(results)
    for kind in ['etopo_surface','etopo_sid']:assert len(list((raw/kind).glob('*.tif')))==288
    archive=raw/'gshhg-shp-2.3.7.zip'
    assert results['gshhg-shp-2.3.7.zip']['sha256']=='8dbbe7e071e77e9e75f2d639239099ebca8d5c16d6a07df8169729d49f15cf41'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        destination=raw/'gshhg';destination.mkdir(exist_ok=True)
        for name in z.namelist():
            if '/f/' in name or name.rsplit('/',1)[-1].upper() in ['LICENSE.TXT','COPYING','README.TXT','LGPL.TXT']:
                target=(destination/name).resolve();assert target.is_relative_to(destination.resolve())
                z.extract(name,destination)
    assert (raw/'gshhg/GSHHS_shp/f/GSHHS_f_L1.shp').exists()
    result=dict(complete=True,source_files=results,all_sha256_match_transferred_sources=True,
                gshhg_matches_installed_baseline_published_checksum=True,all_rasters_geometry_valid=True,seconds=time.monotonic()-start)
    (root/'validation/source_validation.json').write_text(json.dumps(result,indent=2));print('ALL SOURCES VERIFIED',flush=True)


if __name__=='__main__':main()
