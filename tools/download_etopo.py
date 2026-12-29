# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
"""Download official ETOPO 2022 surface/SID tiles and identical GSHHG source."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request

BASE = 'https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/'
GSHHG = 'https://github.com/GenericMappingTools/gshhg-gmt/releases/download/2.3.7/gshhg-shp-2.3.7.zip'
GSHHG_SHA = '8dbbe7e071e77e9e75f2d639239099ebca8d5c16d6a07df8169729d49f15cf41'


def main():
    p = argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('--workers',type=int,default=8)
    a=p.parse_args(); raw=a.root/'raw'; raw.mkdir(parents=True,exist_ok=True)
    state_file=raw/'download_state.json'
    state=json.loads(state_file.read_text()) if state_file.exists() else {}
    state={key.replace('\\','/'):value for key,value in state.items()}
    lock=threading.Lock(); jobs=[]; start=time.monotonic()
    for folder,suffix,target in [('15s_surface_elev_gtif','surface','etopo_surface'),('15s_surface_sid_gtif','surface_sid','etopo_sid')]:
        url=BASE+'data/15s/'+folder+'/'
        with urllib.request.urlopen(url,timeout=60) as response:html=response.read().decode()
        names=sorted(set(re.findall(r'ETOPO_2022_v1_15s_[NS]\d{2}[EW]\d{3}_'+suffix+r'\.tif',html)))
        assert len(names)==288,(folder,len(names))
        (raw/(target+'_index.html')).write_text(html)
        jobs.extend((url+n,raw/target/n,None) for n in names)
    jobs += [(GSHHG,raw/'gshhg-shp-2.3.7.zip',GSHHG_SHA),
             (BASE+'docs/1.2%20ETOPO%202022%20User%20Guide.pdf',raw/'ETOPO_2022_User_Guide.pdf',None)]

    def fetch(job):
        url,path,official=job; key=path.relative_to(raw).as_posix(); path.parent.mkdir(parents=True,exist_ok=True)
        old=state.get(key)
        if old and path.exists() and path.stat().st_size==old['bytes'] and path.stat().st_mtime_ns==old['mtime_ns']:
            return key,old['bytes'],True
        partial=path.with_suffix(path.suffix+'.part')
        for attempt in range(8):
            try:
                offset=partial.stat().st_size if partial.exists() else 0
                headers={'User-Agent':'RU-CORE-topography-comparison/1.0','Accept-Encoding':'identity'}
                if offset:headers['Range']=f'bytes={offset}-'
                request=urllib.request.Request(url,headers=headers)
                with urllib.request.urlopen(request,timeout=90) as response:
                    status=response.status; tag=response.headers.get('ETag'); modified=response.headers.get('Last-Modified')
                    if status==206:
                        match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                        if not match or int(match[1])!=offset:raise ValueError('Invalid resume range')
                        expected=int(match[3]); mode='ab'
                    elif status==200:
                        offset=0; expected=int(response.headers['Content-Length']) if response.headers.get('Content-Length') else None; mode='wb'
                    else:raise ValueError(f'HTTP {status}')
                    with partial.open(mode) as stream:
                        while chunk:=response.read(1024*1024):stream.write(chunk)
                if expected is not None and partial.stat().st_size!=expected:raise ValueError('Truncated source')
                h=hashlib.sha256()
                with partial.open('rb') as stream:
                    while chunk:=stream.read(8*1024*1024):h.update(chunk)
                if official and h.hexdigest()!=official:raise ValueError('Publisher checksum mismatch')
                with partial.open('rb') as stream:magic=stream.read(4)
                if path.suffix=='.tif' and magic not in (b'II*\0',b'MM\0*',b'II+\0',b'MM\0+'):
                    raise ValueError('Not a TIFF file')
                partial.replace(path)
                item=dict(url=url,bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,sha256=h.hexdigest(),
                          etag=tag,last_modified=modified,publisher_reference_checksum=official is not None)
                with lock:
                    state[key]=item; temporary=state_file.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2));temporary.replace(state_file)
                return key,item['bytes'],False
            except Exception as exc:
                if attempt==7:raise RuntimeError(f'{key}: {exc}') from exc
                time.sleep(min(20,2**attempt))

    completed=0; byte_count=0; errors=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(fetch,job):job for job in jobs}
        for future in as_completed(futures):
            try:
                key,size,cached=future.result();completed+=1;byte_count+=size
                if completed%10==0 or completed==len(jobs):
                    print(f'{completed}/{len(jobs)} files; {byte_count/1e9:.3f} GB verified; {time.monotonic()-start:.1f}s',flush=True)
            except Exception as exc:errors.append(str(exc));print('ERROR',exc,flush=True)
    report=dict(complete=not errors and completed==len(jobs),files=completed,bytes=byte_count,seconds=time.monotonic()-start,errors=errors)
    (raw/'download_result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if not report['complete']:raise SystemExit(1)


if __name__=='__main__':main()
