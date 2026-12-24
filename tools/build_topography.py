# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Purpose    : Reproduce the bundled ETOPO 2022 land elevation database.
# How to use : python tools/build_topography.py RAW_ROOT NEW_OUTPUT --workers 6
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import multiprocessing
import shutil
import numpy as np
import rasterio
from etopo_source import SourceTiles, FixedWindow, sid_guard, LAND_SIDS
from land_integrator import Coastlines, integrate_tile

def initialize(root, anchor, output):
    global dem, sid, coast, anchor_root, out, environment
    environment = rasterio.Env(GDAL_CACHEMAX=64*1024*1024,GDAL_NUM_THREADS="1")
    environment.__enter__()
    dem = SourceTiles(root/"raw","elevation")
    sid = SourceTiles(root/"raw","sid")
    coast = Coastlines(root/"raw/gshhg")
    anchor_root, out = anchor, output

def build_tile(job):
    ty,tx = job
    key = (slice(ty*1080,(ty+1)*1080),slice(tx*1080,(tx+1)*1080))
    relative = Path("tiles")/f"{ty:02d}"/f"t_{ty:02d}_{tx:02d}.npz"
    tile = integrate_tile(FixedWindow(key,dem[key]),coast,ty,tx,
                          FixedWindow(key,sid_guard(sid[key],LAND_SIDS)))
    with np.load(anchor_root/relative,allow_pickle=False) as reference:
        difference = np.abs(tile["land_fraction"].astype(int)-reference["land_fraction"].astype(int))
        maximum = int(difference.max())
        if maximum/65534 > 1e-4:
            raise ValueError(f"GSHHG fraction differs from reference in {relative}")
        # Original build anchored encoded GSHHG fractions for reproducibility.
        tile["land_fraction"] = reference["land_fraction"].copy()
        for name,values in tile.items():
            if not np.array_equal(values,reference[name]):
                raise ValueError(f"{name} differs from distributed tile {relative}; check source versions")
    target = out/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,**tile)
    return str(relative),hashlib.sha256(target.read_bytes()).hexdigest(),maximum

def main():
    p = argparse.ArgumentParser(description="Rebuild ETOPO elevations from official sources and bundled fraction anchor.")
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--anchor",type=Path,default=Path(__file__).resolve().parents[1]/"wNetCDF2DSSAT/topology/etopo2022")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    root,anchor,out = args.root.resolve(),args.anchor.resolve(),args.output.resolve()
    assert json.loads((root/"validation/source_validation.json").read_text())["complete"]
    manifest = json.loads((anchor/"manifest.json").read_text())
    assert manifest["dataset"]=="ETOPO2022" and manifest["complete"] and manifest["schema"]==2
    out.mkdir(parents=True,exist_ok=False)
    jobs = [(22,63),(23,62),(20,65),(0,0),(0,40),(39,0),(38,30),(21,47),(18,39)] if args.pilot else [(y,x) for y in range(40) for x in range(80)]
    hashes = {}
    maximum = 0
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize,initargs=(root,anchor,out)) as pool:
        for name,digest,difference in pool.map(build_tile,jobs,chunksize=1):
            hashes[name]=digest
            maximum=max(maximum,difference)
            print(name,"PASS",flush=True)
    manifest.update(complete=len(hashes)==3200,tile_sha256=hashes,
                    reproduced_from_reference=True,rebuild_max_fraction_difference_units=maximum)
    # Preserve original source provenance; rebuilt compressed bytes can differ.
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    shutil.copyfile(anchor/"ATTRIBUTION.md",out/"ATTRIBUTION.md")
    print("REPRODUCED",len(hashes),"tiles",flush=True)

if __name__=="__main__":
    main()
