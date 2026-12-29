# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  parallel.py
# Purpose    : Write independent station files using a bounded process pool.
# How to use : ncObj.convert2dssat("out", "historical", 2000, 2000, workers=4)
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

"""Bounded station-level multiprocessing; shared output is owned by the parent."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import multiprocessing
import operator
import os

from tqdm import tqdm


@contextmanager
def _single_thread_libraries():
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1"
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def validate_workers(workers):
    if isinstance(workers, bool):
        raise ValueError("workers must be a positive integer")
    try:
        workers = operator.index(workers)
    except TypeError as exc:
        raise ValueError("workers must be a positive integer") from exc
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    allocation = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if allocation.isdigit() and int(allocation) > 0:
        available = min(available, int(allocation))
    if not 1 <= workers <= available:
        raise ValueError(f"workers must be between 1 and {available} available CPUs")
    return workers


def _initialize_writer(state):
    # Spawn avoids inheriting open NetCDF/HDF5 handles from the main process.
    global _writer
    from .convert import nc2wth
    _writer = nc2wth()
    _writer.__dict__.update(state)


def _write_batch(year, batch):
    from .convert import nc2wth
    _writer.TAV = {}
    _writer.TAMP = {}
    for station, frame in batch:
        nc2wth._write_grid(_writer, year, station, frame)
    return len(batch), _writer.TAV, _writer.TAMP


def write_stations(converter, year, workers):
    workers = validate_workers(workers)
    fields = ("GB_output_path", "GB_model_detail", "GB_climate_variable_name",
              "GB_climate_coordinates_name", "startYear", "endYear", "time_in_file",
              "experiment_process", "tb_historical_global_T", "debug_level", "blank")
    state = {name: getattr(converter, name) for name in fields}
    stations = converter.latlon_convert[["Grid_NO", "Latitude", "Longitude"]]
    if stations.Grid_NO.duplicated().any() or stations.duplicated(["Latitude", "Longitude"]).any():
        raise ValueError("Parallel conversion requires unique station IDs and coordinates")
    lat = converter.GB_climate_coordinates_name["lat"]
    lon = converter.GB_climate_coordinates_name["lon"]
    # Group once, rather than scanning the entire annual table for every station.
    frame = converter.GB_dataset_1y
    indices = frame.groupby([lat, lon], sort=False).indices
    columns = list(dict.fromkeys(["topo", *converter.GB_climate_variable_name.values()]))
    column_indices = frame.columns.get_indexer(columns)
    if (column_indices < 0).any():
        raise ValueError("Annual weather table is missing required columns")

    def batches():
        batch = []
        for station in stations.to_dict("records"):
            key = (station["Latitude"], station["Longitude"])
            batch.append((station, frame.iloc[indices[key], column_indices]))
            if len(batch) == 16:
                yield batch
                batch = []
        if batch:
            yield batch

    tasks = iter(batches())
    # Keep at most two batches per worker in flight, regardless of domain size.
    with _single_thread_libraries(), ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_initialize_writer, initargs=(state,)) as pool:
        pending = set()
        with tqdm(total=len(stations), desc=f"WTH ({workers} workers)") as progress:
            try:
                for _ in range(2 * workers):
                    batch = next(tasks, None)
                    if batch is None:
                        break
                    pending.add(pool.submit(_write_batch, year, batch))
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        count, tav, tamp = future.result()
                        for station, value in tav.items():
                            converter.TAV[station] = converter.TAV.get(station, 0) + value
                            converter.TAMP[station] = converter.TAMP.get(station, 0) + tamp[station]
                        progress.update(count)
                        batch = next(tasks, None)
                        if batch is not None:
                            pending.add(pool.submit(_write_batch, year, batch))
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
    # Keep historical table row order identical to deterministic station order.
    for name in ("TAV", "TAMP"):
        values = getattr(converter, name)
        setattr(converter, name, {key: values[key] for key in stations.Grid_NO if key in values})
