"""
ERA5 from an AIFS checkpoint's own training zarrs: initial conditions,
verification and time-varying ("loaded") forcings, one date at a time. Used by
aifs3_model.AIFS3ZarrModel (`exp.aifs_ic_source: training_zarr`).

A checkpoint trained by anemoi-training records the dataset it was trained on
in its metadata, e.g. for the 37-level T1 model a join of three zarrs:

    join:
      - {dataset: .../era5-o96-1979-2023-6h-v8.zarr, select: [10u, 10v, ...], start: ..., end: ...}
      - {dataset: .../era5-o96-37lev-...-s4.zarr, select: [q_1, ..., t_1000, ...]}
      - .../era5-o96-stl1-....zarr                        (every variable)

`join_spec` reads that list and `TrainingZarr` reads the same fields from the
same files, so the solver sees exactly what training saw, on the checkpoint's
grid, with no GRIB and no network. Join semantics follow anemoi-datasets: a
variable present in several members is taken from the last one. Paths can be
remapped (`path_overrides`, keyed by the file's base name) when the zarrs have
moved.

A dataset can also be a `concat` of such joins in time, e.g. the 1979-2023
training zarrs followed by their 2024+ extensions:

    concat:
      - join: [{dataset: .../v8.zarr, select: [...]}, ...]          # 1979-2023
      - join: [{dataset: .../v8ext-2024-...zarr, select: [...]}, ...]  # 2024-2026

`dataset_spec` returns one join spec per segment (one segment when there is
no concat), and `open_training_zarr` reads each date from the first segment
whose every member holds it.

Only numpy and zarr are imported here, so the reader is testable on CPU
without anemoi.
"""
import datetime
import os

import numpy as np


def _set_options(options: dict) -> set:
    """The keys of an anemoi-datasets options dict that are actually set.
    anemoi-training writes empty defaults such as `drop: []` into every
    checkpoint; those change nothing and must not be rejected."""
    return {k for k, v in options.items() if v not in (None, [], {})}


def _training_dataset(config: dict, dataset_name: str):
    """The training dataset entry of `dataset_name` in a checkpoint's metadata
    `config`, in the multi-dataset layout
    (`dataloader.training.datasets.<name>.dataset_config.dataset`) or the older
    single-dataset one (`dataloader.training.dataset`)."""
    training = config["dataloader"]["training"]
    if "datasets" in training:
        return training["datasets"][dataset_name]["dataset_config"]["dataset"]
    return training["dataset"]


def dataset_spec(config: dict, dataset_name: str = "data") -> list:
    """[join spec, ...] for the training dataset of `dataset_name` in a
    checkpoint's metadata `config` (anemoi-training's config, as stored in the
    checkpoint): one join spec (see `join_spec`) per segment of a `concat`,
    or a single one when the dataset is not a concat."""
    dataset = _training_dataset(config, dataset_name)
    if isinstance(dataset, dict) and "concat" in dataset:
        unknown = _set_options(dataset) - {"concat"}
        if unknown:
            raise NotImplementedError(f"training dataset concat options {sorted(unknown)} are not supported")
        return [_join(segment) for segment in dataset["concat"]]
    return [_join(dataset)]


def join_spec(config: dict, dataset_name: str = "data") -> list:
    """[(path, select or None), ...] for the training dataset of `dataset_name`
    in a checkpoint's metadata `config`; the dataset is a `join` list or a
    single member. A `concat` dataset has several joins: use `dataset_spec`."""
    dataset = _training_dataset(config, dataset_name)
    if isinstance(dataset, dict) and "concat" in dataset:
        raise NotImplementedError("the training dataset is a concat: use dataset_spec")
    return _join(dataset)


def _join(dataset) -> list:
    """[(path, select or None), ...] for one join (or single member)."""
    if isinstance(dataset, dict) and "join" in dataset:
        unknown = _set_options(dataset) - {"join", "start", "end"}
        if unknown:
            raise NotImplementedError(f"training dataset join options {sorted(unknown)} are not supported")
        members = dataset["join"]
    else:
        members = [dataset]
    spec = []
    for member in members:
        if isinstance(member, str):
            spec.append((member, None))
        elif isinstance(member, dict) and isinstance(member.get("dataset"), str):
            unknown = _set_options(member) - {"dataset", "select", "start", "end"}
            if unknown:
                raise NotImplementedError(f"training dataset member options {sorted(unknown)} are not supported")
            select = member.get("select")
            spec.append((member["dataset"], tuple(select) if select is not None else None))
        else:
            raise NotImplementedError(f"unsupported training dataset member: {member!r}")
    return spec


def _to_naive_utc(date: datetime.datetime) -> np.datetime64:
    if date.tzinfo is not None:
        date = date.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return np.datetime64(date, "s")


class TrainingZarr:
    """The fields of a training join at one date: `fields(date)` ->
    {variable: (n_points,) float32 array}. Reads one (n_vars, n_points)
    chunk per member per date and keeps the last `cache_size` dates."""

    def __init__(self, spec: list, path_overrides: dict = None, cache_size: int = 64):
        import zarr

        overrides = dict(path_overrides or {})
        self._members = []
        owner = {}  # variable -> member index (last member wins, as in anemoi-datasets' join)
        grid = None
        for path, select in spec:
            path = overrides.get(os.path.basename(path.rstrip("/")), path)
            z = zarr.open(path, mode="r")
            names = list(z.attrs["variables"])
            if select is not None:
                missing = sorted(set(select) - set(names))
                if missing:
                    raise ValueError(f"{path}: selected variables not in the zarr: {missing}")
            keep = [n for n in names if select is None or n in select]
            dates = np.asarray(z["dates"][:]).astype("datetime64[s]")
            lat, lon = np.asarray(z["latitudes"][:]), np.asarray(z["longitudes"][:])
            if grid is None:
                grid = (lat, lon)
            elif not (np.array_equal(lat, grid[0]) and np.array_equal(lon, grid[1])):
                raise ValueError(f"{path}: grid differs from the first member of the join")
            for name in keep:
                owner[name] = len(self._members)
            self._members.append({"path": path, "data": z["data"], "dates": dates,
                                  "index": {n: names.index(n) for n in keep}})
        for i, member in enumerate(self._members):
            member["take"] = {n: k for n, k in member["index"].items() if owner[n] == i}
        self.variables = sorted(owner)
        self.latitudes, self.longitudes = grid
        self._cache: dict = {}
        self._cache_size = cache_size

    def has_date(self, date: datetime.datetime) -> bool:
        """True when every member of the join holds `date`."""
        key = _to_naive_utc(date)
        for member in self._members:
            i = int(np.searchsorted(member["dates"], key))
            if i >= len(member["dates"]) or member["dates"][i] != key:
                return False
        return True

    def fields(self, date: datetime.datetime) -> dict:
        key = _to_naive_utc(date)
        if key not in self._cache:
            out = {}
            for member in self._members:
                i = int(np.searchsorted(member["dates"], key))
                if i >= len(member["dates"]) or member["dates"][i] != key:
                    raise ValueError(f"{date} is not a date in {member['path']}")
                if member["take"]:
                    block = np.asarray(member["data"][i, :, 0, :])  # (n_vars, n_points), ensemble member 0
                    out.update({n: block[k].astype(np.float32) for n, k in member["take"].items()})
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = out
        return self._cache[key]


class ConcatTrainingZarr:
    """A `concat` of TrainingZarr joins in time, with TrainingZarr's interface
    (`variables`, `latitudes`, `longitudes`, `fields`). Each date is read from
    the first segment whose every member holds it. As anemoi-datasets' concat
    requires, every segment has the same variables on the same grid."""

    def __init__(self, segments: list):
        if not segments:
            raise ValueError("a concat needs at least one segment")
        first = segments[0]
        for k, seg in enumerate(segments[1:], 1):
            if seg.variables != first.variables:
                diff = sorted(set(seg.variables) ^ set(first.variables))
                raise ValueError(f"concat segment {k} has different variables from segment 0: {diff}")
            if not (np.array_equal(seg.latitudes, first.latitudes)
                    and np.array_equal(seg.longitudes, first.longitudes)):
                raise ValueError(f"concat segment {k} grid differs from segment 0")
        self.segments = list(segments)
        self.variables = first.variables
        self.latitudes, self.longitudes = first.latitudes, first.longitudes

    def has_date(self, date: datetime.datetime) -> bool:
        return any(seg.has_date(date) for seg in self.segments)

    def fields(self, date: datetime.datetime) -> dict:
        for seg in self.segments:
            if seg.has_date(date):
                return seg.fields(date)
        raise ValueError(f"{date} is not a date in any segment of the training concat")


def open_training_zarr(segments: list, path_overrides: dict = None, cache_size: int = 64):
    """A TrainingZarr for a single join spec in `segments` (as `dataset_spec`
    returns), else a ConcatTrainingZarr of one TrainingZarr per segment."""
    readers = [TrainingZarr(spec, path_overrides, cache_size) for spec in segments]
    return readers[0] if len(readers) == 1 else ConcatTrainingZarr(readers)


class TrainingZarrIC:
    """The IC/verification reader interface the driver uses for AIFS
    (`build_input_state`, `read_single_date_fields`, as aifs_ic/aifs3_ic),
    backed by a TrainingZarr. `inputs`: the checkpoint's non-computed input
    variables; `lagged`: the input time offsets (timedeltas, e.g. -6 h, 0)."""

    def __init__(self, zarr: TrainingZarr, inputs: list, lagged: list):
        missing = sorted(set(inputs) - set(zarr.variables))
        if missing:
            raise ValueError(f"checkpoint inputs missing from the training zarrs: {missing}")
        self.zarr = zarr
        self.inputs = list(inputs)
        self.lagged = list(lagged)

    def build_input_state(self, runner, date: datetime.datetime, cache_dir=None, lagged: bool = True) -> dict:
        """anemoi State at `date`: every non-computed input at each lagged
        date, shape (n_lagged, n_points). `runner`/`cache_dir` are unused (kept
        for the aifs_ic interface)."""
        if not lagged:
            raise NotImplementedError("the training-zarr reader always builds the lagged state")
        per_date = [self.zarr.fields(date + h) for h in self.lagged]
        fields = {v: np.stack([f[v] for f in per_date]) for v in self.inputs}
        return {"date": date, "latitudes": self.zarr.latitudes, "longitudes": self.zarr.longitudes,
                "fields": fields}

    def read_single_date_fields(self, runner, date: datetime.datetime, cache_dir=None) -> dict:
        """{variable: (n_points,)} at `date`: every field in the join (inputs,
        diagnostics such as w and the upper q levels, forcings)."""
        return self.zarr.fields(date)


class ZarrForcings:
    """Drop-in for anemoi-inference's CoupledForcings (same `variables`,
    `mask`, `kinds` and `load_forcings_array`), reading the time-varying
    forcings (e.g. cvh, cvl, lai_hv, lai_lv, slt, fsr) from the training zarrs
    instead of an anemoi input source."""

    def __init__(self, zarr: TrainingZarr, variables: list, mask):
        missing = sorted(set(variables) - set(zarr.variables))
        if missing:
            raise ValueError(f"forcings missing from the training zarrs: {missing}")
        self.zarr = zarr
        self.variables = list(variables)
        self.mask = mask
        self.kinds = dict(retrieved=True)

    def __repr__(self):
        return f"ZarrForcings({self.variables})"

    def load_forcings_array(self, dates, current_state=None) -> np.ndarray:
        """(n_variables, n_dates, n_points) float32."""
        per_date = [self.zarr.fields(d) for d in dates]
        return np.stack([np.stack([f[v] for f in per_date]) for v in self.variables]).astype(np.float32)
