"""Coverage for the EvEMTBench / CIGRE-MV label loaders and the loader registry.

Label files are tiny CSVs written to ``tmp_path``; the loaders are exercised
through their real path-resolution and parsing logic (no ``read_csv`` mocks).
The registry is checked against the shipped ``config/dataset/*.yaml`` so a
dataset config whose topology has no registered loader fails here, not on the
cluster.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from gridwaveforms.io import registry
from gridwaveforms.io.pf_loader_cigre_mv import PFLoaderCigreMV
from gridwaveforms.io.pf_loader_evemtbench import PFLoaderEvEMTBench
from gridwaveforms.io.pf_loader_protect90 import PFLoaderProtect90

REPO_ROOT = Path(__file__).resolve().parents[2]
LOADERS = [PFLoaderEvEMTBench, PFLoaderCigreMV]

CSV = "general/sim_idx,events/event_start,events/event_type\n3,1.0,flt_1phg_shc\n7,1.5,no_event\n"


def _ds(tmp_path: Path, **overrides) -> SimpleNamespace:
    ds = SimpleNamespace(
        topology="hv_testgrid_110kv",
        raw_foldername="TestGrid110kV",
        preprocessed_directory=str(tmp_path / "pre"),
        raw_directory=str(tmp_path / "raw"),
        tmp_data_directory="",
        labels_foldername="labels",
        labels_filename="settings_clean.csv",
        seperator=",",
        encoding="utf-8",
        decimal=".",
        index_col="",
        sampling_frequency=9600,
        frequency=50,
        duration=2.0,
    )
    for k, v in overrides.items():
        setattr(ds, k, v)
    return ds


def _cfg(ds) -> SimpleNamespace:
    return SimpleNamespace(dataset=ds)


def _write(path: Path, text: str = CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cls", LOADERS)
def test_preprocessed_labels_preferred_over_raw(tmp_path, cls):
    ds = _ds(tmp_path)
    _write(tmp_path / "pre" / "TestGrid110kV" / "settings_clean.csv")
    _write(tmp_path / "raw" / "TestGrid110kV" / "labels" / "settings_clean.csv",
           "general/sim_idx,events/event_start\n99,9.9\n")
    labels = cls(_cfg(ds)).load_labels()
    assert list(labels.index) == [3, 7]


@pytest.mark.parametrize("cls", LOADERS)
def test_raw_labels_used_as_fallback(tmp_path, cls):
    ds = _ds(tmp_path)
    _write(tmp_path / "raw" / "TestGrid110kV" / "labels" / "settings_clean.csv")
    assert list(cls(_cfg(ds)).load_labels().index) == [3, 7]


@pytest.mark.parametrize("cls", LOADERS)
def test_tmp_data_directory_fallback(tmp_path, cls):
    ds = _ds(tmp_path, preprocessed_directory="", raw_directory="",
             tmp_data_directory=str(tmp_path / "tmp"))
    _write(tmp_path / "tmp" / "settings_clean.csv")
    assert list(cls(_cfg(ds)).load_labels().index) == [3, 7]


def test_evemtbench_tmp_labels_subfolder_candidate(tmp_path):
    ds = _ds(tmp_path, preprocessed_directory="", raw_directory="",
             tmp_data_directory=str(tmp_path / "tmp"))
    _write(tmp_path / "tmp" / "TestGrid110kV" / "labels" / "settings_clean.csv")
    assert list(PFLoaderEvEMTBench(_cfg(ds)).load_labels().index) == [3, 7]


def test_evemtbench_tmp_fallback_without_labels_foldername(tmp_path):
    ds = _ds(tmp_path, preprocessed_directory="", raw_directory="",
             tmp_data_directory=str(tmp_path / "tmp"))
    del ds.labels_foldername
    _write(tmp_path / "tmp" / "settings_clean.csv")
    assert list(PFLoaderEvEMTBench(_cfg(ds)).load_labels().index) == [3, 7]


def test_raw_branch_defaults_labels_foldername(tmp_path):
    ds = _ds(tmp_path, preprocessed_directory="")
    del ds.labels_foldername
    _write(tmp_path / "raw" / "TestGrid110kV" / "labels" / "settings_clean.csv")
    for cls in LOADERS:
        assert list(cls(_cfg(ds)).load_labels().index) == [3, 7]


@pytest.mark.parametrize("cls", LOADERS)
def test_missing_labels_lists_every_searched_path(tmp_path, cls):
    ds = _ds(tmp_path, tmp_data_directory=str(tmp_path / "tmp"))
    with pytest.raises(FileNotFoundError, match="Labels file not found") as exc:
        cls(_cfg(ds)).load_labels()
    msg = str(exc.value)
    for cand in cls(_cfg(ds))._labels_path_candidates():
        assert str(cand) in msg


@pytest.mark.parametrize("cls", LOADERS)
def test_no_candidates_without_raw_foldername(tmp_path, cls):
    ds = _ds(tmp_path, raw_foldername="")
    assert cls(_cfg(ds))._labels_path_candidates() == []


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cls", LOADERS)
@pytest.mark.parametrize("index_col", ["", "   ", None, 0, "general/sim_idx"])
def test_index_col_variants_select_sim_idx(tmp_path, cls, index_col):
    ds = _ds(tmp_path, index_col=index_col)
    _write(tmp_path / "pre" / "TestGrid110kV" / "settings_clean.csv")
    labels = cls(_cfg(ds)).load_labels()
    assert labels.index.name == "general/sim_idx"
    assert list(labels.index) == [3, 7]
    assert labels.index.dtype.kind == "i"
    assert labels.loc[7, "events/event_type"] == "no_event"


@pytest.mark.parametrize("cls", LOADERS)
def test_positional_index_col(tmp_path, cls):
    ds = _ds(tmp_path, index_col=1)
    _write(tmp_path / "pre" / "TestGrid110kV" / "settings_clean.csv")
    labels = cls(_cfg(ds)).load_labels()
    assert labels.index.name == "events/event_start"


@pytest.mark.parametrize("cls", LOADERS)
def test_unknown_index_col_raises(tmp_path, cls):
    ds = _ds(tmp_path, index_col="rep_id")
    _write(tmp_path / "pre" / "TestGrid110kV" / "settings_clean.csv")
    with pytest.raises(KeyError, match="index_col='rep_id' not found"):
        cls(_cfg(ds)).load_labels()


@pytest.mark.parametrize("cls", LOADERS)
def test_non_integer_index_is_kept_with_warning(tmp_path, cls, caplog):
    ds = _ds(tmp_path)
    _write(tmp_path / "pre" / "TestGrid110kV" / "settings_clean.csv",
           "name,events/event_start\nrun_a,1.0\nrun_b,2.0\n")
    labels = cls(_cfg(ds)).load_labels()
    assert list(labels.index) == ["run_a", "run_b"]
    assert "Could not cast" in caplog.text


@pytest.mark.parametrize("cls", LOADERS)
def test_non_integral_float_index_is_not_truncated(tmp_path, cls):
    ds = _ds(tmp_path)
    _write(tmp_path / "pre" / "TestGrid110kV" / "settings_clean.csv",
           "id,events/event_start\n1.0,1.0\n1.5,2.0\n")
    labels = cls(_cfg(ds)).load_labels()
    assert labels.index.is_unique
    assert list(labels.index) == [1.0, 1.5]


@pytest.mark.parametrize("cls", LOADERS)
def test_integral_float_index_becomes_int(tmp_path, cls):
    ds = _ds(tmp_path)
    _write(tmp_path / "pre" / "TestGrid110kV" / "settings_clean.csv",
           "id,events/event_start\n1.0,1.0\n2.0,2.0\n")
    labels = cls(_cfg(ds)).load_labels()
    assert labels.index.dtype.kind == "i"
    assert list(labels.index) == [1, 2]


@pytest.mark.parametrize("cls", LOADERS)
def test_semicolon_and_decimal_comma(tmp_path, cls):
    ds = _ds(tmp_path, seperator=";", decimal=",")
    _write(tmp_path / "pre" / "TestGrid110kV" / "settings_clean.csv",
           "id;events/event_start\n1;1,25\n2;0,5\n")
    labels = cls(_cfg(ds)).load_labels()
    assert labels.loc[1, "events/event_start"] == pytest.approx(1.25)
    assert labels["events/event_start"].dtype.kind == "f"


@pytest.mark.parametrize("cls", LOADERS)
def test_load_raw_is_not_supported(tmp_path, cls):
    with pytest.raises(NotImplementedError):
        cls(_cfg(_ds(tmp_path))).load_raw()


def test_metadata_fields(tmp_path):
    ds = _ds(tmp_path, expected_start_time=0.5, samples=19200, graph_filename="g.pickle")
    meta = PFLoaderEvEMTBench(_cfg(ds)).load_metadata()
    assert meta == {
        "topology": "hv_testgrid_110kv", "raw_foldername": "TestGrid110kV",
        "sampling_frequency": 9600, "frequency": 50, "duration": 2.0,
        "expected_start_time": 0.5, "samples": 19200,
        "labels_filename": "settings_clean.csv", "graph_filename": "g.pickle",
    }
    cig = PFLoaderCigreMV(_cfg(_ds(tmp_path))).load_metadata()
    assert cig == {
        "topology": "hv_testgrid_110kv", "raw_foldername": "TestGrid110kV",
        "sampling_frequency": 9600, "frequency": 50, "duration": 2.0,
    }


def test_metadata_tolerates_missing_optional_fields():
    ds = SimpleNamespace(topology="t")
    meta = PFLoaderEvEMTBench(_cfg(ds)).load_metadata()
    assert meta["topology"] == "t"
    assert meta["sampling_frequency"] is None and meta["graph_filename"] is None


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


@pytest.fixture
def isolated_registry(monkeypatch):
    monkeypatch.setattr(registry, "_LOADER_REGISTRY", dict(registry._LOADER_REGISTRY))
    return registry._LOADER_REGISTRY


@pytest.mark.parametrize(
    "topology, cls",
    [
        ("hv_double_line_90kv", PFLoaderProtect90),
        ("test_hv_double_line_90kv", PFLoaderProtect90),
        ("hv_double_line_110kv", PFLoaderEvEMTBench),
        ("hv_testgrid_110kv", PFLoaderEvEMTBench),
        ("ehv_ieee39_transmission_345kv", PFLoaderEvEMTBench),
        ("mv_cigre_distribution_20kv", PFLoaderCigreMV),
        ("test_mv_cigre_distribution_20kv", PFLoaderCigreMV),
    ],
)
def test_builtin_registrations(topology, cls):
    loader = registry.get_loader_for_config(_cfg(SimpleNamespace(topology=topology)))
    assert type(loader) is cls


def test_loader_name_takes_precedence_over_topology():
    ds = SimpleNamespace(topology="hv_double_line_90kv", loader_name="mv_cigre_distribution_20kv")
    assert isinstance(registry.get_loader_for_config(_cfg(ds)), PFLoaderCigreMV)


def test_empty_loader_name_falls_back_to_topology():
    ds = SimpleNamespace(topology="hv_testgrid_110kv", loader_name="")
    assert isinstance(registry.get_loader_for_config(_cfg(ds)), PFLoaderEvEMTBench)


def test_unknown_key_raises_keyerror():
    with pytest.raises(KeyError, match="no_such_grid"):
        registry.get_loader_for_config(_cfg(SimpleNamespace(topology="no_such_grid")))


def test_loader_receives_the_config(isolated_registry):
    class Probe:
        def __init__(self, config):
            self.config = config

    registry.register_loader("probe", Probe)
    cfg = _cfg(SimpleNamespace(topology="probe"))
    assert registry.get_loader_for_config(cfg).config is cfg


def test_reregistering_overwrites_with_warning(isolated_registry, caplog):
    class A:
        def __init__(self, config):
            pass

    class B(A):
        pass

    registry.register_loader("dup", A)
    registry.register_loader("dup", B)
    assert isolated_registry["dup"] is B
    assert "Overwriting existing loader registration" in caplog.text


def _dataset_topologies():
    import yaml

    out = []
    for path in sorted((REPO_ROOT / "src" / "gridwaveforms" / "conf" / "dataset").glob("*.yaml")):
        doc = yaml.safe_load(path.read_text()) or {}
        if "topology" in doc:
            out.append((path.name, doc.get("loader_name") or doc["topology"]))
    return out


@pytest.mark.parametrize(
    "fname, key",
    [p for p in _dataset_topologies() if "template" not in p[1]],
)
def test_every_global_view_dataset_config_has_a_loader(fname, key):
    """create_windows / create_episode_store resolve the loader from the config key.

    The *_template_* grids are line-view only (create_line_windows) and are excluded.
    """
    assert key in registry._LOADER_REGISTRY, f"{fname}: no loader registered for {key!r}"


# --------------------------------------------------------------------------- #
# PROTECT-90 loader against a real (synthetic) file
# --------------------------------------------------------------------------- #


def _p90_cfg(tmp_path: Path) -> SimpleNamespace:
    return _cfg(SimpleNamespace(
        topology="hv_double_line_90kv",
        tmp_data_directory=str(tmp_path),
        labels_filename="hv_double_line_90kv_labels.csv",
        seperator=";", encoding="utf-8", decimal=".", index_col="rep_id",
        sampling_frequency=6400,
    ))


def test_protect90_reads_semicolon_csv_indexed_by_rep_id(tmp_path):
    _write(tmp_path / "hv_double_line_90kv_labels.csv",
           "rep_id;sc_type;sc_location\n10;1;0.25\n11;0;0.5\n")
    labels = PFLoaderProtect90(_p90_cfg(tmp_path)).load_labels()
    assert labels.index.name == "rep_id"
    assert list(labels.index) == [10, 11]
    assert labels.loc[10, "sc_location"] == pytest.approx(0.25)


def test_protect90_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PFLoaderProtect90(_p90_cfg(tmp_path)).load_labels()
