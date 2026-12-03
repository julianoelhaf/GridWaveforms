"""Unit tests for PROTECT-90 windowing support.

Covers the functionality added to window the PROTECT-90 release of the 90 kV
double-line dataset:
  * the `protect90` Hydra dataset config (composes; correct format fields),
  * the numeric `sc_type` -> EventType branch (90 kV topology),
  * the numeric `phase_select` -> phase flags branch (90 kV topology),
  * the feature-group patterns that recognise PROTECT-90 `vol`/`cur` channels.
"""

import os
from types import SimpleNamespace

import pytest

from gridwaveforms.create_windows import FEATURE_GROUP_PATTERNS
from gridwaveforms.io.pf_loader_protect90 import PFLoaderProtect90
from gridwaveforms.schemas.enums import EventType, FaultCategory, PhaseTag
from gridwaveforms.windows_helper import (
    _event_type_from_str,
    _phases_from_select,
    build_feature_groups,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIG_DIR = os.path.join(REPO_ROOT, "src", "gridwaveforms", "conf")


def _cfg_90kv():
    return SimpleNamespace(dataset=SimpleNamespace(topology="hv_double_line_90kv"))


# ----------------------------------------------------------- config composes
def test_protect90_config_composes_with_expected_fields():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="main-config.yaml", overrides=["dataset=protect90"])
    GlobalHydra.instance().clear()

    ds = cfg.dataset
    # topology MUST stay hv_double_line_90kv so the numeric labeling branches apply
    assert ds.topology == "hv_double_line_90kv"
    assert ds.raw_foldername == "PROTECT-90"
    # Zenodo release metadata CSV format (the NHR replica overrides these in its script)
    assert ds.seperator == ","
    assert ds.encoding == "utf-8"
    assert ds.index_col == "sample_id"
    assert ds.labels_filename == "hv_double_line_90kv_labels.csv"
    assert ds.event_start_column == "t_evnt_start"
    # sampling / timing
    assert int(ds.sampling_frequency) == 6400
    assert float(ds.duration) == 1.0
    assert float(ds.expected_start_time) == 0.0


# ------------------------------------------------------ labels CSV formats
def _compose_protect90(overrides):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="main-config.yaml", overrides=["dataset=protect90", *overrides])
    GlobalHydra.instance().clear()
    return cfg



def test_zenodo_release_labels_load_with_default_config(tmp_path):
    # Header and number format of the published hv_double_line_90kv_labels.csv
    (tmp_path / "hv_double_line_90kv_labels.csv").write_text(
        "sample_id,t_evnt_start,t_evnt_end,sc_type,sc_location,phase_select,fault_target\n"
        "0,0.428642,0.694809,2,61.5,1,Line_2_3_a\n"
        "1,0.469852,0.658022,3,12.25,1,Line_2_3_a\n",
        encoding="utf-8",
    )
    cfg = _compose_protect90([f"dataset.tmp_data_directory={tmp_path}"])
    labels = PFLoaderProtect90(cfg).load_labels()
    assert labels.index.name == "sample_id"
    assert list(labels.index) == [0, 1]
    assert labels.loc[1, "t_evnt_start"] == pytest.approx(0.469852)
    assert labels.loc[0, "sc_location"] == pytest.approx(61.5)


def test_replica_labels_load_with_explicit_overrides(tmp_path):
    (tmp_path / "hv_double_line_90kv_labels.csv").write_text(
        "rep_id;t_evnt_start;t_evnt_end;sc_type;sc_location;phase_select;fault_target\n"
        "0;0.428642;0.694809;0;61.5;0;Line_2_3_a\n",
        encoding="utf-8",
    )
    cfg = _compose_protect90(["dataset.seperator=';'", "dataset.index_col=rep_id", f"dataset.tmp_data_directory={tmp_path}"])
    labels = PFLoaderProtect90(cfg).load_labels()
    assert labels.index.name == "rep_id"
    assert labels.loc[0, "t_evnt_start"] == pytest.approx(0.428642)


# --------------------------------------------------- sc_type -> EventType
@pytest.mark.parametrize(
    "sc_type, expected",
    [
        (0, EventType.flt_3ph_shc),
        (1, EventType.flt_2ph_shc),
        (2, EventType.flt_1phg_shc),
        (3, EventType.flt_2phg_shc),
    ],
)
def test_sc_type_maps_to_event_type(sc_type, expected):
    assert _event_type_from_str({"sc_type": sc_type}, _cfg_90kv()) is expected


def test_sc_type_invalid_raises():
    with pytest.raises(ValueError):
        _event_type_from_str({"sc_type": 9}, _cfg_90kv())


# --------------------------------------------- phase_select -> phase flags
@pytest.mark.parametrize(
    "event_type, phase_select, expected",
    [
        (EventType.flt_1phg_shc, 0, (1, 0, 0, PhaseTag.A)),
        (EventType.flt_1phg_shc, 1, (0, 1, 0, PhaseTag.B)),
        (EventType.flt_1phg_shc, 2, (0, 0, 1, PhaseTag.C)),
        (EventType.flt_2ph_shc, 0, (1, 1, 0, PhaseTag.AB)),
        (EventType.flt_2ph_shc, 1, (0, 1, 1, PhaseTag.BC)),
        (EventType.flt_2phg_shc, 2, (1, 0, 1, PhaseTag.CA)),
    ],
)
def test_phase_select_numeric_branch(event_type, phase_select, expected):
    res = _phases_from_select(
        fault_category=FaultCategory.SHORT_CIRCUIT,
        event_type=event_type,
        label_row={"phase_select": phase_select},
        config=_cfg_90kv(),
    )
    assert res == expected


def test_three_phase_is_abc_regardless_of_phase_select():
    res = _phases_from_select(
        fault_category=FaultCategory.SHORT_CIRCUIT,
        event_type=EventType.flt_3ph_shc,
        label_row={},  # phase_select not consulted for 3-phase
        config=_cfg_90kv(),
    )
    assert res == (1, 1, 1, PhaseTag.ABC)


def test_invalid_phase_select_raises():
    with pytest.raises(ValueError):
        _phases_from_select(
            fault_category=FaultCategory.SHORT_CIRCUIT,
            event_type=EventType.flt_1phg_shc,
            label_row={"phase_select": 5},
            config=_cfg_90kv(),
        )


# ------------------------------------------- feature groups (vol/cur naming)
def test_feature_patterns_cover_protect90_naming():
    # PROTECT-90 channel naming, e.g. Bus_3_Line_02_03A_vol_L3_V / _cur_L1_A
    names = [
        "time_s",
        "Bus_1_Line_01_02A_cur_L1_A",
        "Bus_1_Line_01_02A_vol_L1_V",
        "Bus_3_Line_02_03B_cur_L3_A",
        "Bus_3_Line_02_03B_vol_L2_V",
    ]
    groups = build_feature_groups(names, FEATURE_GROUP_PATTERNS)
    # 2 currents, 2 voltages; all four channels are line measurements
    assert len(groups["currents"]) == 2
    assert len(groups["voltages"]) == 2
    assert len(groups["lines"]) == 4
    # voltages and currents must not overlap
    assert set(groups["currents"]).isdisjoint(groups["voltages"])


def test_feature_patterns_still_cover_evemtbench_naming():
    # EvEMTBench naming must keep working (Usec/Isec)
    names = ["Bus_10_Line_01_02_Isec_L1_A", "Bus_10_Line_01_02_Usec_L1_V"]
    groups = build_feature_groups(names, FEATURE_GROUP_PATTERNS)
    assert len(groups["currents"]) == 1
    assert len(groups["voltages"]) == 1
