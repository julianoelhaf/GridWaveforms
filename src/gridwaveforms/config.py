from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

WandbMode = Literal["disabled", "offline", "online"]


@dataclass
class ClusterConfig:
    port: int


@dataclass
class DatasetConfig:
    # ------------------------------------------------------------------
    # Dataset identity
    # ------------------------------------------------------------------
    # Internal topology name used by the code, configs, loaders, and models.
    # Example: "mv_cigre_distribution_20kv"
    topology: str

    # Raw dataset folder name on disk.
    # Example: "CigreMVGrid", "DoubleLine", "IEEE39BusSystem", "TestGrid110kV"
    raw_foldername: str = ""

    # ------------------------------------------------------------------
    # Root directories
    # ------------------------------------------------------------------
    # Main dataset workspace, e.g. data
    dataset_directory: str = ""

    # Root directory containing raw datasets, e.g. /home/.../datasets/raw
    raw_directory: str = ""

    # Root directory for preprocessed outputs, e.g. /home/.../datasets/preprocessed
    preprocessed_directory: str = ""

    # Root directory for windowed outputs, e.g. /home/.../datasets/windows
    windows_directory: str = ""

    # Temporary/staging directory, e.g. /home/.../datasets/tmp
    tmp_data_directory: str = ""

    # ------------------------------------------------------------------
    # Backward-compatible path fields
    # ------------------------------------------------------------------
    # Existing scripts still use these fields. Keep them for compatibility.
    data_directory: str = ""
    data_samples_foldername: str = "data"

    # Folder names inside each raw dataset folder
    labels_foldername: str = "labels"
    graphs_foldername: str = "graphs"

    labels_filename: str = "settings_clean.csv"
    graph_filename: str = "graph_benchmark.pickle"

    # ------------------------------------------------------------------
    # CSV parsing
    # ------------------------------------------------------------------
    seperator: str = ","
    decimal: str = "."
    encoding: str = "utf-8"
    file_ending: str = ".csv"
    index_col: str = ""

    # ------------------------------------------------------------------
    # Time / sampling metadata
    # ------------------------------------------------------------------
    sampling_frequency: int = 0
    frequency: int = 0
    duration: float = 0.0
    expected_start_time: float = 0.0
    samples: int = 0
    nominal_frequency_hz: Optional[float] = None

    time_top_label: str = ""
    expected_name: str = ""
    event_start_column: str = ""

    # ------------------------------------------------------------------
    # Validation / column parsing
    # ------------------------------------------------------------------
    additional: int = 1
    multiple_of: int = 1

    feeder_regex: str = ""
    sub_regex: str = ""
    # Optional: element grammar for the multi_grid line view (e.g. MainLn_{from}_{to}_{circuit}).
    line_regex: str = ""
    feeder_types: List[str] = field(default_factory=list)

    units_allowed: List[str] = field(default_factory=list)
    quantity_map: Dict[str, str] = field(default_factory=dict)
    phase_map: Dict[str, str] = field(default_factory=dict)


@dataclass
class DataSparsityConfig:
    bus_failure_id: int
    current_loss: bool
    downsampling_factor: int
    phase_failure_id: str
    relay_failure_ids: List[int]
    voltage_loss: bool
    zeroing_duration_s: float


@dataclass
class ModelConfig:
    model_directory: str
    save_logits: bool
    model_type: str
    model_name: str
    models_out_path: str
    outputs_dir: str

    hidden_size: int
    num_layers: int
    bidirectional: bool
    dropout: float

    n_jobs: int

    mlp: Dict[str, int | float | str | List[int] | None]
    hgb: Dict[str, int | float | str | None]


@dataclass(slots=True)
class TrainingConfig:
    target_label: str
    n_splits: int
    split_seed: int
    stratify: bool

    test_size: float
    val_size: float

    seeds: List[int]

    epochs: int
    batch_size: int
    learning_rate: float

    binary_threshold: float
    weight_decay: float

    feature_groups_include: List[str]
    materialize_feature_filters: bool

    # All three are Optional so the YAML can leave them null and let
    # gridwaveforms.data.dataloader.make_dataloader derive them at runtime
    # (worker count from the SLURM allocation, pinning from CUDA availability).
    # Which windowed format to read; see gridwaveforms.api._resolve_source.
    window_source: Optional[str]

    num_workers: Optional[int]
    prefetch_factor: Optional[int]
    pin_memory: Optional[bool]

    random_state: int


@dataclass
class WindowExtractionConfig:
    period_of_interest: Optional[float]
    step_length_seconds: Optional[float]
    window_length: Optional[float]

    # Existing scripts use this as a relative folder under dataset.dataset_directory.
    # For the new layout, set this to something like:
    #   windows/CigreMVGrid
    windows_local_dir: str

    # When True, filter training windows to fault_start only (fault inception moment).
    # When False (default), keep all fault-present windows for training.
    fault_start_only: bool = False
    window_cycles: Optional[float] = None
    step_cycles: Optional[float] = None
    nominal_frequency_hz: Optional[float] = None
    alignment: Optional[str] = None
    crop_boundary: str = "fitted_grid"
    mode: str = "sliding"


@dataclass
class TrackingConfig:
    use_wandb: bool
    mode: WandbMode
    project: str
    entity: str


@dataclass
class AnalysisConfig:
    run_subgroup: bool = False


@dataclass
class PathsConfig:
    benchmark_root: str = ""


@dataclass
class AblationConfig:
    enabled: bool = False
    mode: str = "full"  # full | single_relay | relay_subset | drop_one_relay
    relay_index: Optional[int] = None
    relay_indices: List[int] = field(default_factory=list)
    n_relays: int = 0
    features_per_relay: int = 0


@dataclass
class MainConfig:
    batch_size: int
    cluster: ClusterConfig
    data_sparsity: DataSparsityConfig
    dataset: DatasetConfig
    model: ModelConfig
    paths: PathsConfig
    training: TrainingConfig
    window_extraction: WindowExtractionConfig

    direct_waveform_write: bool = False

    # Optional groups. They may not exist in all YAML configs.
    tracking: TrackingConfig = field(
        default_factory=lambda: TrackingConfig(
            use_wandb=False,
            mode="disabled",
            project="",
            entity="",
        )
    )
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)

    def copy(self) -> "MainConfig":
        return deepcopy(self)