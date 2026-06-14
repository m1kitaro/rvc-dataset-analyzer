"""RVC データセット分析ツール(感情カバレッジ可視化)。"""
from .io import DatasetSpec, Segment, list_stems, load_segment, iter_segments
from .features import aggregate, AggregatedSegment, feature_blocks, column_names
from .embed import (
    embed, EmbedResult, WeightConfig, ScalerParams,
    preprocess_vectors, save_scaler, load_scaler, apply_scaler,
)
from .viz import (
    write_html, build_figure,
    write_mode_b_html, build_mode_b_figure,
    write_excitement_html, build_excitement_figure,
    write_quality_html, build_quality_figure,
)

__all__ = [
    "DatasetSpec", "Segment", "list_stems", "load_segment", "iter_segments",
    "aggregate", "AggregatedSegment", "feature_blocks", "column_names",
    "embed", "EmbedResult", "WeightConfig", "ScalerParams",
    "preprocess_vectors", "save_scaler", "load_scaler", "apply_scaler",
    "write_html", "build_figure",
    "write_mode_b_html", "build_mode_b_figure",
    "write_excitement_html", "build_excitement_figure",
    "write_quality_html", "build_quality_figure",
]
