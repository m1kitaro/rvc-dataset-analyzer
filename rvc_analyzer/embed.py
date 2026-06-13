"""標準化 → ブロック重み付け → UMAP 2D化。

次元数の不均衡(hubert 256 次元 vs f0/音量 数次元)対策がここの肝:
 1. 列ごとに z-score 標準化(平均0/分散1)
 2. ブロック(hubert/f0/volume)ごとに重み。各ブロックを sqrt(列数) で割って
    「ブロックの総分散」を揃えたうえで、ユーザ指定の重みを掛ける。
    → これをしないと hubert がユークリッド距離を支配し、感情(f0/音量)が埋もれる。
 3. feature_set で "combined"/"hubert"/"prosody" を切替(段階的に見るための仕組み)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import feature_blocks


@dataclass
class WeightConfig:
    hubert: float = 1.0
    f0: float = 1.0
    volume: float = 1.0

    @classmethod
    def from_feature_set(cls, name: str) -> "WeightConfig":
        name = name.lower()
        if name in ("combined", "all"):
            return cls(1.0, 1.0, 1.0)
        if name == "hubert":
            return cls(1.0, 0.0, 0.0)
        if name in ("prosody", "f0vol", "emotion"):
            return cls(0.0, 1.0, 1.0)
        raise ValueError(f"未知の feature_set: {name}")


def impute_nan(X: np.ndarray, col_median: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """列中央値で NaN 補完(ほぼ無声セグメントの f0/音量 統計など)。"""
    X = X.copy()
    if col_median is None:
        computed = np.nanmedian(X, axis=0)
        col_median = np.where(np.isnan(computed), 0.0, computed)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(col_median, idx[1])
    return X, col_median


def standardize(X: np.ndarray):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std, mean, std


def apply_block_weights(Xz: np.ndarray, weights: WeightConfig, hubert_dim: int) -> np.ndarray:
    """各ブロックを sqrt(列数) で正規化してから重みを掛ける。"""
    blocks = feature_blocks(hubert_dim)
    out = Xz.copy()
    wmap = {"hubert": weights.hubert, "f0": weights.f0, "volume": weights.volume}
    for name, sl in blocks.items():
        n_cols = sl.stop - sl.start
        if n_cols <= 0:
            continue
        out[:, sl] = out[:, sl] * (wmap[name] / np.sqrt(n_cols))
    return out


@dataclass
class ScalerParams:
    """モードA で推定した前処理パラメータ(モードB で同じ空間に写像するために保存)。"""
    mean: np.ndarray
    std: np.ndarray
    col_median: np.ndarray
    weights: WeightConfig
    hubert_dim: int
    feature_set: str = "combined"


@dataclass
class EmbedResult:
    coords: np.ndarray             # (N,2)
    Xz: np.ndarray                 # 標準化+重み付け後の高次元(距離スコア計算に再利用)
    mean: np.ndarray
    std: np.ndarray
    col_median: np.ndarray
    weights: WeightConfig
    hubert_dim: int
    feature_set: str = "combined"

    @property
    def scaler(self) -> ScalerParams:
        return ScalerParams(
            mean=self.mean,
            std=self.std,
            col_median=self.col_median,
            weights=self.weights,
            hubert_dim=self.hubert_dim,
            feature_set=self.feature_set,
        )


def preprocess_vectors(
    X: np.ndarray,
    *,
    weights: WeightConfig,
    hubert_dim: int,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
    col_median: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """impute → standardize → block weights。mean/std/col_median 省略時は X から推定。"""
    fit = mean is None or std is None or col_median is None
    X, col_median = impute_nan(X, col_median=None if fit else col_median)
    if fit:
        Xz, mean, std = standardize(X)
    else:
        Xz = (X - mean) / std
    Xw = apply_block_weights(Xz, weights, hubert_dim)
    return Xw, mean, std, col_median


def save_scaler(path: str, params: ScalerParams | EmbedResult) -> str:
    """モードA の scaler を npz 保存。モードB は load_scaler で読む。"""
    if isinstance(params, EmbedResult):
        params = params.scaler
    np.savez(
        path,
        mean=params.mean,
        std=params.std,
        col_median=params.col_median,
        hubert_dim=np.int32(params.hubert_dim),
        weight_hubert=np.float64(params.weights.hubert),
        weight_f0=np.float64(params.weights.f0),
        weight_volume=np.float64(params.weights.volume),
        feature_set=np.array(params.feature_set),
    )
    return path


def load_scaler(path: str) -> ScalerParams:
    """save_scaler で書き出した npz を読み込む。"""
    data = np.load(path, allow_pickle=False)
    return ScalerParams(
        mean=data["mean"],
        std=data["std"],
        col_median=data["col_median"],
        weights=WeightConfig(
            hubert=float(data["weight_hubert"]),
            f0=float(data["weight_f0"]),
            volume=float(data["weight_volume"]),
        ),
        hubert_dim=int(data["hubert_dim"]),
        feature_set=str(np.asarray(data["feature_set"]).item()),
    )


def apply_scaler(X: np.ndarray, params: ScalerParams) -> np.ndarray:
    """保存済み scaler で生ベクトルを標準化+重み付け(モードB 用)。"""
    Xw, _, _, _ = preprocess_vectors(
        X,
        weights=params.weights,
        hubert_dim=params.hubert_dim,
        mean=params.mean,
        std=params.std,
        col_median=params.col_median,
    )
    return Xw


def embed(
    X: np.ndarray,
    *,
    hubert_dim: int = 256,
    feature_set: str = "combined",
    weights: WeightConfig | None = None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> EmbedResult:
    import umap  # 遅延 import(起動を軽く)

    if weights is None:
        weights = WeightConfig.from_feature_set(feature_set)

    Xw, mean, std, col_median = preprocess_vectors(
        X, weights=weights, hubert_dim=hubert_dim,
    )

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(n_neighbors, max(2, len(Xw) - 1)),
        min_dist=min_dist,
        metric="euclidean",
        random_state=random_state,
    )
    coords = reducer.fit_transform(Xw)
    return EmbedResult(
        coords=np.asarray(coords),
        Xz=Xw,
        mean=mean,
        std=std,
        col_median=col_median,
        weights=weights,
        hubert_dim=hubert_dim,
        feature_set=feature_set,
    )
