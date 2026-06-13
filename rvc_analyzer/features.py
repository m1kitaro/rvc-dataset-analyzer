"""セグメント → 1 ベクトルへの集約。

設計(NEXT_dataset-analyzer.md より):
    [ hubert平均(256) + f0統計 + 音量統計 ] を 1 ベクトルに集約。

ポイント:
 - f0 統計は **有声フレームのみ**(f0>0)で計算。無声の 0 を混ぜると壊れる。
 - f0 は log(半音的)スケールで扱う。レンジ/変動は外れ値に強いパーセンタイルで。
 - 音量は 16k wav からフレーム RMS(dB)を出す。叫び=高ピークが効くよう p95 を見る。
 - ブロック(hubert / f0 / volume)を後段で別々に重み付けできるよう、
   どの列がどのブロックかを feature_blocks() で持っておく。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import Segment

EPS = 1e-8

# --- 各統計ブロックの列名(順序が最終ベクトルの列順になる) ---
F0_STAT_NAMES = [
    "f0_voiced_ratio",   # 有声フレーム比率(沈黙/息継ぎの多さ)
    "f0_median_semitone",  # ピッチの高さ(半音)
    "f0_range_semitone",   # ピッチレンジ p95-p5(興奮で広がる)
    "f0_std_semitone",     # ピッチばらつき
    "f0_delta_abs_mean",   # フレーム間ピッチ変動量(抑揚の速さ)
]
VOL_STAT_NAMES = [
    "vol_mean_db",       # 平均ラウドネス
    "vol_p95_db",        # ピーク付近(叫び)
    "vol_range_db",      # ダイナミクス p95-p10
    "vol_std_db",        # 音量ばらつき
]

# f0 を半音に変換する基準周波数(C2 付近)。絶対値の意味より相対差が重要なので任意。
_F0_REF_HZ = 55.0


@dataclass
class AggregatedSegment:
    dataset: str
    stem: str
    feature_path: str
    vector: np.ndarray            # 連結済み生ベクトル (256 + 5 + 4)
    n_feat_frames: int
    duration_sec: float
    # ホバー表示や後段フィルタ用に、解釈しやすい統計を別持ち
    meta: dict


def _f0_to_semitone(f0_hz: np.ndarray) -> np.ndarray:
    return 12.0 * np.log2(np.maximum(f0_hz, EPS) / _F0_REF_HZ)


def f0_stats(f0_hz: np.ndarray) -> np.ndarray:
    voiced = f0_hz[f0_hz > 1.0]  # 1Hz 未満は無声/エラー扱い
    voiced_ratio = len(voiced) / max(len(f0_hz), 1)
    if len(voiced) < 3:
        # ほぼ無声のセグメント。NaN を返し、後段で列中央値補完する。
        return np.array([voiced_ratio, np.nan, np.nan, np.nan, np.nan])
    semi = _f0_to_semitone(voiced)
    median = np.median(semi)
    rng = np.percentile(semi, 95) - np.percentile(semi, 5)
    std = np.std(semi)
    delta_abs_mean = np.mean(np.abs(np.diff(semi))) if len(semi) > 1 else 0.0
    return np.array([voiced_ratio, median, rng, std, delta_abs_mean])


def volume_stats(wav: np.ndarray | None, sr: int = 16000) -> np.ndarray:
    if wav is None or len(wav) < sr // 50:
        return np.array([np.nan, np.nan, np.nan, np.nan])
    # 25ms 窓 / 10ms ホップでフレーム RMS
    win = max(int(0.025 * sr), 1)
    hop = max(int(0.010 * sr), 1)
    n = 1 + max(0, (len(wav) - win) // hop)
    if n < 1:
        return np.array([np.nan, np.nan, np.nan, np.nan])
    frames = np.lib.stride_tricks.sliding_window_view(wav, win)[::hop]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS)
    db = 20.0 * np.log10(rms + EPS)
    # ノイズフロア未満(ほぼ無音フレーム)は除外して発話部の音量を見る
    floor = np.percentile(db, 20)
    speech = db[db >= floor]
    if len(speech) < 2:
        speech = db
    mean_db = float(np.mean(speech))
    p95_db = float(np.percentile(speech, 95))
    range_db = float(np.percentile(speech, 95) - np.percentile(speech, 10))
    std_db = float(np.std(speech))
    return np.array([mean_db, p95_db, range_db, std_db])


def aggregate(seg: Segment, *, hubert_dim: int = 256) -> AggregatedSegment:
    feat = seg.feature
    if feat.ndim != 2:
        raise ValueError(f"feature shape 異常 {seg.stem}: {feat.shape}")
    hubert_mean = feat.mean(axis=0)  # (256,)
    if hubert_mean.shape[0] != hubert_dim:
        # 768次元(v2)等にも一応対応(列数だけ合わせる)
        hubert_dim = hubert_mean.shape[0]

    f0s = f0_stats(seg.f0)
    vols = volume_stats(seg.wav, seg.sr)

    vector = np.concatenate([hubert_mean, f0s, vols])
    # feature フレームは概ね 320 サンプル/フレーム @16k 相当(hop≈20ms)。
    duration = len(seg.f0) * 0.02 if len(seg.f0) else feat.shape[0] * 0.02

    meta = {
        "f0_" + k.replace("f0_", ""): (None if np.isnan(v) else round(float(v), 2))
        for k, v in zip(F0_STAT_NAMES, f0s)
    }
    meta.update({
        k: (None if np.isnan(v) else round(float(v), 1))
        for k, v in zip(VOL_STAT_NAMES, vols)
    })
    meta["duration_sec"] = round(duration, 1)

    return AggregatedSegment(
        dataset=seg.dataset,
        stem=seg.stem,
        feature_path=seg.feature_path,
        vector=vector,
        n_feat_frames=feat.shape[0],
        duration_sec=duration,
        meta=meta,
    )


def feature_blocks(hubert_dim: int = 256) -> dict[str, slice]:
    """最終ベクトルの列がどのブロックかを返す(重み付け・段階表示に使う)。"""
    n_f0 = len(F0_STAT_NAMES)
    n_vol = len(VOL_STAT_NAMES)
    return {
        "hubert": slice(0, hubert_dim),
        "f0": slice(hubert_dim, hubert_dim + n_f0),
        "volume": slice(hubert_dim + n_f0, hubert_dim + n_f0 + n_vol),
    }


def column_names(hubert_dim: int = 256) -> list[str]:
    return [f"hubert_{i}" for i in range(hubert_dim)] + F0_STAT_NAMES + VOL_STAT_NAMES
