"""rvc-webui の前処理成果物を読み込む I/O 層。

rvc-webui の experiment ディレクトリは概ね以下の構成:
    <exp>/
        0_gt_wavs/      ground truth wav (sliced)
        1_16k_wavs/     16kHz 化 wav   ← 音量統計に使う
        2a_f0/          coarse f0 (整数)
        2b_f0nsf/       連続 f0 (Hz)   ← f0 統計に使う
        3_feature256/   hubert 特徴 (T,256)  ← hubert 平均に使う

1セグメント = これらディレクトリ間で共通の basename を持つ 1 ファイル。
(feat=`X.npy`, f0=`X.npy`, wav=`X.wav`)

フォーク差異に備え、ディレクトリ名は引数で上書きできるようにしておく。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf


# rvc-webui の既定ディレクトリ名。フォークで違う場合は DatasetSpec で上書き。
DEFAULT_FEATURE_DIR = "3_feature256"
DEFAULT_F0_DIR = "2b_f0nsf"
DEFAULT_WAV_DIR = "1_16k_wavs"


def canonical_stem(filename: str) -> str:
    """ファイル名 → 突き合わせ用の正規化 stem。

    rvc-webui は modality 間で命名が微妙に違う:
      feature `0_0.npy`        -> 0_0
      f0      `0_0.wav.npy`    -> 0_0   (.wav が余分に挟まる)
      wav     `0_0.wav`        -> 0_0
    末尾の .npy / .wav を順に剥がして共通キーにする。
    """
    n = filename
    for suf in (".npy", ".wav"):
        if n.endswith(suf):
            n = n[: -len(suf)]
    return n


def _index_dir(base: Path, pattern: str) -> dict[str, Path]:
    """base 以下を **再帰的に** 探して {正規化stem: 実パス} を返す。

    実データは `3_feature256/00000/0_0.npy` のように話者IDフォルダが一段挟まるため
    直下 glob では見つからない。rglob で吸収する(直下フラット構成にも対応)。
    """
    out: dict[str, Path] = {}
    if not base.is_dir():
        return out
    for p in base.rglob(pattern):
        if p.is_file():
            out.setdefault(canonical_stem(p.name), p)
    return out


@dataclass
class DatasetSpec:
    """可視化上で「一色」として扱う 1 データセット(例: 今の学習1時間 / 別の配信1時間 / コーパス)。"""
    name: str
    exp_dir: str                      # rvc-webui の experiment ディレクトリ
    color: str | None = None          # plotly の色(None なら自動割当)
    feature_dir: str = DEFAULT_FEATURE_DIR
    f0_dir: str = DEFAULT_F0_DIR
    wav_dir: str = DEFAULT_WAV_DIR
    # このデータセットに含めるファイル名(正規化stem)を限定したい時に使う。
    include: list[str] | None = None

    def _ensure_maps(self) -> dict[str, dict[str, Path]]:
        if getattr(self, "_maps", None) is None:
            base = Path(self.exp_dir)
            self._maps = {
                "feat": _index_dir(base / self.feature_dir, "*.npy"),
                "f0": _index_dir(base / self.f0_dir, "*.npy"),
                "wav": _index_dir(base / self.wav_dir, "*.wav"),
            }
        return self._maps

    def feature_path(self, stem: str) -> Path | None:
        return self._ensure_maps()["feat"].get(stem)

    def f0_path(self, stem: str) -> Path | None:
        return self._ensure_maps()["f0"].get(stem)

    def wav_path(self, stem: str) -> Path | None:
        return self._ensure_maps()["wav"].get(stem)


@dataclass
class Segment:
    """1 セグメント分の生データ(集約前)。"""
    dataset: str
    stem: str
    feature: np.ndarray             # (T_feat, 256)
    f0: np.ndarray                  # (T_f0,)  連続 f0[Hz], 無声=0
    wav: np.ndarray | None          # (N,) 16k mono, 音量統計用。無ければ None
    sr: int = 16000
    feature_path: str = ""


def list_stems(spec: DatasetSpec) -> list[str]:
    """feature と f0 が両方そろっている正規化 stem を列挙する。"""
    feat_dir = Path(spec.exp_dir) / spec.feature_dir
    f0_dir = Path(spec.exp_dir) / spec.f0_dir
    if not feat_dir.is_dir():
        raise FileNotFoundError(f"feature ディレクトリが無い: {feat_dir}")
    if not f0_dir.is_dir():
        raise FileNotFoundError(f"f0 ディレクトリが無い: {f0_dir}")

    maps = spec._ensure_maps()
    feat_stems = set(maps["feat"])
    f0_stems = set(maps["f0"])
    if not feat_stems:
        print(f"[{spec.name}] feature(.npy)が0件。{feat_dir} の中身を確認")
    stems = sorted(feat_stems & f0_stems)

    missing = feat_stems ^ f0_stems
    if missing:
        print(f"[{spec.name}] feature/f0 の片方しか無い stem を {len(missing)} 件スキップ")

    if spec.include is not None:
        want = set(spec.include)
        stems = [s for s in stems if s in want]
    return stems


def load_segment(spec: DatasetSpec, stem: str, *, with_wav: bool = True) -> Segment:
    fp = spec.feature_path(stem)
    f0p = spec.f0_path(stem)
    if fp is None or f0p is None:
        raise FileNotFoundError(f"feature/f0 のパスが解決できない: {stem}")
    feature = np.load(fp)
    f0 = np.load(f0p).astype(np.float64).reshape(-1)

    wav = None
    sr = 16000
    if with_wav:
        wp = spec.wav_path(stem)
        if wp is not None and wp.is_file():
            data, sr = sf.read(str(wp), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            wav = data
    return Segment(
        dataset=spec.name,
        stem=stem,
        feature=np.asarray(feature, dtype=np.float64),
        f0=f0,
        wav=wav,
        sr=sr,
        feature_path=str(spec.feature_path(stem)),
    )


def iter_segments(spec: DatasetSpec, *, with_wav: bool = True):
    for stem in list_stems(spec):
        try:
            yield load_segment(spec, stem, with_wav=with_wav)
        except Exception as e:  # 1 ファイルの破損で全体を止めない
            print(f"[{spec.name}] 読み込み失敗 {stem}: {e}")