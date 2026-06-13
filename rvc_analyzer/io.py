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


@dataclass
class DatasetSpec:
    """可視化上で「一色」として扱う 1 データセット(例: 今の学習1時間 / 別の配信1時間 / コーパス)。"""
    name: str
    exp_dir: str                      # rvc-webui の experiment ディレクトリ
    color: str | None = None          # plotly の色(None なら自動割当)
    feature_dir: str = DEFAULT_FEATURE_DIR
    f0_dir: str = DEFAULT_F0_DIR
    wav_dir: str = DEFAULT_WAV_DIR
    # このデータセットに含めるファイル名(basename, 拡張子なし)を限定したい時に使う。
    # 例: experiment 全体ではなく「今の学習セットに実際に使っている分」だけを対象にする。
    include: list[str] | None = None

    def feature_path(self, stem: str) -> Path:
        return Path(self.exp_dir) / self.feature_dir / f"{stem}.npy"

    def f0_path(self, stem: str) -> Path:
        return Path(self.exp_dir) / self.f0_dir / f"{stem}.npy"

    def wav_path(self, stem: str) -> Path:
        return Path(self.exp_dir) / self.wav_dir / f"{stem}.wav"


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
    """feature と f0 が両方そろっている basename を列挙する。"""
    feat_dir = Path(spec.exp_dir) / spec.feature_dir
    f0_dir = Path(spec.exp_dir) / spec.f0_dir
    if not feat_dir.is_dir():
        raise FileNotFoundError(f"feature ディレクトリが無い: {feat_dir}")
    if not f0_dir.is_dir():
        raise FileNotFoundError(f"f0 ディレクトリが無い: {f0_dir}")

    feat_stems = {p.stem for p in feat_dir.glob("*.npy")}
    f0_stems = {p.stem for p in f0_dir.glob("*.npy")}
    stems = sorted(feat_stems & f0_stems)

    missing = feat_stems ^ f0_stems
    if missing:
        # 致命的ではないが、片方しか無いセグメントがあると気づけるよう知らせる。
        print(f"[{spec.name}] feature/f0 の片方しか無い basename を {len(missing)} 件スキップ")

    if spec.include is not None:
        want = set(spec.include)
        stems = [s for s in stems if s in want]
    return stems


def load_segment(spec: DatasetSpec, stem: str, *, with_wav: bool = True) -> Segment:
    feature = np.load(spec.feature_path(stem))
    f0 = np.load(spec.f0_path(stem)).astype(np.float64).reshape(-1)

    wav = None
    sr = 16000
    if with_wav:
        wp = spec.wav_path(stem)
        if wp.is_file():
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
