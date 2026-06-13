#!/usr/bin/env python3
"""モードA(MVP): 複数データセットをまとめて特徴集約 → UMAP → 触れる散布図 HTML。

使い方:
    python scripts/build_map.py datasets.json --out map.html

datasets.json の例(MVP の検証構成: 今の1時間 + 別の1時間 + コーパス1サンプル):
{
  "feature_set": "combined",         // combined / hubert / prosody
  "datasets": [
    {"name": "学習中(1h)", "exp_dir": "/path/to/rvc-webui/logs/amitaro_now", "color": "#1f77b4"},
    {"name": "別の配信(1h)", "exp_dir": "/path/to/rvc-webui/logs/amitaro_other", "color": "#ff7f0e"},
    {"name": "コーパス読み上げ", "exp_dir": "/path/to/rvc-webui/logs/corpus", "color": "#d62728"}
  ]
}

出力:
  - map.html  : 触れる散布図(色=データセット, 選択→パス列挙)
  - map.parquet : 集約済み特徴+座標のキャッシュ(モードB / 距離スコアの土台)
  - map.scaler.npz : 標準化 mean/std + ブロック重み(モードB で同じ空間に写像)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# パッケージとして実行できるよう親をパスに追加
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rvc_analyzer import (  # noqa: E402
    DatasetSpec, iter_segments, aggregate, embed, save_scaler, write_html,
)


def load_config(path: str):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = []
    for d in cfg["datasets"]:
        specs.append(DatasetSpec(
            name=d["name"],
            exp_dir=d["exp_dir"],
            color=d.get("color"),
            feature_dir=d.get("feature_dir", "3_feature256"),
            f0_dir=d.get("f0_dir", "2b_f0nsf"),
            wav_dir=d.get("wav_dir", "1_16k_wavs"),
            include=d.get("include"),
        ))
    return cfg, specs


def collect(specs, *, with_wav=True, min_frames=10):
    rows = []
    vectors = []
    for spec in specs:
        n = 0
        for seg in tqdm(iter_segments(spec, with_wav=with_wav), desc=spec.name):
            try:
                agg = aggregate(seg)
            except Exception as e:
                print(f"[{spec.name}] 集約失敗 {seg.stem}: {e}")
                continue
            if agg.n_feat_frames < min_frames:
                continue
            rows.append({
                "dataset": agg.dataset,
                "stem": agg.stem,
                "feature_path": agg.feature_path,
                "n_feat_frames": agg.n_feat_frames,
                "duration_sec": agg.duration_sec,
                "meta": agg.meta,
            })
            vectors.append(agg.vector)
            n += 1
        print(f"[{spec.name}] {n} セグメント集約")
    if not vectors:
        raise SystemExit("セグメントが 0 件。パス/ディレクトリ名を確認。")
    return pd.DataFrame(rows), np.vstack(vectors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="datasets.json")
    ap.add_argument("--out", default="map.html")
    ap.add_argument("--cache", default=None, help="集約特徴の parquet 保存先(既定: out と同名)")
    ap.add_argument("--feature-set", default=None,
                    help="combined/hubert/prosody。config の値を上書き")
    ap.add_argument("--no-wav", action="store_true", help="音量統計を使わない(wav 無い場合)")
    ap.add_argument("--n-neighbors", type=int, default=15)
    ap.add_argument("--min-dist", type=float, default=0.1)
    args = ap.parse_args()

    cfg, specs = load_config(args.config)
    feature_set = args.feature_set or cfg.get("feature_set", "combined")

    df, X = collect(specs, with_wav=not args.no_wav)

    print(f"UMAP 実行: {X.shape[0]} 点 × {X.shape[1]} 次元 / feature_set={feature_set}")
    res = embed(X, feature_set=feature_set,
                n_neighbors=args.n_neighbors, min_dist=args.min_dist)
    df["x"] = res.coords[:, 0]
    df["y"] = res.coords[:, 1]

    colors = {s.name: s.color for s in specs if s.color}
    write_html(df, args.out, colors=colors)
    print(f"地図を書き出し: {args.out}")

    cache = args.cache or str(Path(args.out).with_suffix(".parquet"))
    # meta(dict列)は json 文字列にして parquet 化
    df_cache = df.copy()
    df_cache["meta"] = df_cache["meta"].map(json.dumps)
    # 高次元ベクトルも保存(モードBの距離スコア用)
    np.save(str(Path(cache).with_suffix(".vectors.npy")), X)
    scaler_path = str(Path(cache).with_suffix(".scaler.npz"))
    save_scaler(scaler_path, res)
    df_cache.to_parquet(cache)
    print(f"キャッシュ: {cache} / {Path(cache).with_suffix('.vectors.npy')} / {scaler_path}")


if __name__ == "__main__":
    main()
