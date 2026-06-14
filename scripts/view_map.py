#!/usr/bin/env python3
"""モードB: 地図キャッシュを読み、候補をランク付けする。

使い方:
    # novelty モード(既定): 現学習セットで薄い領域を拾う
    python scripts/view_map.py map.parquet --current "学習中(1h)"

    # excitement モード: f0 ベースの興奮スコアで拾う(--current 不要)
    python scripts/view_map.py map.parquet --mode excitement --top 200

入力(モードA のキャッシュ):
  - map.parquet
  - map.vectors.npy
  - map.scaler.npz

出力(novelty):
  - candidates.csv       : stem, feature_path, score, 主要統計(スコア降順)
  - map_modeB.html       : 学習セット + 上位候補を強調した散布図

出力(excitement):
  - candidates_excitement.csv : rank, excitement_score, 主要f0統計(スコア降順)
  - map_excitement.html       : 上位候補ハイライト地図
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rvc_analyzer import (  # noqa: E402
    load_scaler, apply_scaler, write_mode_b_html, write_excitement_html,
)


def load_cache(cache_path: str) -> tuple[pd.DataFrame, np.ndarray]:
    base = Path(cache_path)
    df = pd.read_parquet(cache_path)
    if "meta" in df.columns and len(df) and isinstance(df["meta"].iloc[0], str):
        df = df.copy()
        df["meta"] = df["meta"].map(json.loads)
    vectors_path = base.with_suffix(".vectors.npy")
    scaler_path = base.with_suffix(".scaler.npz")
    if not vectors_path.exists():
        raise SystemExit(f"ベクトルキャッシュが見つかりません: {vectors_path}")
    if not scaler_path.exists():
        raise SystemExit(f"scaler キャッシュが見つかりません: {scaler_path}")
    X = np.load(vectors_path)
    if len(df) != len(X):
        raise SystemExit(f"件数不一致: parquet={len(df)} vectors={len(X)}")
    return df, X


def current_mask(df: pd.DataFrame, *, datasets: list[str], stems: list[str]) -> np.ndarray:
    mask = np.zeros(len(df), dtype=bool)
    if datasets:
        mask |= df["dataset"].isin(datasets).to_numpy()
    if stems:
        mask |= df["stem"].isin(stems).to_numpy()
    return mask


def novelty_scores(
    Xw: np.ndarray,
    is_current: np.ndarray,
    *,
    k: int = 10,
) -> np.ndarray:
    """新規性スコア = 学習セットからの距離 × 候補側の局所密度。

    孤立外れ値は密度が低いので自然に下がる(HANDOFF §4 推奨設計)。
    """
    n = len(Xw)
    scores = np.zeros(n, dtype=np.float64)
    current_idx = np.where(is_current)[0]
    cand_idx = np.where(~is_current)[0]
    if len(current_idx) == 0:
        raise SystemExit("現学習セットが 0 件。--current / --stems を確認。")
    if len(cand_idx) == 0:
        return scores

    k_train = min(k, len(current_idx))
    d_train = cdist(Xw[cand_idx], Xw[current_idx])
    train_dist = np.partition(d_train, k_train - 1, axis=1)[:, :k_train].mean(axis=1)

    if len(cand_idx) == 1:
        density = np.array([1.0])
    else:
        k_cand = min(k, len(cand_idx) - 1)
        d_cand = cdist(Xw[cand_idx], Xw[cand_idx])
        np.fill_diagonal(d_cand, np.inf)
        knn = np.partition(d_cand, k_cand - 1, axis=1)[:, :k_cand]
        density = 1.0 / (knn.mean(axis=1) + 1e-8)

    scores[cand_idx] = train_dist * density
    return scores


def assign_roles(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    is_current: pd.Series,
    top_n: int,
) -> pd.DataFrame:
    out = df.copy()
    out["score"] = scores
    roles = np.full(len(out), "other", dtype=object)
    roles[is_current.to_numpy()] = "current"
    cand = out[~is_current].sort_values("score", ascending=False)
    top_stems = set(cand.head(top_n)["stem"])
    roles[out["stem"].isin(top_stems) & ~is_current.to_numpy()] = "top"
    out["role"] = roles
    return out


def excitement_scores(
    df: pd.DataFrame,
    Xw: np.ndarray,
    *,
    knn: int = 15,
    weight_range: float = 0.7,
    weight_height: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """興奮スコア = (weight_range*z_range + weight_height*z_height) × density_weight

    density_weight = 1/(1+d_knn): 孤立外れ値(抽出ミス等)を自然にランク下位へ。
    Returns: (scores, valid_mask) scores[~valid] は NaN。
    """
    n = len(df)
    scores = np.full(n, np.nan, dtype=np.float64)

    def _meta_col(key: str) -> np.ndarray:
        return np.array([
            (r["meta"].get(key) if isinstance(r["meta"], dict) else None)
            for _, r in df.iterrows()
        ], dtype=float)

    f0_range = _meta_col("f0_range_semitone")
    f0_height = _meta_col("f0_median_semitone")
    f0_voiced = _meta_col("f0_voiced_ratio")

    voiced_threshold = np.nanpercentile(f0_voiced, 10)

    valid = (
        ~np.isnan(f0_range)
        & ~np.isnan(f0_height)
        & ~np.isnan(f0_voiced)
        & (f0_voiced >= voiced_threshold)
    )
    if valid.sum() < 2:
        return scores, valid

    r_mean, r_std = np.nanmean(f0_range[valid]), np.nanstd(f0_range[valid])
    h_mean, h_std = np.nanmean(f0_height[valid]), np.nanstd(f0_height[valid])
    r_std = r_std if r_std > 1e-8 else 1.0
    h_std = h_std if h_std > 1e-8 else 1.0

    z_range = (f0_range - r_mean) / r_std
    z_height = (f0_height - h_mean) / h_std
    raw = weight_range * z_range + weight_height * z_height

    valid_idx = np.where(valid)[0]
    Xw_valid = Xw[valid_idx]
    if len(valid_idx) <= 1:
        density_weight = np.ones(len(valid_idx))
    else:
        k_eff = min(knn, len(valid_idx) - 1)
        d = cdist(Xw_valid, Xw_valid)
        np.fill_diagonal(d, np.inf)
        knn_dist = np.partition(d, k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)
        density_weight = 1.0 / (1.0 + knn_dist)

    scores[valid_idx] = raw[valid_idx] * density_weight
    return scores, valid


def assign_excitement_roles(df: pd.DataFrame, scores: np.ndarray, *, top_n: int) -> pd.DataFrame:
    out = df.copy()
    out["score"] = scores
    valid_rows = out[out["score"].notna()].sort_values("score", ascending=False)
    top_stems = set(valid_rows.head(top_n)["stem"])
    roles = np.where(out["stem"].isin(top_stems) & out["score"].notna(), "top", "other")
    out["role"] = roles
    return out


def excitement_table(df: pd.DataFrame, *, valid: np.ndarray) -> pd.DataFrame:
    cand = df[valid].copy()
    cand = cand.sort_values("score", ascending=False).reset_index(drop=True)

    def _meta_get(row, key):
        m = row["meta"]
        return m.get(key) if isinstance(m, dict) else None

    rows = []
    for rank, (_, r) in enumerate(cand.iterrows(), start=1):
        rows.append({
            "rank": rank,
            "excitement_score": round(float(r["score"]), 4),
            "dataset": r["dataset"],
            "stem": r["stem"],
            "feature_path": r["feature_path"],
            "f0_range_semitone": _meta_get(r, "f0_range_semitone"),
            "f0_median_semitone": _meta_get(r, "f0_median_semitone"),
            "f0_voiced_ratio": _meta_get(r, "f0_voiced_ratio"),
            "x": r["x"],
            "y": r["y"],
        })
    return pd.DataFrame(rows)


def candidates_table(df: pd.DataFrame, *, is_current: pd.Series) -> pd.DataFrame:
    cand = df[~is_current].copy()
    cand = cand.sort_values("score", ascending=False)

    def _meta_get(row, key):
        m = row["meta"]
        return m.get(key) if isinstance(m, dict) else None

    rows = []
    for _, r in cand.iterrows():
        rows.append({
            "stem": r["stem"],
            "dataset": r["dataset"],
            "feature_path": r["feature_path"],
            "score": round(float(r["score"]), 4),
            "duration_sec": r.get("duration_sec"),
            "median_semitone": _meta_get(r, "f0_median_semitone"),
            "range_semitone": _meta_get(r, "f0_range_semitone"),
            "vol_p95_db": _meta_get(r, "vol_p95_db"),
            "vol_range_db": _meta_get(r, "vol_range_db"),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", help="map.parquet (vectors/scaler は同名ベース)")
    ap.add_argument("--mode", default="novelty", choices=["novelty", "excitement"],
                    help="novelty(既定): 学習セットで薄い領域 / excitement: f0 興奮スコア")
    # novelty モード用
    ap.add_argument("--current", action="append", default=[],
                    help="[novelty] 現学習データセット名(複数指定可)")
    ap.add_argument("--stems", default=None,
                    help="[novelty] 現学習 stem リスト(1行1stem)")
    ap.add_argument("--top-n", type=int, default=20,
                    help="[novelty] HTML で強調する上位候補数")
    ap.add_argument("--k", type=int, default=10,
                    help="[novelty] 距離・局所密度の k 近傍")
    ap.add_argument("--out-html", default=None)
    ap.add_argument("--out-csv", default=None)
    # excitement モード用
    ap.add_argument("--top", type=int, default=200,
                    help="[excitement] 出力する上位件数")
    ap.add_argument("--weight-range", type=float, default=0.7,
                    help="[excitement] f0レンジの重み(既定 0.7)")
    ap.add_argument("--weight-height", type=float, default=0.3,
                    help="[excitement] f0高さの重み(既定 0.3)")
    ap.add_argument("--knn", type=int, default=15,
                    help="[excitement] density_weight の近傍数")
    args = ap.parse_args()

    df, X = load_cache(args.cache)
    scaler = load_scaler(str(Path(args.cache).with_suffix(".scaler.npz")))
    Xw = apply_scaler(X, scaler)
    cache_base = Path(args.cache)

    if args.mode == "excitement":
        scores, valid = excitement_scores(
            df, Xw,
            knn=args.knn,
            weight_range=args.weight_range,
            weight_height=args.weight_height,
        )
        n_valid = int(valid.sum())
        n_excluded = len(df) - n_valid
        print(f"有効セグメント: {n_valid} / {len(df)} ({n_excluded} 件除外: NaN/低voiced率)")

        df = assign_excitement_roles(df, scores, top_n=args.top)

        out_csv = args.out_csv or str(cache_base.with_name("candidates_excitement.csv"))
        out_html = args.out_html or str(cache_base.with_name("map_excitement.html"))

        csv_df = excitement_table(df, valid=valid)
        csv_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"興奮候補ランク: {out_csv} ({len(csv_df)} 件)")

        write_excitement_html(df, out_html, top_n=args.top)
        print(f"地図(excitement): {out_html}")

        if len(csv_df):
            top = csv_df.iloc[0]
            print(
                f"最高興奮スコア: {top['stem']} ({top['dataset']}) "
                f"score={top['excitement_score']} "
                f"range={top['f0_range_semitone']} median={top['f0_median_semitone']}"
            )

    else:  # novelty
        stems = []
        if args.stems:
            stems = [
                ln.strip() for ln in Path(args.stems).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        if not args.current and not stems:
            raise SystemExit("novelty モードは --current または --stems が必要です。")

        is_current = pd.Series(
            current_mask(df, datasets=args.current, stems=stems),
            index=df.index,
        )
        n_current = int(is_current.sum())
        print(f"現学習セット: {n_current} / {len(df)} セグメント")

        scores = novelty_scores(Xw, is_current.to_numpy(), k=args.k)
        df = assign_roles(df, scores, is_current=is_current, top_n=args.top_n)

        out_csv = args.out_csv or str(cache_base.with_name("candidates.csv"))
        out_html = args.out_html or str(cache_base.with_name("map_modeB.html"))

        csv_df = candidates_table(df, is_current=is_current)
        csv_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"候補ランク: {out_csv} ({len(csv_df)} 件)")

        write_mode_b_html(df, out_html, top_n=args.top_n)
        print(f"地図(モードB): {out_html}")

        if len(csv_df):
            top = csv_df.iloc[0]
            print(f"最高スコア: {top['stem']} ({top['dataset']}) score={top['score']}")


if __name__ == "__main__":
    main()
