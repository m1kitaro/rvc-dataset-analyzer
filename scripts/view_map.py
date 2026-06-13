#!/usr/bin/env python3
"""モードB: 地図キャッシュを読み、現学習セットをハイライトし追加候補をランク付け。

使い方:
    python scripts/view_map.py map.parquet --current "学習中(1h)"

入力(モードA のキャッシュ):
  - map.parquet
  - map.vectors.npy
  - map.scaler.npz

出力:
  - candidates.csv : stem, feature_path, score, 主要統計(スコア降順)
  - map_modeB.html : 学習セット + 上位候補を強調した散布図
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
from rvc_analyzer import load_scaler, apply_scaler, write_mode_b_html  # noqa: E402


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
    ap.add_argument("--current", action="append", default=[],
                    help="現学習データセット名(複数指定可)")
    ap.add_argument("--stems", default=None,
                    help="現学習 stem リスト(1行1stem)")
    ap.add_argument("--top-n", type=int, default=20,
                    help="HTML で強調する上位候補数")
    ap.add_argument("--k", type=int, default=10,
                    help="距離・局所密度の k 近傍")
    ap.add_argument("--out-html", default=None)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    stems = []
    if args.stems:
        stems = [
            ln.strip() for ln in Path(args.stems).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    if not args.current and not stems:
        raise SystemExit("--current または --stems が必要です。")

    df, X = load_cache(args.cache)
    scaler = load_scaler(str(Path(args.cache).with_suffix(".scaler.npz")))
    Xw = apply_scaler(X, scaler)

    is_current = pd.Series(
        current_mask(df, datasets=args.current, stems=stems),
        index=df.index,
    )
    n_current = int(is_current.sum())
    print(f"現学習セット: {n_current} / {len(df)} セグメント")

    scores = novelty_scores(Xw, is_current.to_numpy(), k=args.k)
    df = assign_roles(df, scores, is_current=is_current, top_n=args.top_n)

    cache_base = Path(args.cache)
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
