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
    load_scaler, apply_scaler,
    write_mode_b_html, write_excitement_html, write_quality_html,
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


def _segment_id_from_feature_path(feature_path: str) -> str:
    """feature_path から meta.json キー形式の segment_id を復元する。

    rvc-webui の meta キー: 3_feature256 より下のパス + 拡張子除去。
    例: .../3_feature256/00000/2267_0.npy  -> 00000/2267_0
    """
    p = feature_path.replace("\\", "/")
    marker = "3_feature256/"
    idx = p.rfind(marker)
    if idx >= 0:
        rel = p[idx + len(marker):]
    else:
        # フラット構成(合成データ等)は stem のみ
        rel = Path(feature_path).stem
    if rel.endswith(".npy"):
        rel = rel[:-4]
    return rel


def _zscore_finite(arr: np.ndarray) -> np.ndarray:
    """NaN除外で統計を取り z 標準化。NaN はそのまま残す。"""
    m = np.nanmean(arr)
    s = np.nanstd(arr)
    if s < 1e-8:
        s = 1.0
    return (arr - m) / s


def quality_scores(
    df: pd.DataFrame,
    Xw: np.ndarray,
    *,
    k: int = 10,
    w1: float = 1.0,
    w2: float = 1.0,
    w3: float = 0.5,
    w4: float = 1.0,
    w5: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """壊れリスクスコア。

    risk = w1*z(f0_delta) + w2*z(-voiced_ratio) + w3*z(|f0_median-中央|)
         + w4*z(knn_dist_within_category) + w5*z(-duration)

    05ひそひそ対策: hubert孤立度(w4)はカテゴリ内 k近傍距離を使う。
    Returns: (risk, f0_nan_mask, knn_dist)
    """
    n = len(df)

    def _meta_col(key: str) -> np.ndarray:
        return np.array([
            (r["meta"].get(key) if isinstance(r["meta"], dict) else None)
            for _, r in df.iterrows()
        ], dtype=float)

    f0_delta = _meta_col("f0_delta_abs_mean")
    f0_voiced = _meta_col("f0_voiced_ratio")
    f0_median = _meta_col("f0_median_semitone")
    duration = df["duration_sec"].to_numpy(dtype=float)

    # f0_nan: f0統計が全部欠損(ほぼ無声セグメント等)
    f0_nan = np.isnan(f0_delta) & np.isnan(f0_median)

    median_all = np.nanmedian(f0_median)
    f0_extreme = np.abs(f0_median - median_all)

    # カテゴリ内 knn 距離(05ひそひそ対策)
    knn_dist = np.full(n, np.nan)
    datasets = df["dataset"].to_numpy()
    for cat in np.unique(datasets):
        cat_idx = np.where(datasets == cat)[0]
        if len(cat_idx) < 2:
            knn_dist[cat_idx] = 0.0
            continue
        k_eff = min(k, len(cat_idx) - 1)
        d = cdist(Xw[cat_idx], Xw[cat_idx])
        np.fill_diagonal(d, np.inf)
        knn_dist[cat_idx] = np.partition(d, k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)

    z1 = _zscore_finite(f0_delta)
    z2 = _zscore_finite(-f0_voiced)
    z3 = _zscore_finite(f0_extreme)
    z4 = _zscore_finite(knn_dist)
    z5 = _zscore_finite(-duration)

    risk = w1 * z1 + w2 * z2 + w3 * z3 + w4 * z4 + w5 * z5
    # f0_nan 行は risk を NaN にして別グループとして CSV 先頭に出す
    risk[f0_nan] = np.nan
    return risk, f0_nan, knn_dist


def assign_quality_roles(
    df: pd.DataFrame,
    risk: np.ndarray,
    f0_nan: np.ndarray,
    *,
    top_n: int,
) -> pd.DataFrame:
    out = df.copy()
    out["score"] = risk
    out["f0_nan"] = f0_nan
    # f0_nan 行 + 高リスク順で top_n を決定
    nan_idx = np.where(f0_nan)[0]
    scored_idx = np.where(~f0_nan & ~np.isnan(risk))[0]
    scored_by_risk = scored_idx[np.argsort(-risk[scored_idx])]
    top_idx = np.concatenate([nan_idx, scored_by_risk])[:top_n]
    top_stems = set(out.iloc[top_idx]["stem"])
    roles = np.where(out["stem"].isin(top_stems), "top", "other")
    out["role"] = roles
    return out


def quality_table(
    df: pd.DataFrame,
    risk: np.ndarray,
    f0_nan: np.ndarray,
    knn_dist: np.ndarray,
) -> pd.DataFrame:
    rows_nan = []
    rows_scored = []
    for i, (_, r) in enumerate(df.iterrows()):
        m = r["meta"] if isinstance(r["meta"], dict) else {}
        entry = {
            "risk_score": np.nan if np.isnan(risk[i]) else round(float(risk[i]), 4),
            "f0_nan": bool(f0_nan[i]),
            "dataset": r["dataset"],
            "segment_id": _segment_id_from_feature_path(r["feature_path"]),
            "feature_path": r["feature_path"],
            "f0_delta_abs_mean": m.get("f0_delta_abs_mean"),
            "f0_voiced_ratio": m.get("f0_voiced_ratio"),
            "f0_median_semitone": m.get("f0_median_semitone"),
            "duration_sec": r.get("duration_sec"),
            "knn_dist": None if np.isnan(knn_dist[i]) else round(float(knn_dist[i]), 4),
            "x": r["x"],
            "y": r["y"],
        }
        if f0_nan[i]:
            rows_nan.append(entry)
        else:
            rows_scored.append(entry)

    rows_scored.sort(key=lambda x: -(x["risk_score"] if x["risk_score"] is not None and not (isinstance(x["risk_score"], float) and np.isnan(x["risk_score"])) else -1e18))
    all_rows = rows_nan + rows_scored
    cols = ["rank", "risk_score", "f0_nan", "dataset", "segment_id", "feature_path",
            "f0_delta_abs_mean", "f0_voiced_ratio", "f0_median_semitone",
            "duration_sec", "knn_dist", "x", "y"]
    for rank, row in enumerate(all_rows, start=1):
        row["rank"] = rank
    return pd.DataFrame(all_rows)[cols]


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
    ap.add_argument("--mode", default="novelty", choices=["novelty", "excitement", "quality"],
                    help="novelty(既定): 薄い領域 / excitement: f0興奮 / quality: 壊れリスク")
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
    # excitement / quality 共通
    ap.add_argument("--top", type=int, default=200,
                    help="[excitement/quality] 出力する上位件数")
    # excitement モード用
    ap.add_argument("--weight-range", type=float, default=0.7,
                    help="[excitement] f0レンジの重み(既定 0.7)")
    ap.add_argument("--weight-height", type=float, default=0.3,
                    help="[excitement] f0高さの重み(既定 0.3)")
    ap.add_argument("--knn", type=int, default=15,
                    help="[excitement] density_weight の近傍数")
    # quality モード用
    ap.add_argument("--w1", type=float, default=1.0, help="[quality] f0_delta 重み")
    ap.add_argument("--w2", type=float, default=1.0, help="[quality] -voiced_ratio 重み")
    ap.add_argument("--w3", type=float, default=0.5, help="[quality] f0極端 重み")
    ap.add_argument("--w4", type=float, default=1.0, help="[quality] カテゴリ内孤立 重み")
    ap.add_argument("--w5", type=float, default=0.7, help="[quality] -duration 重み")
    ap.add_argument("--qk", type=int, default=10, help="[quality] カテゴリ内 knn 近傍数")
    args = ap.parse_args()

    df, X = load_cache(args.cache)
    scaler = load_scaler(str(Path(args.cache).with_suffix(".scaler.npz")))
    Xw = apply_scaler(X, scaler)
    cache_base = Path(args.cache)

    if args.mode == "quality":
        risk, f0_nan, knn_dist = quality_scores(
            df, Xw,
            k=args.qk,
            w1=args.w1, w2=args.w2, w3=args.w3, w4=args.w4, w5=args.w5,
        )
        n_f0nan = int(f0_nan.sum())
        n_scored = int((~f0_nan & ~np.isnan(risk)).sum())
        print(f"スコア済み: {n_scored} / {len(df)} セグメント (f0_nan: {n_f0nan} 件)")

        df = assign_quality_roles(df, risk, f0_nan, top_n=args.top)

        out_csv = args.out_csv or str(cache_base.with_name("quality_flags.csv"))
        out_html = args.out_html or str(cache_base.with_name("map_quality.html"))

        csv_df = quality_table(df, risk, f0_nan, knn_dist)
        csv_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"品質フラグ: {out_csv} ({len(csv_df)} 件)")

        write_quality_html(df, out_html, top_n=args.top)
        print(f"地図(quality): {out_html}")

        if len(csv_df):
            top = csv_df.iloc[0]
            if top["f0_nan"]:
                print(f"最高リスク(f0_nan): {top['segment_id']} ({top['dataset']})")
            else:
                print(f"最高リスクスコア: {top['segment_id']} ({top['dataset']}) score={top['risk_score']}")

    elif args.mode == "excitement":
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

    else:  # novelty (default)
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
