#!/usr/bin/env python3
"""6カテゴリ meta.json を統合し、ゴミを除外した統合 meta.json を生成する(パートB)。

使い方:
    python scripts/make_merged_meta.py \
        --meta 01_kaidoku=C:/.../01_kaidoku/meta.json \
        --meta 02_sagyo=C:/.../02_sagyo/meta.json \
        [... 最大6カテゴリ] \
        --exclude quality_excludes.txt \
        --out C:/.../honban_final/meta.json

除外リストの形式(1行1ID):
    01_kaidoku/00000/2267_0
    02_sagyo/00001/1234_0
    ...
    形式 = <カテゴリ名>/<segment_id>  ← quality_flags.csv の dataset + segment_id に対応

統合 meta.json のキー形式:
    <カテゴリ名>__<segment_id>  例: 01_kaidoku__00000/2267_0
    (元キーは \\ も / も正規化。パスは元の絶対パスのまま)

元の meta.json は一切変更しない。読み取り専用。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _normalize_key(key: str) -> str:
    """meta キーのパス区切りを / に統一。"""
    return key.replace("\\", "/")


def _parse_meta_arg(s: str) -> tuple[str, str]:
    name, sep, path = s.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"--meta は NAME=PATH 形式で指定してください: {s!r}")
    return name.strip(), path.strip()


def main():
    ap = argparse.ArgumentParser(
        description="複数カテゴリの rvc-webui meta.json を統合し、ゴミ除外した統合 meta を生成。"
    )
    ap.add_argument(
        "--meta", action="append", default=[], type=_parse_meta_arg,
        metavar="NAME=PATH",
        help="カテゴリ名=meta.jsonパス(複数回指定可)",
    )
    ap.add_argument(
        "--exclude", default=None,
        metavar="PATH",
        help="除外IDリスト(1行1ID。形式: <NAME>/<segment_id>)",
    )
    ap.add_argument(
        "--out", required=True,
        help="統合 meta.json の出力先(例: honban_final/meta.json)",
    )
    args = ap.parse_args()

    if not args.meta:
        raise SystemExit("--meta が1つ以上必要です。")

    # 除外IDの読み込み(形式: <NAME>/<segment_id>、区切りは / に正規化)
    exclude_ids: set[str] = set()
    if args.exclude:
        for line in Path(args.exclude).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                exclude_ids.add(_normalize_key(line))

    merged_files: dict[str, dict] = {}
    matched_excludes: set[str] = set()
    extra_top_keys: dict = {}  # files 以外のトップレベルキー(最初のカテゴリから踏襲)
    total_excluded = 0

    for name, meta_path in args.meta:
        raw = json.loads(Path(meta_path).read_text(encoding="utf-8"))

        # files 以外のトップレベルキーを最初のカテゴリから取得
        if not extra_top_keys:
            extra_top_keys = {k: v for k, v in raw.items() if k != "files"}

        files: dict = raw.get("files", {})
        n_in = 0
        n_ex = 0
        for raw_key, entry in files.items():
            norm_key = _normalize_key(raw_key)
            full_id = f"{name}/{norm_key}"   # 除外リストと同一形式
            if full_id in exclude_ids:
                n_ex += 1
                matched_excludes.add(full_id)
                continue
            new_key = f"{name}__{norm_key}"  # 統合 meta キー(ダブルアンダースコアで衝突回避)
            merged_files[new_key] = entry    # パスは元の絶対パスのまま
            n_in += 1

        total_excluded += n_ex
        print(f"[{name}] 取り込み {n_in} 件 / 除外 {n_ex} 件  ({meta_path})")

    # マッチしなかった除外ID を警告
    unmatched = exclude_ids - matched_excludes
    if unmatched:
        for u in sorted(unmatched):
            print(f"警告: 除外IDがどのカテゴリにもマッチしませんでした: {u}", file=sys.stderr)

    # 統合 meta を出力(元の meta は変更しない)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged = {**extra_top_keys, "files": merged_files}
    out_path.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"\n統合完了: {out_path}\n"
        f"  総取り込み: {len(merged_files)} 件 / 除外: {total_excluded} 件"
    )


if __name__ == "__main__":
    main()
