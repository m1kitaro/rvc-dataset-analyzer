#!/usr/bin/env python3
"""合成データで全パイプラインの動作確認。
rvc-webui の成果物を模した 3 データセットを作り、build_map のロジックを通す。
データセット間で f0/音量の分布をわざと変え、UMAP で分離が見えるか確認する。"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# プロジェクト内に出力する(OS非依存)。
# /tmp はWindowsだとカレントドライブのルートC:\tmpに化けるため避ける。
ROOT = Path(__file__).resolve().parents[1] / ".synthetic_test"
SR = 16000
rng = np.random.default_rng(0)


def make_dataset(name, n_segs, *, hubert_center, f0_base, f0_spread, loud):
    exp = ROOT / name
    for sub in ("3_feature256", "2b_f0nsf", "1_16k_wavs"):
        (exp / sub).mkdir(parents=True, exist_ok=True)
    for i in range(n_segs):
        T = rng.integers(400, 700)  # ~8-14s @20ms
        # hubert: データセット毎に中心を少しずらした 256 次元
        feat = rng.normal(hubert_center, 1.0, size=(T, 256)).astype(np.float32)
        # f0: base を中心に spread のレンジ。3割を無声(0)に。
        f0 = rng.normal(f0_base, f0_spread, size=T)
        f0[rng.random(T) < 0.3] = 0.0
        f0 = np.clip(f0, 0, 600).astype(np.float32)
        # wav: 音量レベル loud のノイズ的信号(統計だけ見るので中身は適当)
        wav = (rng.normal(0, loud, size=int(SR * T * 0.02))).astype(np.float32)
        wav = np.clip(wav, -1, 1)
        np.save(exp / "3_feature256" / f"{name}_{i:04d}.npy", feat)
        np.save(exp / "2b_f0nsf" / f"{name}_{i:04d}.npy", f0)
        sf.write(exp / "1_16k_wavs" / f"{name}_{i:04d}.wav", wav, SR)
    return str(exp)


def main():
    if ROOT.exists():
        import shutil; shutil.rmtree(ROOT)
    # 平常トーク / 興奮(高く広いf0・大音量) / コーパス(別hubert中心・狭いf0)
    d1 = make_dataset("now1h", 80, hubert_center=0.0, f0_base=180, f0_spread=20, loud=0.05)
    d2 = make_dataset("other1h", 80, hubert_center=0.05, f0_base=200, f0_spread=45, loud=0.12)
    d3 = make_dataset("corpus", 30, hubert_center=1.2, f0_base=160, f0_spread=12, loud=0.06)

    cfg = {
        "feature_set": "combined",
        "datasets": [
            {"name": "学習中(1h)", "exp_dir": d1, "color": "#1f77b4"},
            {"name": "別の配信(1h)", "exp_dir": d2, "color": "#ff7f0e"},
            {"name": "コーパス", "exp_dir": d3, "color": "#d62728"},
        ],
    }
    cfg_path = ROOT / "datasets.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print("生成完了:", ROOT)
    print("次に実行(パスはコピペ可):")
    print(f'  python scripts/build_map.py "{cfg_path}" --out "{ROOT / "map.html"}"')


if __name__ == "__main__":
    main()
