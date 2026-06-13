# rvc-dataset-analyzer

RVC 学習データの**感情カバレッジ**を可視化し、「学習に追加すると最も効果的なセグメント」を
選ぶための分析ツール。rvc-webui の前処理成果物(`3_feature256/`, `2b_f0nsf/`, `1_16k_wavs/`)
を入力にする疎結合な独立リポジトリ。

> 目的ドメイン = 実況・ゲーム配信で使える、感情の起伏のある声(平常〜興奮〜叫び)。
> この「ドメイン内多様性」が広がるセグメントを見つけるのがゴール。

## 設計の要点

セグメント(10〜15秒)ごとに次を 1 ベクトルへ集約:

```
[ hubert平均(256) + f0統計(5) + 音量統計(4) ]
```

- **hubert平均**: 何を喋っているか(音韻)。`3_feature256/*.npy` の時間平均。
- **f0統計**: ピッチの高さ・レンジ・変動 = 興奮/叫びが素直に出る。`2b_f0nsf/*.npy` から、
  **有声フレームのみ**・**半音スケール**で median / range(p95-p5) / std / 変動量 / 有声比率。
- **音量統計**: ラウドネスとピーク(叫び)。`1_16k_wavs/*.wav` のフレーム RMS(dB)から
  mean / p95 / range / std。

### 次元不均衡への対処(重要)
256次元の hubert が距離を支配して f0/音量(感情)が埋もれないよう:
1. 全列を z-score 標準化
2. ブロック(hubert / f0 / volume)ごとに `1/sqrt(列数)` で総分散を揃え、重みを掛ける

`--feature-set` で見方を切替できる(段階的に何が効いているか確認するため):
- `combined` … 合わせ技(既定)
- `hubert` … 音韻のみ(hubert重み1, 他0)
- `prosody` … 感情のみ(f0+音量, hubert重み0)

## インストール

```bash
pip install -r requirements.txt
```

## 使い方(MVP / モードA)

`datasets.json` を用意:

```json
{
  "feature_set": "combined",
  "datasets": [
    {"name": "学習中(1h)",   "exp_dir": "/path/to/rvc-webui/logs/amitaro_now",   "color": "#1f77b4"},
    {"name": "別の配信(1h)", "exp_dir": "/path/to/rvc-webui/logs/amitaro_other", "color": "#ff7f0e"},
    {"name": "コーパス",     "exp_dir": "/path/to/rvc-webui/logs/corpus",        "color": "#d62728"}
  ]
}
```

```bash
python scripts/build_map.py datasets.json --out map.html
# 音量を使わない場合(wavが無い等): --no-wav
# 見方を変える:               --feature-set hubert   /   --feature-set prosody
```

出力:
- `map.html` … 触れる散布図。色=データセット。box/lasso で範囲選択すると、
  下のテキスト欄に該当セグメントの `feature_path` が列挙される(→試聴・学習フォルダへ)。
- `map.parquet` + `map.vectors.npy` … 集約特徴と座標のキャッシュ(モードB / 距離スコアの土台)。

## MVP で検証すること
1. 今の1時間と別の1時間を重ねる
   - 綺麗に重なる → どの1時間でも大差ない(総量を増やすだけ)
   - 離れた領域に新点 → 追加で多様性が稼げる(選ぶ価値あり)
2. コーパス読み上げを1サンプル混ぜる → 目的ドメインから離れてプロットされることを確認
   (過去の「読み上げは普段使いに悪化」を可視化で裏取り = ツールの妥当性確認)

## 動作確認(合成データ)
```bash
python scripts/_make_synthetic.py        # プロジェクト内 .synthetic_test/ に擬似成果物を生成
# 上のコマンドが「次に実行」する build コマンドを表示するのでそれを実行。例:
python scripts/build_map.py ".synthetic_test/datasets.json" --out ".synthetic_test/map.html"
```

## 構成
```
rvc_analyzer/
  io.py        rvc-webui 成果物の読み込み(セグメント=共通 basename)
  features.py  集約: hubert平均 + f0統計 + 音量統計
  embed.py     標準化 + ブロック重み付け + UMAP
  viz.py       plotly 触れる散布図(選択→パス出力)
scripts/
  build_map.py モードA(MVP)ランナー
  _make_synthetic.py  合成データ生成(動作確認用)
```

## 次の段階(未実装 / 設計のみ)
- **モードB**: キャッシュを読み込み、今の学習セットをハイライト・感情の穴を表示・
  追加候補を距離スコアでランク付け。`map.vectors.npy` をそのまま使える。
  - ランクは単純距離だと孤立外れ値を最優先しがち → 「薄いが塊で存在する領域」を優先する
    スコア設計に調整予定(例: k近傍密度で重み付け)。
- セグメント長は「既存の音声分割ツール」の仕様に合わせて調整(rvc-webui 側の再スライス有無を確認)。
