# 引き継ぎドキュメント — rvc-dataset-analyzer

最終更新: 2026-06-14 / 状態: **MVP(モードA)実装・動作確認済み。実データ未接続。モードB未着手**

> このドキュメントは、別の AI(または別セッション)がこのプロジェクトを引き継ぐためのもの。
> 設計の経緯は会話に依存せず本書と `README.md` / `NEXT_dataset-analyzer.md` で完結させてある。
> **まず本書 → README.md → NEXT_dataset-analyzer.md(元の設計メモ)の順に読むこと。**

---

## 0. 30秒で把握

RVC 学習データの感情カバレッジを可視化し、追加する価値の高い音声セグメントを選ぶ分析ツール。
rvc-webui の前処理成果物を入力に、セグメント単位で
`[hubert平均 + f0統計 + 音量統計]` を集約 → UMAP で2D化 → plotly の触れる散布図にする。

**モードA(地図構築)は完成・テスト済み。** 合成データで端から端まで動作確認済み(190点)。
残作業は (a) 実データ接続の確認、(b) モードB(現学習セットのハイライト・穴表示・追加候補の
ランク付け)の実装。

---

## 1. リポジトリ構成と各ファイルの役割

```
rvc_analyzer/
  io.py        rvc-webui 成果物の読み込み。セグメント = 各ディレクトリ共通の basename。
               DatasetSpec(name, exp_dir, color, feature_dir, f0_dir, wav_dir, include)
  features.py  集約: hubert平均(256) + f0統計(5) + 音量統計(4) を 1 ベクトルへ。
               feature_blocks() がどの列がどのブロックかを返す(重み付けの要)。
  embed.py     impute_nan → standardize → apply_block_weights → UMAP。
               WeightConfig.from_feature_set("combined"/"hubert"/"prosody")。
  viz.py       plotly 触れる散布図。色=データセット。box/lasso 選択→パスをテキスト欄に列挙。
scripts/
  build_map.py        モードA(MVP)ランナー。datasets.json を読んで map.html + キャッシュを出力。
  _make_synthetic.py  合成データ生成(動作確認用。実データが無くてもパイプラインを検証できる)。
README.md / requirements.txt / example_map.html(合成データのデモ出力)
```

入出力の流れ:
```
datasets.json ─► build_map.py ─► map.html(地図) + map.parquet + map.vectors.npy(キャッシュ)
```

---

## 2. 確定済みの設計判断 ―― 勝手に変えないこと(不変条件)

これらは壁打ちで確定済み。実装の都合で崩さないこと。理由は README / 元メモ参照。

1. **特徴量は「hubert平均 + f0統計 + 音量統計」の合わせ技**。hubert だけだと感情が弱いため。
2. **次元不均衡の対処は必須**。hubert は 256 次元、f0/音量は数次元。素朴に連結すると hubert が
   距離を支配し感情が埋もれる。→ z-score 標準化 + ブロックごとに `1/sqrt(列数)` で分散を揃えて
   重み付け(`embed.apply_block_weights`)。**これを外すと目的が崩れる。**
3. **f0統計は有声フレームのみ(f0>0)・半音スケールで計算**。無声の 0 を混ぜると壊れる。
4. **セグメント = 各ディレクトリ共通の basename 1つ**。feat=`X.npy` / f0=`X.npy` / wav=`X.wav`。
5. **rvc-webui とは疎結合**。成果物(`3_feature256/`, `2b_f0nsf/`, `1_16k_wavs/`)を読むだけ。
   このツール側で hubert を動かさない(学習と同じ特徴空間を保証するため)。
6. **2モード構成**: モードA(重い・地図構築・キャッシュ)/ モードB(軽い・日常操作)。
7. **歌・コーパス読み上げは対象外/不採用**(理由は元メモ)。コーパスは「目的ドメイン外に出る」
   ことを確認するための妥当性検証サンプルとしてのみ使う。

---

## 3. 確認待ち事項(実データ接続。コードはどちらにも対応済み)

人間側が確認する。AI 側は datasets.json の値を信じてよい。

- **ディレクトリ名**: 既定は `3_feature256` / `2b_f0nsf` / `1_16k_wavs`。フォークで違う場合は
  `datasets.json` の各データセットに `feature_dir` / `f0_dir` / `wav_dir` を書いて上書き。
- **音量用 wav の有無**: 無ければ `--no-wav`(f0+hubert のみで動く)。
- **セグメント長**: rvc-webui の前処理が独自に再スライスする場合、10-15秒より短くなる可能性。
  分析自体は壊れない(粒度が細かくなるだけ)が、気になるなら前処理のスライス設定を確認。

---

## 4. 次のタスク(優先順・受け取りAI向けの具体仕様)

### タスク0(小・先にやる): モードA のキャッシュに scaler を保存
現状 `build_map.py` は生ベクトル `map.vectors.npy` と座標付き `map.parquet` を保存するが、
**標準化の mean/std と weights を保存していない**。モードB で候補ベクトルを同じ空間に写像するのに
必要。`embed()` の戻り `EmbedResult` に `mean` / `std` / `weights` / `hubert_dim` があるので、
`map.scaler.npz`(mean, std, hubert_dim, 各ブロック重み)として保存する処理を `build_map.py` に追加。

### タスク1(本命): モードB = `scripts/view_map.py`
キャッシュを読み込み、現学習セットをハイライトし、追加候補をランク付けする。

入力:
- `map.parquet` + `map.vectors.npy`(生ベクトル) + `map.scaler.npz`(タスク0で作る)
- 「現学習セット」の指定方法: データセット名 or stem リスト(`--current "学習中(1h)"` 等)

処理:
1. 生ベクトルを scaler(mean/std/weights)で標準化+重み付け(`embed` の前処理と同じ関数を再利用。
   `apply_block_weights(standardize(...)...)` を関数化して共有する)。
2. 各「非学習セグメント」に **新規性スコア** を付与。
   - **素朴版**: 学習セット内の最近傍点までの距離(または k 近傍平均距離)。
   - ⚠ **元メモの調整指示**: 素朴な距離は「孤立した1点」を最優先しがち。実況用途では
     「今薄いが、それなりの塊で存在する感情領域」を優先したい。
   - **推奨スコア設計(作りながら調整可)**:
     `score = (学習セットからの距離) × (候補側の局所密度)`
     局所密度 = 半径 r 内の候補近傍数、または候補 k 近傍平均距離の逆数。
     → 学習から遠く、かつ似た候補が周囲に多い(=実在する領域)ほど高スコア。
     孤立外れ値は密度が低いので自然に下がる。
3. 可視化: 学習セット=1色、上位N候補=強調色、その他=薄色。感情の「穴」(学習点が無い領域)が
   見えるように。`viz.py` を流用しつつ、ランク表(CSV)も出力。

出力:
- `candidates.csv`(stem, feature_path, score, 主要統計)スコア降順。
- ハイライト版 `map_modeB.html`。

### タスク2(任意・後): 38時間フルでモードA
MVP は1〜2時間で仮説検証。問題なければ全 experiment を datasets.json に並べて地図を作る。
点数は ~1万(38h / 12s)程度。UMAP は数分で収まる想定。

---

## 5. 落とし穴 / 壊さないで欲しい点

- **ブロック重み付けを外さない**(§2-2)。「とりあえず全部 concat して UMAP」に戻すと感情が埋もれる。
- **f0 は有声のみ**(§2-3)。`features.f0_stats` の `f0_hz[f0_hz > 1.0]` を残すこと。
- **NaN 補完**: ほぼ無声のセグメントは f0/音量統計が NaN になる。`embed.impute_nan` で列中央値補完
  してから標準化している。新しい統計量を足すときも NaN 経路を意識すること。
- **モードB の空間整合**: 候補は必ずモードA と同じ scaler で標準化する(タスク0)。
  別々に標準化すると距離が無意味になる。
- **UMAP の random_state**: 再現性のため 42 固定(その代わり単一スレッド警告が出るが無害)。
- **plotly 選択UI**: `viz.py` 末尾の後付け JS(`selpaths` textarea + `plotly_selected`)。
  `to_html` の出力に依存しているので、出力方法を変えるなら JS の注入位置も合わせる。

---

## 6. 動作確認手順(実データ無しでも可)

```bash
pip install -r requirements.txt
python scripts/_make_synthetic.py
# ↑が表示する build コマンドを実行(例):
python scripts/build_map.py ".synthetic_test/datasets.json" --out ".synthetic_test/map.html"
# .synthetic_test/map.html をブラウザで開く。3色の散布図 + 選択→パス列挙が動けばOK。
```

feature_set の切替確認:
```bash
python scripts/build_map.py ".synthetic_test/datasets.json" --out hubert.html  --feature-set hubert
python scripts/build_map.py ".synthetic_test/datasets.json" --out prosody.html --feature-set prosody
```
prosody では「興奮配信(f0高く広い・大音量)」が他から離れて見えるのが正しい挙動。

---

## 7. 並走している別タスク(混同しないこと)
- `NEXT_japanese-hubert-large.md`(別メモ)= hubert を large に差し替える話。**本ツールとは別件。**
  本ツールの方が独立性が高い。large の pretrain 問題への間接的対抗(良いデータ選択で弱い pretrain を
  補う)という関係はあるが、コードは独立。
