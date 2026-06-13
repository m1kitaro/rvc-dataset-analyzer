"""触れる散布図(plotly HTML)。

 - データセットごとに色分け(MVP: 今の1時間 / 別の1時間 / コーパス を重ねる)。
 - ホバーで stem・f0中央値・音量・長さを表示。
 - 範囲選択(box/lasso)した点の feature_path を下のテキスト欄に列挙
   → コピーして試聴・学習フォルダへ移動、に繋げる(設計の「選択→パス出力」)。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def _hover_text(row) -> str:
    m = row["meta"]
    parts = [f"<b>{row['stem']}</b> ({row['dataset']})"]
    parts.append(f"長さ: {m.get('duration_sec','?')}s")
    if m.get("median_semitone") is not None:
        parts.append(f"f0中央: {m['median_semitone']} / レンジ: {m.get('range_semitone','?')}")
    if m.get("vol_p95_db") is not None:
        parts.append(f"音量p95: {m['vol_p95_db']}dB / レンジ: {m.get('vol_range_db','?')}")
    return "<br>".join(parts)


def build_figure(df: pd.DataFrame, colors: dict[str, str] | None = None) -> go.Figure:
    fig = go.Figure()
    for name, sub in df.groupby("dataset", sort=False):
        fig.add_trace(go.Scattergl(
            x=sub["x"], y=sub["y"],
            mode="markers",
            name=name,
            marker=dict(size=6, opacity=0.7,
                        color=(colors or {}).get(name)),
            text=[_hover_text(r) for _, r in sub.iterrows()],
            customdata=sub["feature_path"].tolist(),
            hovertemplate="%{text}<extra></extra>",
        ))
    fig.update_layout(
        title="RVC データセット 感情カバレッジ地図 (UMAP)",
        xaxis_title="UMAP-1", yaxis_title="UMAP-2",
        dragmode="select",
        legend=dict(title="データセット"),
        height=720, margin=dict(l=40, r=40, t=60, b=40),
        template="plotly_white",
    )
    return fig


# 選択した点の feature_path をテキスト欄に出すための後付け JS。
_SELECT_JS = """
<div style="margin:12px 0;font-family:sans-serif">
  <b>選択したセグメントのパス</b>
  (box/lasso 選択 → ここに列挙。コピーして試聴・学習フォルダへ)
  <textarea id="selpaths" style="width:100%;height:160px;margin-top:6px;
    font-family:monospace;font-size:12px"></textarea>
  <div id="selcount" style="color:#666;font-size:12px"></div>
</div>
<script>
(function(){
  var gd = document.querySelectorAll('.plotly-graph-div')[0];
  if(!gd) return;
  function dump(ev){
    var paths = [];
    if(ev && ev.points){
      ev.points.forEach(function(p){
        if(p.customdata) paths.push(p.customdata);
      });
    }
    document.getElementById('selpaths').value = paths.join('\\n');
    document.getElementById('selcount').innerText = paths.length + ' 件選択';
  }
  gd.on('plotly_selected', dump);
  gd.on('plotly_deselect', function(){ dump({points:[]}); });
})();
</script>
"""


def write_html(df: pd.DataFrame, out_path: str, colors: dict[str, str] | None = None):
    fig = build_figure(df, colors)
    html = fig.to_html(include_plotlyjs="cdn", full_html=True, div_id="map")
    html = html.replace("</body>", _SELECT_JS + "\n</body>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path
