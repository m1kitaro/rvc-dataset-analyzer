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
    if m.get("f0_median_semitone") is not None:
        parts.append(f"f0中央: {m['f0_median_semitone']} / レンジ: {m.get('f0_range_semitone','?')}")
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


def build_mode_b_figure(
    df: pd.DataFrame,
    *,
    top_n: int = 20,
    current_color: str = "#1f77b4",
    top_color: str = "#e377c2",
    other_color: str = "#cccccc",
) -> go.Figure:
    """モードB: 学習セット / 上位候補 / その他を色分けした散布図。"""
    fig = go.Figure()
    role_order = [
        ("other", "その他", other_color, 0.25, 4),
        ("current", "現学習セット", current_color, 0.85, 7),
        ("top", "追加候補(上位)", top_color, 0.95, 9),
    ]
    for role, label, color, opacity, size in role_order:
        sub = df[df["role"] == role]
        if sub.empty:
            continue
        if role == "top":
            sub = sub.sort_values("score", ascending=False).head(top_n)
        hover = []
        for _, r in sub.iterrows():
            text = _hover_text(r)
            if role == "top" and pd.notna(r.get("score")):
                text += f"<br>スコア: {r['score']:.3f}"
            hover.append(text)
        fig.add_trace(go.Scattergl(
            x=sub["x"], y=sub["y"],
            mode="markers",
            name=label,
            marker=dict(size=size, opacity=opacity, color=color),
            text=hover,
            customdata=sub["feature_path"].tolist(),
            hovertemplate="%{text}<extra></extra>",
        ))
    fig.update_layout(
        title="RVC データセット地図 — モードB(学習セット + 追加候補)",
        xaxis_title="UMAP-1", yaxis_title="UMAP-2",
        dragmode="select",
        legend=dict(title="区分"),
        height=720, margin=dict(l=40, r=40, t=60, b=40),
        template="plotly_white",
    )
    return fig


def build_quality_figure(
    df: pd.DataFrame,
    *,
    top_n: int = 50,
    risk_color: str = "#d62728",
    other_color: str = "#cccccc",
) -> go.Figure:
    """品質スクリーニングモード: 高リスク候補 / その他を色分けした散布図。"""
    fig = go.Figure()
    role_order = [
        ("other", "その他", other_color, 0.2, 4),
        ("top", "高リスク候補", risk_color, 0.9, 8),
    ]
    for role, label, color, opacity, size in role_order:
        sub = df[df["role"] == role]
        if sub.empty:
            continue
        if role == "top":
            sub = sub.sort_values("score", ascending=False, na_position="first").head(top_n)
        hover = []
        for _, r in sub.iterrows():
            text = _hover_text(r)
            if role == "top":
                f0_nan = r.get("f0_nan", False)
                if f0_nan:
                    text += "<br><b>⚠ f0 NaN(f0抽出失敗)</b>"
                elif pd.notna(r.get("score")):
                    text += f"<br>リスクスコア: {r['score']:.3f}"
            hover.append(text)
        fig.add_trace(go.Scattergl(
            x=sub["x"], y=sub["y"],
            mode="markers",
            name=label,
            marker=dict(size=size, opacity=opacity, color=color),
            text=hover,
            customdata=sub["feature_path"].tolist(),
            hovertemplate="%{text}<extra></extra>",
        ))
    fig.update_layout(
        title="RVC データセット地図 — 品質スクリーニング(高リスク候補)",
        xaxis_title="UMAP-1", yaxis_title="UMAP-2",
        dragmode="select",
        legend=dict(title="区分"),
        height=720, margin=dict(l=40, r=40, t=60, b=40),
        template="plotly_white",
    )
    return fig


def write_quality_html(
    df: pd.DataFrame,
    out_path: str,
    *,
    top_n: int = 50,
    risk_color: str = "#d62728",
    other_color: str = "#cccccc",
):
    fig = build_quality_figure(df, top_n=top_n, risk_color=risk_color, other_color=other_color)
    html = fig.to_html(include_plotlyjs="cdn", full_html=True, div_id="map")
    html = html.replace("</body>", _SELECT_JS + "\n</body>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


def build_excitement_figure(
    df: pd.DataFrame,
    *,
    top_n: int = 200,
    top_color: str = "#d62728",
    other_color: str = "#cccccc",
) -> go.Figure:
    """興奮モード: 上位候補 / その他を色分けした散布図。"""
    fig = go.Figure()
    role_order = [
        ("other", "その他", other_color, 0.2, 4),
        ("top", "興奮候補(上位)", top_color, 0.9, 8),
    ]
    for role, label, color, opacity, size in role_order:
        sub = df[df["role"] == role]
        if sub.empty:
            continue
        if role == "top":
            sub = sub.sort_values("score", ascending=False).head(top_n)
        hover = []
        for _, r in sub.iterrows():
            text = _hover_text(r)
            if role == "top" and pd.notna(r.get("score")):
                text += f"<br>興奮スコア: {r['score']:.3f}"
            hover.append(text)
        fig.add_trace(go.Scattergl(
            x=sub["x"], y=sub["y"],
            mode="markers",
            name=label,
            marker=dict(size=size, opacity=opacity, color=color),
            text=hover,
            customdata=sub["feature_path"].tolist(),
            hovertemplate="%{text}<extra></extra>",
        ))
    fig.update_layout(
        title="RVC データセット地図 — 興奮モード(f0 ベース)",
        xaxis_title="UMAP-1", yaxis_title="UMAP-2",
        dragmode="select",
        legend=dict(title="区分"),
        height=720, margin=dict(l=40, r=40, t=60, b=40),
        template="plotly_white",
    )
    return fig


def write_excitement_html(
    df: pd.DataFrame,
    out_path: str,
    *,
    top_n: int = 200,
    top_color: str = "#d62728",
    other_color: str = "#cccccc",
):
    fig = build_excitement_figure(df, top_n=top_n, top_color=top_color, other_color=other_color)
    html = fig.to_html(include_plotlyjs="cdn", full_html=True, div_id="map")
    html = html.replace("</body>", _SELECT_JS + "\n</body>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


def write_mode_b_html(
    df: pd.DataFrame,
    out_path: str,
    *,
    top_n: int = 20,
    current_color: str = "#1f77b4",
    top_color: str = "#e377c2",
    other_color: str = "#cccccc",
):
    fig = build_mode_b_figure(
        df, top_n=top_n,
        current_color=current_color,
        top_color=top_color,
        other_color=other_color,
    )
    html = fig.to_html(include_plotlyjs="cdn", full_html=True, div_id="map")
    html = html.replace("</body>", _SELECT_JS + "\n</body>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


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
