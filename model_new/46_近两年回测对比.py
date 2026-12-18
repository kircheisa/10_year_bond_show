# -*- coding: utf-8 -*-
"""
46_近两年回测对比.py — 近两年 walk-forward 回测：各模型预测隐含点位 vs 实际收益率

模型曲线（h10 为主）：
  XGB   周频（每5个交易日一期）——21协议超参，与40一致
  NN    月频（每21个交易日一期）——BiGRU(17脚本协议)单种子近似，控制算力
  融合  =(XGB+NN)/2，在NN期上计算
  实际  = asof 后 h 个交易日的真实收盘
防前视加固（生产脚本 asof=末日天然满足，回测显式执行）：
  - 训练标签截至 asof 前 h 个交易日（pos-h）；NN归一化/训练同窗
  - 隐含点位的|变动|中位数窗口同样截至 asof-h
输出：
  data_new/out/回测预测对比.csv           逐期明细
  data_new/out/近两年回测对比.html        多模型曲线报告（h10 四线/h20 两线/概率带）
  data_new/out/近两年回测对比_数据.js     供 40/45 时点预测(演示)HTML 内嵌的数据
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "data_ori" / "2026_ori_data_new.xlsx"
DATA = BASE / "data_new"
OUT = DATA / "out"

SHEET_D = "滚动稳健标准化日频"
YCOL = "中国:国债到期收益率:10年"
FEATS_FILE = "43v4nb_features.csv"
HORIZONS = [10, 20]
LAB_FILES = {10: "43v3_labels_bin_h10.csv", 20: "43v3_labels_bin_h20.csv"}
PARAMS = dict(max_depth=3, n_estimators=600, learning_rate=0.05,
              min_child_weight=8.0, reg_alpha=0.5, reg_lambda=2.0,
              subsample=0.8, colsample_bytree=0.8, tree_method="hist",
              random_state=42, eval_metric="logloss", n_jobs=4)
WIN = 756
STEP_XGB = 5        # XGB 回测步长：周频
STEP_NN = 21        # NN 回测步长：月频（单种子近似，控算力）
SPAN_DAYS = 730
MIN_TRAIN = 300


def load_y() -> pd.Series:
    raw = pd.read_excel(SRC, sheet_name=SHEET_D, header=None)
    hi = raw.index[raw[0] == "指标名称"][0]
    names = list(raw.iloc[hi, 1:])
    df = raw.iloc[hi + 1:].copy()
    df.columns = ["date"] + names
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index().apply(pd.to_numeric, errors="coerce")
    return df[YCOL].replace(0, pd.NA).dropna()


def load_nn17():
    spec = importlib.util.spec_from_file_location(
        "nn17", BASE / "model_nn" / "17_BiGRU训练_新基础数据_二分类.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def nn_proba_fold(nn17, feats_cols_arr: np.ndarray, lab, pos: int, h: int):
    """单种子 NN：训练截至 pos-h，预测 pos 行；返回下行概率（与40协议一致，除种子数）"""
    import torch
    from argparse import Namespace
    y_all = lab["label"].reindex(feats_cols_arr.index)
    w_all = lab["sample_weight"].reindex(feats_cols_arr.index)
    tr_hi = pos - h
    lo = max(0, pos - 1260)
    mu = np.nanmean(feats_cols_arr.values[lo:tr_hi + 1], axis=0)
    sd = np.nanstd(feats_cols_arr.values[lo:tr_hi + 1], axis=0) + 1e-8
    Xs = np.clip(np.nan_to_num((feats_cols_arr.values - mu) / sd), -8, 8).astype(np.float32)
    X_t = torch.from_numpy(Xs)
    y_arr = np.nan_to_num(y_all.values, nan=0).astype(int)
    w_arr = np.nan_to_num(w_all.values, nan=1.0).astype(float)
    args = Namespace(seq_len=60, purge_gap=-1, val_rate=0.2, epochs=80,
                     lr=5e-4, weight_decay=1e-4, patience=12, min_epochs=10,
                     label_smoothing=0.05, class_weight=True, batch_size=32,
                     noise_std=0.0, grad_clip=1.0, min_lr=1e-5, n_blocks=1,
                     hidden_size=64, gru_layers=2, dropout=0.5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = nn17.train_one_fold(args, X_t, y_arr, w_arr, 0, tr_hi, device,
                                   input_size=X_t.shape[1], seed=42)
    if model is None:
        return float("nan")
    return float(nn17.predict_proba(model, X_t, np.array([pos]), args, device)[0])


def main() -> None:
    if "--render-only" in sys.argv:
        df = pd.read_csv(OUT / "回测预测对比.csv")
        last = pd.Timestamp(df["asof"].max())
        make_html(df, last)
        make_js(df)
        print("渲染完成（使用已落盘明细）")
        return
    print("[1/5] 加载特征/标签/收益率 ...")
    feats = pd.read_csv(DATA / FEATS_FILE, index_col=0, parse_dates=True)
    y = load_y()
    dates = feats.index
    joined = {}
    for h in HORIZONS:
        lab = pd.read_csv(DATA / LAB_FILES[h], index_col=0, parse_dates=True)
        joined[h] = feats.join(lab, how="inner")
    print(f"  特征 {feats.shape[0]} 行 x {feats.shape[1]} 列 | 收益率至 {y.index.max().date()}")

    last = dates[-1]
    start_pos = max(int(np.searchsorted(dates, last - pd.Timedelta(days=SPAN_DAYS))), WIN // 2)
    asofs_x = list(dates[start_pos::STEP_XGB])
    asofs_n = list(dates[start_pos::STEP_NN])
    xset, nset = set(asofs_x), set(asofs_n)
    all_asofs = sorted(xset | nset)
    print(f"[2/5] 回测区间 {all_asofs[0].date()} ~ {last.date()} | "
          f"XGB {len(asofs_x)} 期(周频) | NN {len(asofs_n)} 期(月频,单种子近似) | "
          f"总期数 {len(all_asofs)}")

    nn17 = load_nn17()
    cols = feats.columns
    rows = []
    for k, asof in enumerate(all_asofs):
        pos = dates.get_loc(asof)
        if pd.isna(y.get(asof, np.nan)):
            continue
        rec = {"asof": asof.date().isoformat(), "close": round(float(y[asof]), 4)}
        chg10 = (y.shift(-10) - y).abs()
        chg10 = chg10[(chg10.index <= asof)
                      & (chg10.index >= asof - pd.Timedelta(days=SPAN_DAYS))].dropna()
        med10 = float(chg10.median()) * 100
        # ---- XGB h10 / h20（联合网格全量，保证融合同日可得）----
        rec["p10"] = rec["p20"] = np.nan
        rec["implied10"] = rec["implied20"] = np.nan
        rec["actual10"] = rec["actual20"] = np.nan
        a_pos = pos + 10                       # 真实值：全网格都算（NN/融合日期也要）
        if a_pos < len(y) and np.isfinite(float(y.iloc[a_pos])):
            rec["actual10"] = round(float(y.iloc[a_pos]), 4)
        for h in HORIZONS:
            end = pos - h
            tr = joined[h].iloc[max(0, end - WIN + 1):end + 1]
            tr = tr[tr["label"].notna() & tr["sample_weight"].notna()]
            if len(tr) < MIN_TRAIN or end < 0:
                continue
            m = xgb.XGBClassifier(**PARAMS)
            m.fit(tr[cols], tr["label"].astype(int),
                  sample_weight=tr["sample_weight"])
            p = float(m.predict_proba(feats.loc[[asof]])[:, 1][0])
            chg = (y.shift(-h) - y).abs()
            chg = chg[(chg.index <= asof)
                      & (chg.index >= asof - pd.Timedelta(days=SPAN_DAYS))].dropna()
            med_bp = float(chg.median()) * 100
            rec[f"p{h}"] = round(p, 3)
            rec[f"implied{h}"] = round(float(y[asof]) + (1 - 2 * p) * med_bp / 100, 4)
            if h == 20:
                a_pos = pos + h
                act = float(y.iloc[a_pos]) if a_pos < len(y) else np.nan
                rec["actual20"] = round(act, 4) if np.isfinite(act) else np.nan
        # ---- NN h10（月频子集）----
        rec["pnn10"] = rec["pfu10"] = np.nan
        rec["impliednn10"] = rec["impliedfu10"] = np.nan
        if asof in nset:
            try:
                pn = nn_proba_fold(nn17, feats, joined[10], pos, 10)
                if np.isfinite(pn):
                    rec["pnn10"] = round(pn, 3)
                    rec["impliednn10"] = round(
                        float(y[asof]) + (1 - 2 * pn) * med10 / 100, 4)
                    if np.isfinite(rec["p10"]):
                        pf = (rec["p10"] + pn) / 2
                        rec["pfu10"] = round(pf, 3)
                        rec["impliedfu10"] = round(
                            float(y[asof]) + (1 - 2 * pf) * med10 / 100, 4)
            except Exception as exc:  # noqa: BLE001
                print(f"  [NN失败 {asof.date()}] {exc}")
        rows.append(rec)
        if (k + 1) % 10 == 0:
            print(f"  ... {k + 1}/{len(all_asofs)} 期完成 "
                  f"(NN已算 {int(pd.DataFrame(rows)['pnn10'].notna().sum())} 期)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "回测预测对比.csv", index=False, encoding="utf-8-sig")
    print(f"[3/5] 明细落盘（{len(df)} 行）")

    lines = ["近两年 walk-forward 回测（XGB周频/NN月频单种子近似/融合=(XGB+NN)/2）",
             "标签截至 asof-h 防前视；隐含点位=当前值±(1-2p)×近730日|变动|中位数（与40一致）", ""]
    for h in HORIZONS:
        d = df.dropna(subset=[f"implied{h}", f"actual{h}"])
        if len(d):
            mae = (d[f"implied{h}"] - d[f"actual{h}"]).abs().mean() * 100
            corr = np.corrcoef(d[f"implied{h}"], d[f"actual{h}"])[0, 1]
            hit = (np.sign(d[f"implied{h}"] - d["close"])
                   == np.sign(d[f"actual{h}"] - d["close"])).mean()
            lines.append(f"h{h} XGB: 有效{len(d)}期 | MAE={mae:.1f}bp | "
                         f"相关={corr:.3f} | 方向命中={hit * 100:.1f}%")
    dn = df.dropna(subset=["impliednn10", "actual10"])
    if len(dn):
        for key, name in [("impliednn10", "NN(单seed)"), ("impliedfu10", "融合")]:
            mae = (dn[key] - dn["actual10"]).abs().mean() * 100
            corr = np.corrcoef(dn[key], dn["actual10"])[0, 1]
            hit = (np.sign(dn[key] - dn["close"])
                   == np.sign(dn["actual10"] - dn["close"])).mean()
            lines.append(f"h10 {name}: 有效{len(dn)}期 | MAE={mae:.1f}bp | "
                         f"相关={corr:.3f} | 方向命中={hit * 100:.1f}%")
    summary = "\n".join(lines)
    print(summary)
    (OUT / "近两年回测对比_汇总.txt").write_text(summary, encoding="utf-8")

    print("[4/5] 生成多模型曲线报告 HTML ...")
    make_html(df, last)
    print("[5/5] 生成内嵌数据 JS ...")
    make_js(df)
    print("  输出: 近两年回测对比.html / 近两年回测对比_数据.js / 回测预测对比.csv")


def _panel(df, h, model_keys, colors, title, last):
    act_col = "actual10" if h == 10 else f"actual{h}"
    d = df.dropna(subset=[act_col]).copy()
    if not len(d):
        return "<p>无数据</p>"
    W, Hh, T, B, L, R = 1060, 320, 22, 46, 56, 14
    ts = [pd.Timestamp(s) for s in d["asof"]]
    t0, t1 = ts[0], ts[-1]
    vals = [d["actual10" if h == 10 else f"actual{h}"], d["close"]] + \
           [d[k] for k in model_keys]
    lo = min(v.min() for v in vals) - 0.03
    hi_ = max(v.max() for v in vals) + 0.03

    def X(t):
        return L + (t - t0).total_seconds() / max((t1 - t0).total_seconds(), 1) * (W - L - R)

    def Y(v):
        return T + (hi_ - v) / (hi_ - lo) * (Hh - T - B)

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hh}" '
         f'font-family="Microsoft YaHei" font-size="12" style="background:#0B111C;'
         f'border-radius:10px">']
    for v in np.linspace(lo, hi_, 5):
        s.append(f'<line x1="{L}" y1="{Y(v):.0f}" x2="{W - R}" y2="{Y(v):.0f}" '
                 f'stroke="#1B2438"/><text x="{L - 8}" y="{Y(v) + 4:.0f}" '
                 f'text-anchor="end" fill="#556074" font-family="Consolas">{v:.2f}</text>')
    for i in range(0, len(ts), max(1, len(ts) // 8)):
        s.append(f'<text x="{X(ts[i]):.0f}" y="{Hh - 16}" text-anchor="middle" '
                 f'fill="#556074" font-family="Consolas">{ts[i].date()}</text>')
    act_col = "actual10" if h == 10 else f"actual{h}"
    dd = d.dropna(subset=[act_col])
    pts = " ".join(f"{X(pd.Timestamp(r['asof'])):.1f},{Y(r[act_col]):.1f}"
                   for _, r in dd.iterrows())
    s.append(f'<polyline points="{pts}" fill="none" stroke="#E8ECF4" stroke-width="2.4"/>')
    for _, r in dd.iterrows():
        s.append(f'<circle cx="{X(pd.Timestamp(r["asof"])):.1f}" '
                 f'cy="{Y(r[act_col]):.1f}" r="3" fill="#E8ECF4">'
                 f'<title>{r["asof"]} 实际(h{h}后) {r[act_col]:.3f}</title></circle>')
    for key, (color, dash, name) in model_keys.items():
        dd = d.dropna(subset=[key])
        pts = " ".join(f"{X(pd.Timestamp(r['asof'])):.1f},{Y(r[key]):.1f}"
                       for _, r in dd.iterrows())
        da = f'stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                 f'stroke-width="2" {da}/>')
        for _, r in dd.iterrows():
            s.append(f'<circle cx="{X(pd.Timestamp(r["asof"])):.1f}" '
                     f'cy="{Y(r[key]):.1f}" r="2.6" fill="{color}">'
                     f'<title>{r["asof"]} {name} {r[key]:.3f}</title></circle>')
    s.append(f'<text x="{L}" y="14" fill="#fff" font-weight="bold">{title}</text>')
    s.append("</svg>")
    return "".join(s)


def _panel_one(df, h: int, key: str, color: str, name: str) -> str:
    """单模型独立面板：该模型预测隐含点位 vs 实际收益率，标题带逐模型指标"""
    act_col = f"actual{h}"
    d = df.dropna(subset=[act_col, key]).copy()
    if not len(d):
        return "<p>无数据</p>"
    mae = (d[key] - d[act_col]).abs().mean() * 100
    corr = np.corrcoef(d[key], d[act_col])[0, 1]
    hit = (np.sign(d[key] - d["close"])
           == np.sign(d[act_col] - d["close"])).mean() * 100
    W, Hh, T, B, L, R = 1060, 300, 30, 46, 56, 14
    ts = [pd.Timestamp(s) for s in d["asof"]]
    t0, t1 = ts[0], ts[-1]
    lo = min(d[key].min(), d[act_col].min(), d["close"].min()) - 0.03
    hi_ = max(d[key].max(), d[act_col].max(), d["close"].max()) + 0.03

    def X(t):
        return L + (t - t0).total_seconds() / max((t1 - t0).total_seconds(), 1) * (W - L - R)

    def Y(v):
        return T + (hi_ - v) / (hi_ - lo) * (Hh - T - B)

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {Hh}" '
         f'style="width:100%;height:auto;background:#0B111C;border-radius:10px" '
         f'font-family="Microsoft YaHei" font-size="12">']
    for v in np.linspace(lo, hi_, 5):
        s.append(f'<line x1="{L}" y1="{Y(v):.0f}" x2="{W - R}" y2="{Y(v):.0f}" '
                 f'stroke="#1B2438"/><text x="{L - 8}" y="{Y(v) + 4:.0f}" '
                 f'text-anchor="end" fill="#556074" font-family="Consolas">{v:.2f}</text>')
    for i in range(0, len(ts), max(1, len(ts) // 8)):
        s.append(f'<text x="{X(ts[i]):.0f}" y="{Hh - 16}" text-anchor="middle" '
                 f'fill="#556074" font-family="Consolas">{ts[i].date()}</text>')
    pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(ts, d[act_col]))
    s.append(f'<polyline points="{pts}" fill="none" stroke="#E8ECF4" stroke-width="2.2"/>')
    for t, v in zip(ts, d[act_col]):
        s.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="3" fill="#E8ECF4">'
                 f'<title>{t.date()} 实际(h{h}后) {v:.3f}</title></circle>')
    pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(ts, d[key]))
    s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
             f'stroke-width="2" stroke-dasharray="7 5"/>')
    for t, v in zip(ts, d[key]):
        s.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="2.8" fill="{color}">'
                 f'<title>{t.date()} {name}预测 {v:.3f}</title></circle>')
    s.append(f'<text x="{L}" y="16" fill="#fff" font-weight="bold">'
             f'{name}（{color}虚线）预测隐含点位 vs 实际收益率（白实线）· h{h}</text>')
    s.append(f'<text x="{W - R}" y="16" text-anchor="end" fill="#8A94A8" '
             f'font-family="Consolas">MAE={mae:.1f}bp 相关={corr:.3f} '
             f'方向命中={hit:.1f}% n={len(d)}</text>')
    s.append("</svg>")
    return "".join(s)


def make_html(df: pd.DataFrame, last: pd.Timestamp) -> None:
    p_xgb = _panel_one(df, 10, "implied10", "#D4A017", "XGB")
    p_fu = _panel_one(df, 10, "impliedfu10", "#3FB950", "融合")
    p_nn = _panel_one(df, 10, "impliednn10", "#58A6FF", "NN(单seed)")
    p20 = _panel_one(df, 20, "implied20", "#9467BD", "XGB h20")

    d = df.dropna(subset=["p10"])
    ts = [pd.Timestamp(s) for s in d["asof"]]
    t0, t1 = ts[0], ts[-1]
    W, Hh, T, B, L, R = 1060, 150, 14, 40, 56, 14
    X = lambda t: L + (t - t0).total_seconds() / max((t1 - t0).total_seconds(), 1) * (W - L - R)
    Y = lambda v: T + (1 - v) * (Hh - T - B)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hh}" '
         f'font-family="Microsoft YaHei" font-size="12" style="background:#0B111C;'
         f'border-radius:10px">']
    s.append(f'<line x1="{L}" y1="{Y(0.5):.0f}" x2="{W - R}" y2="{Y(0.5):.0f}" '
             f'stroke="#39435C" stroke-dasharray="4 4"/>'
             f'<text x="{L - 8}" y="{Y(0.5) + 4:.0f}" text-anchor="end" fill="#556074" '
             f'font-family="Consolas">0.5</text>')
    pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(ts, d["p10"]))
    s.append(f'<polyline points="{pts}" fill="none" stroke="#3FB950" stroke-width="1.6"/>')
    for t, v in zip(ts, d["p10"]):
        col = "#3FB950" if v >= 0.5 else "#E5534B"
        s.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="2.5" fill="{col}">'
                 f'<title>{t.date()} XGB下行概率 {v:.2f}</title></circle>')
    s.append(f'<text x="{L}" y="12" fill="#fff" font-weight="bold">'
             f'h10 XGB 下行概率（>0.5 看下行）</text></svg>')
    prob = "".join(s)

    summary = (OUT / "近两年回测对比_汇总.txt").read_text(encoding="utf-8")
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>近两年回测对比 · 各模型预测隐含点位 vs 实际收益率</title><style>
body{{font-family:'Microsoft YaHei';margin:24px;background:#0E1420;color:#D8DEE9}}
h1{{color:#fff;font-size:22px}} h1 b{{color:#D4A017}}
.card{{background:#161E2E;border:1px solid #24304A;border-radius:12px;padding:16px;
margin-bottom:16px}}
pre{{white-space:pre-wrap;font-family:Consolas,monospace;font-size:12.5px;color:#A8B4C8;
background:#0B111C;border:1px solid #24304A;border-radius:8px;padding:12px}}
.lg span{{margin-right:18px;font-size:12.5px}}
svg{{width:100%;height:auto}}
</style></head><body>
<h1>近两年回测对比 · <b>各模型预测隐含点位 vs 实际收益率</b></h1>
<div class="card lg">
<span style="color:#E8ECF4">━ 实际收益率（真实值）</span>
<span style="color:#D4A017">╌ XGB预测</span>
<span style="color:#3FB950">╌ 融合预测</span>
<span style="color:#58A6FF">╌ NN预测(单seed月频)</span>
<span style="color:#9467BD">╌ XGB h20</span>
<span style="color:#8A94A8">悬停数据点查看数值 · 逐期明细见 回测预测对比.csv</span></div>
<div class="card">{p_xgb}</div>
<div class="card">{p_fu}</div>
<div class="card">{p_nn}</div>
<div class="card">{p20}</div>
<div class="card">{prob}</div>
<div class="card"><b style="color:#fff">汇总指标</b><pre>{summary}</pre>
<p style="color:#8A94A8;font-size:12px">口径：特征43v4nb、XGB21协议训练窗756条、NN按17脚本协议单种子月频近似；
预测值=隐含点位=当前值±(1-2p)×近730日|该周期变动|中位数（与生产口径一致）；
真实值=h个交易日后的实际收盘。生产版（3种子NN）仅对最新时点输出，不做历史逐期复算。</p></div>
</body></html>"""
    (OUT / "近两年回测对比.html").write_text(html, encoding="utf-8")
    (OUT / f"近两年回测对比_{last.date():%Y-%m-%d}.html").write_text(html, encoding="utf-8")


def make_js(df: pd.DataFrame) -> None:
    """40/45 内嵌数据（JSON）：近两年 h10 各模型隐含点位 + 实际"""
    import json
    d = df.dropna(subset=["implied10", "actual10"]).copy()
    dn = d.dropna(subset=["impliedfu10"])
    payload = {
        "dates": d["asof"].tolist(),
        "close": [round(v, 3) for v in d["close"]],
        "actual": [round(v, 3) for v in d["actual10"]],
        "xgb": [round(v, 3) for v in d["implied10"]],
        "nn_dates": dn["asof"].tolist(),
        "nn": [round(v, 3) for v in dn["impliednn10"]],
        "fu": [round(v, 3) for v in dn["impliedfu10"]],
        "nn_close": [round(v, 3) for v in dn["close"]],
        "nn_actual": [round(v, 3) for v in dn["actual10"]],
        "summary": (OUT / "近两年回测对比_汇总.txt").read_text(encoding="utf-8"),
    }
    (OUT / "近两年回测对比_数据.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
