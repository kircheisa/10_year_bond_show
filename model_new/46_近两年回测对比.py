# -*- coding: utf-8 -*-
"""
46_近两年回测对比.py — 近两年 walk-forward 回测：基线 vs 改进版（准确率提升方案落地）

改进方案（L0-L3）：
  L0 口径：±2bp 死区（|实际变动|<2bp 记走平不计命中）、分年度指标、朴素基线对照
  L1 策略：顺势过滤(20日动量同向才表态)、强置信分层(|p-0.5|>=0.2)、双过滤
  L2 特征：运行时构建 regime 特征（动量20/60、波动率z、归一化趋势）——只用历史数据
  L3 训练：多窗融合（504/756/1260 三窗概率平均）替代单756窗
对照变体（h10）：
  V0 基线   = 43v4nb 特征 + 756 单窗（与生产一致）
  V1        = V0 + regime 特征（隔离特征贡献）
  V2 改进版 = V1 + 三窗概率融合（完整改进）
h20 只跑 V0 与 V2。NN 保持月频单种子；融合概率用 V2 XGB。
防前视：训练标签截至 asof-h；regime 特征全部为滚动历史窗口。
输出：回测预测对比.csv / 近两年回测对比.html(+日期副本) / 近两年回测对比_数据.json / _汇总.txt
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
ALL_LABS = {5: "43v3_labels_bin.csv", 10: "43v3_labels_bin_h10.csv",
            15: "43v3_labels_bin_h15.csv", 20: "43v3_labels_bin_h20.csv"}
PARAMS = dict(max_depth=3, n_estimators=600, learning_rate=0.05,
              min_child_weight=8.0, reg_alpha=0.5, reg_lambda=2.0,
              subsample=0.8, colsample_bytree=0.8, tree_method="hist",
              random_state=42, eval_metric="logloss", n_jobs=4)
WIN = 756
WINS_MULTI = [504, 756, 1260]     # L3 多窗
STEP_XGB = 5
STEP_NN = 21
SPAN_DAYS = 730
MIN_TRAIN = 300
DEADZONE_BP = 2.0                 # L0 死区
CONF_TH = 0.20                    # L1 强置信阈值


def load_y() -> pd.Series:
    raw = pd.read_excel(SRC, sheet_name=SHEET_D, header=None)
    hi = raw.index[raw[0] == "指标名称"][0]
    names = list(raw.iloc[hi, 1:])
    df = raw.iloc[hi + 1:].copy()
    df.columns = ["date"] + names
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index().apply(pd.to_numeric, errors="coerce")
    return df[YCOL].replace(0, pd.NA).dropna()


def regime_features(y: pd.Series) -> pd.DataFrame:
    """L2 regime 特征：全部滚动历史窗口，无未来数据"""
    chd = (y - y.shift(1)) * 100
    reg = pd.DataFrame(index=y.index)
    reg["regime__mom20"] = (y - y.shift(20)) * 100
    reg["regime__mom60"] = (y - y.shift(60)) * 100
    vol20 = chd.rolling(20).std()
    reg["regime__vol20_z"] = ((vol20 - vol20.rolling(250).mean())
                              / (vol20.rolling(250).std() + 1e-9))
    reg["regime__trend20"] = reg["regime__mom20"] / (vol20 * np.sqrt(20) + 1e-9)
    return reg


def load_nn17():
    spec = importlib.util.spec_from_file_location(
        "nn17", BASE / "model_nn" / "17_BiGRU训练_新基础数据_二分类.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def nn_proba_fold(nn17, feats: pd.DataFrame, lab, pos: int, h: int):
    """单种子 NN：训练截至 pos-h，预测 pos 行（与40协议一致，除种子数）"""
    import torch
    from argparse import Namespace
    y_all = lab["label"].reindex(feats.index)
    w_all = lab["sample_weight"].reindex(feats.index)
    tr_hi = pos - h
    lo = max(0, pos - 1260)
    mu = np.nanmean(feats.values[lo:tr_hi + 1], axis=0)
    sd = np.nanstd(feats.values[lo:tr_hi + 1], axis=0) + 1e-8
    Xs = np.clip(np.nan_to_num((feats.values - mu) / sd), -8, 8).astype(np.float32)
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


def _xgb_p(joined: pd.DataFrame, cols, end: int, wins, asof) -> float:
    """训练(标签截至end)并预测asof；多窗时返回概率平均"""
    ps = []
    for w in wins:
        tr = joined.iloc[max(0, end - w + 1):end + 1]
        tr = tr[tr["label"].notna() & tr["sample_weight"].notna()]
        if len(tr) < MIN_TRAIN:
            continue
        m = xgb.XGBClassifier(**PARAMS)
        m.fit(tr[cols], tr["label"].astype(int), sample_weight=tr["sample_weight"])
        ps.append(float(m.predict_proba(asof)[:, 1][0]))
    return float(np.mean(ps)) if ps else float("nan")


def main() -> None:
    if "--render-only" in sys.argv:
        df = pd.read_csv(OUT / "回测预测对比.csv")
        last = pd.Timestamp(df["asof"].max())
        summary = build_summary(df)
        (OUT / "近两年回测对比_汇总.txt").write_text(summary, encoding="utf-8")
        make_html(df, last)
        make_js(df)
        print("渲染完成（使用已落盘明细）")
        return
    print("[1/5] 加载特征/标签/收益率 ...")
    feats = pd.read_csv(DATA / FEATS_FILE, index_col=0, parse_dates=True)
    y = load_y()
    dates = feats.index
    reg = regime_features(y).reindex(dates).ffill()
    feats_r = feats.join(reg)
    cols0 = list(feats.columns)
    cols1 = list(feats_r.columns)
    joined = {h: feats.join(pd.read_csv(DATA / ALL_LABS[h],
                                        index_col=0, parse_dates=True), how="inner")
              for h in ALL_LABS}
    joined_r = {h: feats_r.join(pd.read_csv(DATA / ALL_LABS[h],
                                            index_col=0, parse_dates=True), how="inner")
                for h in ALL_LABS}
    print(f"  特征 {feats.shape} + regime {reg.shape[1]} 列 | 收益率至 {y.index.max().date()}")

    last = dates[-1]
    start_pos = max(int(np.searchsorted(dates, last - pd.Timedelta(days=SPAN_DAYS))), WIN // 2)
    asofs_x = list(dates[start_pos::STEP_XGB])
    asofs_n = list(dates[start_pos::STEP_NN])
    xset, nset = set(asofs_x), set(asofs_n)
    all_asofs = sorted(xset | nset)
    print(f"[2/5] 回测区间 {all_asofs[0].date()} ~ {last.date()} | "
          f"XGB {len(asofs_x)} 期 | NN {len(asofs_n)} 期 | 总 {len(all_asofs)} 期")

    nn17 = load_nn17()
    rows = []
    for k, asof in enumerate(all_asofs):
        pos = dates.get_loc(asof)
        if pd.isna(y.get(asof, np.nan)):
            continue
        rec = {"asof": asof.date().isoformat(), "close": round(float(y[asof]), 4),
               "mom20": round(float(reg.loc[asof, "regime__mom20"]), 2)}
        chg = (y.shift(-10) - y).abs()
        chg = chg[(chg.index <= asof)
                  & (chg.index >= asof - pd.Timedelta(days=SPAN_DAYS))].dropna()
        med10 = float(chg.median()) * 100
        a_date = dates[min(pos + 10, len(dates) - 1)]
        rec["actual10"] = (round(float(y[a_date]), 4)
                           if pd.notna(y.get(a_date, np.nan)) else np.nan)
        # ---- h10 变体 V0/V1/V2 ----
        end = pos - 10
        rec["p0"] = rec["p1"] = rec["p2"] = np.nan
        if end >= 0:
            xrow = feats.loc[[asof]]
            xrrow = feats_r.loc[[asof]]
            rec["p0"] = round(_xgb_p(joined[10], cols0, end, [WIN], xrow), 3)
            rec["p1"] = round(_xgb_p(joined_r[10], cols1, end, [WIN], xrrow), 3)
            rec["p2"] = round(_xgb_p(joined_r[10], cols1, end, WINS_MULTI, xrrow), 3)
        for tag, p in [("imp0", "p0"), ("imp1", "p1"), ("imp2", "p2")]:
            rec[tag] = (round(float(y[asof]) + (1 - 2 * rec[p]) * med10 / 100, 4)
                        if np.isfinite(rec[p]) else np.nan)
        # ---- h20 V0/V2 ----
        end20 = pos - 20
        rec["q0"] = rec["q2"] = np.nan
        if end20 >= 0:
            chg20 = (y.shift(-20) - y).abs()
            chg20 = chg20[(chg20.index <= asof)
                          & (chg20.index >= asof - pd.Timedelta(days=SPAN_DAYS))].dropna()
            med20 = float(chg20.median()) * 100
            xrow = feats.loc[[asof]]
            xrrow = feats_r.loc[[asof]]
            rec["q0"] = round(_xgb_p(joined[20], cols0, end20, [WIN], xrow), 3)
            rec["q2"] = round(_xgb_p(joined_r[20], cols1, end20, WINS_MULTI, xrrow), 3)
            a20 = dates[min(pos + 20, len(dates) - 1)]
            rec["actual20"] = (round(float(y[a20]), 4)
                               if pd.notna(y.get(a20, np.nan)) else np.nan)
            rec["imp20v0"] = (round(float(y[asof]) + (1 - 2 * rec["q0"]) * med20 / 100, 4)
                              if np.isfinite(rec["q0"]) else np.nan)
            rec["imp20v2"] = (round(float(y[asof]) + (1 - 2 * rec["q2"]) * med20 / 100, 4)
                              if np.isfinite(rec["q2"]) else np.nan)
        else:
            rec["actual20"] = rec["imp20v0"] = rec["imp20v2"] = np.nan
        # ---- h5 / h15 V0（生产口径，四周期完整对照）----
        for h, pk, ik, ak in [(5, "s5", "implied5", "actual5"),
                              (15, "s15", "implied15", "actual15")]:
            end = pos - h
            rec[pk] = rec[ik] = rec[ak] = np.nan
            if end < 0:
                continue
            chg_h = (y.shift(-h) - y).abs()
            chg_h = chg_h[(chg_h.index <= asof)
                          & (chg_h.index >= asof - pd.Timedelta(days=SPAN_DAYS))].dropna()
            med_h = float(chg_h.median()) * 100
            tr = joined[h].iloc[max(0, end - WIN + 1):end + 1]
            tr = tr[tr["label"].notna() & tr["sample_weight"].notna()]
            if len(tr) < MIN_TRAIN:
                continue
            m = xgb.XGBClassifier(**PARAMS)
            m.fit(tr[cols0], tr["label"].astype(int), sample_weight=tr["sample_weight"])
            p = float(m.predict_proba(feats.loc[[asof]])[:, 1][0])
            rec[pk] = round(p, 3)
            rec[ik] = round(float(y[asof]) + (1 - 2 * p) * med_h / 100, 4)
            a_h = dates[min(pos + h, len(dates) - 1)]
            rec[ak] = (round(float(y[a_h]), 4)
                       if pd.notna(y.get(a_h, np.nan)) else np.nan)
        # ---- NN 月频 + 融合(用V2) ----
        rec["pnn10"] = rec["pfu10"] = np.nan
        rec["impliednn10"] = rec["impliedfu10"] = np.nan
        if asof in nset:
            try:
                pn = nn_proba_fold(nn17, feats, joined[10], pos, 10)
                if np.isfinite(pn):
                    rec["pnn10"] = round(pn, 3)
                    rec["impliednn10"] = round(
                        float(y[asof]) + (1 - 2 * pn) * med10 / 100, 4)
                    if np.isfinite(rec["p2"]):
                        pf = (rec["p2"] + pn) / 2
                        rec["pfu10"] = round(pf, 3)
                        rec["impliedfu10"] = round(
                            float(y[asof]) + (1 - 2 * pf) * med10 / 100, 4)
            except Exception as exc:  # noqa: BLE001
                print(f"  [NN失败 {asof.date()}] {exc}")
        rows.append(rec)
        if (k + 1) % 10 == 0:
            print(f"  ... {k + 1}/{len(all_asofs)} 期完成")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "回测预测对比.csv", index=False, encoding="utf-8-sig")
    print(f"[3/5] 明细落盘（{len(df)} 行）")

    summary = build_summary(df)
    print(summary)
    (OUT / "近两年回测对比_汇总.txt").write_text(summary, encoding="utf-8")

    print("[4/5] 生成报告 HTML ...")
    make_html(df, last)
    print("[5/5] 生成内嵌数据 JSON ...")
    make_js(df)
    print("  完成")


def _hit_block(d: pd.DataFrame, imp: str, act: str, name: str) -> list[str]:
    """L0 口径：严格命中 + 死区(>=2bp)命中 + 朴素基线，分年度"""
    out = []
    dd = d.dropna(subset=[imp, act]).copy()
    dd["move"] = (dd[act] - dd["close"]) * 100
    dd["pred_dn"] = dd[imp] < dd["close"]
    dd["act_dn"] = dd["move"] < 0
    dd["hit"] = dd["pred_dn"] == dd["act_dn"]
    strict = dd["hit"].mean() * 100
    naive = dd["act_dn"].mean() * 100
    s = dd[dd["move"].abs() >= DEADZONE_BP]
    big_hit = s["hit"].mean() * 100 if len(s) else float("nan")
    big_naive = s["act_dn"].mean() * 100 if len(s) else float("nan")
    out.append(f"  {name}: 严格命中 {strict:.1f}% | ≥{DEADZONE_BP:.0f}bp "
               f"{big_hit:.1f}% (n={len(s)}, 朴素基线 {big_naive:.1f}%)")
    for yr, g in s.groupby(s["asof"].str[:4]):
        out.append(f"     {yr}: 命中 {g['hit'].mean() * 100:.0f}% "
                   f"(n={len(g)}, 朴素 {g['act_dn'].mean() * 100:.0f}%)")
    return out


def _strategy_block(d: pd.DataFrame) -> list[str]:
    """L1 策略过滤：顺势 / 强置信 / 双过滤（V2 h10，死区子集）"""
    out = []
    dd = d.dropna(subset=["imp2", "actual10", "mom20"]).copy()
    dd["move"] = (dd["actual10"] - dd["close"]) * 100
    dd = dd[dd["move"].abs() >= DEADZONE_BP]
    dd["pred_dn"] = dd["imp2"] < dd["close"]
    dd["act_dn"] = dd["move"] < 0
    dd["hit"] = dd["pred_dn"] == dd["act_dn"]
    dd["mom_dn"] = dd["mom20"] < 0
    dd["agree"] = dd["pred_dn"] == dd["mom_dn"]
    dd["conf"] = (dd["p2"] - 0.5).abs()
    n = len(dd)
    for name, mask in [("顺势过滤(20日动量同向)", dd["agree"]),
                       (f"强置信(|p-0.5|≥{CONF_TH})", dd["conf"] >= CONF_TH),
                       ("双过滤(顺势+强置信)", dd["agree"] & (dd["conf"] >= CONF_TH))]:
        g = dd[mask]
        if len(g):
            out.append(f"  {name}: 命中 {g['hit'].mean() * 100:.1f}% "
                       f"(n={len(g)}, 覆盖率 {len(g) / n * 100:.0f}%)")
    return out


def build_summary(df: pd.DataFrame) -> str:
    L = ["近两年回测改进对比（防前视：标签截至asof-h；死区=|实际变动|<2bp不计命中）", ""]
    L.append("h10 变体对照（|Δ|≥2bp 子集）：")
    for imp, act, name in [("imp0", "actual10", "V0 基线(43v4nb,756单窗)"),
                           ("imp1", "actual10", "V1 +regime特征"),
                           ("imp2", "actual10", "V2 改进版(regime+三窗融合)"),
                           ("impliedfu10", "actual10", "融合(V2 XGB+NN)")]:
        L += _hit_block(df, imp, act, name)
    L.append("")
    L.append("h20 变体对照：")
    L += _hit_block(df, "imp20v0", "actual20", "V0 基线")
    L += _hit_block(df, "imp20v2", "actual20", "V2 改进版")
    L.append("")
    if "implied5" in df.columns:
        L.append("h5 / h15（V0 生产口径）：")
        L += _hit_block(df, "implied5", "actual5", "h5 V0")
        L += _hit_block(df, "implied15", "actual15", "h15 V0")
        L.append("")
    L.append("L1 信号策略（V2 h10，死区子集；只统计模型表态的期数）：")
    L += _strategy_block(df)
    L.append("")
    ff = OUT / "meta_flag_series.csv"
    if ff.exists():
        L.append("在线元规则·生产参数（K=126 c=0.55 mom=250，触发时下行→上行；"
                 "旗标来自51日频OOS）：")
        try:
            fl = pd.read_csv(ff, index_col=0, parse_dates=True)["flag"]
            for h, ik, ak in [(5, "implied5", "actual5"), (10, "imp0", "actual10"),
                              (15, "implied15", "actual15"), (20, "imp20v0", "actual20")]:
                if ik not in df.columns:
                    continue
                d = df.dropna(subset=[ik, ak]).copy()
                trig = fl.reindex(pd.to_datetime(d["asof"])).fillna(False).values
                move = (d[ak] - d["close"]) * 100
                dn = (move < 0).astype(int).values
                s = (move.abs() >= DEADZONE_BP).values
                pred = (d[ik] < d["close"]).astype(int).values
                pred2 = np.where(trig & (pred == 1), 0, pred)
                base = (pred == dn)[s]
                after = (pred2 == dn)[s]
                if s.sum():
                    L.append(f"  h{h}: base {base.mean()*100:.1f}% -> 规则后 "
                             f"{after.mean()*100:.1f}% (n={int(s.sum())}, "
                             f"网格触发率 {trig.mean()*100:.0f}%)")
        except Exception as exc:  # noqa: BLE001
            L.append(f"  (旗标读取失败: {exc})")
        L.append("")
    L.append("NN(单seed·月频)参考：")
    L += _hit_block(df, "impliednn10", "actual10", "NN")
    L.append("")
    L.append("说明：V0与生产口径一致；V1隔离特征贡献；V2为完整改进。")
    L.append("改进项：L0死区与基线对照 / L1顺势+置信分层 / L2动量与波动regime特征 / L3三窗概率融合。")
    return "\n".join(L)


def _panel_one(df, h, key, color, name, act_col):
    d = df.dropna(subset=[act_col, key]).copy()
    if not len(d):
        return "<p>无数据</p>"
    mae = (d[key] - d[act_col]).abs().mean() * 100
    corr = np.corrcoef(d[key], d[act_col])[0, 1]
    move = (d[act_col] - d["close"]) * 100
    s = move.abs() >= DEADZONE_BP
    hit = ((d[key] < d["close"]) == (move < 0))[s]
    hitr = hit.mean() * 100 if len(hit) else float("nan")
    W, Hh, T, B, L, R = 1060, 300, 30, 46, 56, 14
    ts = [pd.Timestamp(x) for x in d["asof"]]
    t0, t1 = ts[0], ts[-1]
    lo = min(d[key].min(), d[act_col].min(), d["close"].min()) - 0.03
    hi_ = max(d[key].max(), d[act_col].max(), d["close"].max()) + 0.03

    def X(t):
        return L + (t - t0).total_seconds() / max((t1 - t0).total_seconds(), 1) * (W - L - R)

    def Y(v):
        return T + (hi_ - v) / (hi_ - lo) * (Hh - T - B)

    s_ = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {Hh}" '
          f'style="width:100%;height:auto;background:#0B111C;border-radius:10px" '
          f'font-family="Microsoft YaHei" font-size="12">']
    for v in np.linspace(lo, hi_, 5):
        s_.append(f'<line x1="{L}" y1="{Y(v):.0f}" x2="{W - R}" y2="{Y(v):.0f}" '
                  f'stroke="#1B2438"/><text x="{L - 8}" y="{Y(v) + 4:.0f}" '
                  f'text-anchor="end" fill="#556074" font-family="Consolas">{v:.2f}</text>')
    for i in range(0, len(ts), max(1, len(ts) // 8)):
        s_.append(f'<text x="{X(ts[i]):.0f}" y="{Hh - 16}" text-anchor="middle" '
                  f'fill="#556074" font-family="Consolas">{ts[i].date()}</text>')
    pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(ts, d[act_col]))
    s_.append(f'<polyline points="{pts}" fill="none" stroke="#E8ECF4" stroke-width="2.2"/>')
    for t, v in zip(ts, d[act_col]):
        s_.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="3" fill="#E8ECF4">'
                  f'<title>{t.date()} 实际 {v:.3f}</title></circle>')
    pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(ts, d[key]))
    s_.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
              f'stroke-width="2" stroke-dasharray="7 5"/>')
    for t, v in zip(ts, d[key]):
        s_.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="2.8" fill="{color}">'
                 f'<title>{t.date()} {name} {v:.3f}</title></circle>')
    s_.append(f'<text x="{L}" y="16" fill="#fff" font-weight="bold">'
              f'{name}（虚线） vs 实际收益率（白实线）</text>')
    s_.append(f'<text x="{W - R}" y="16" text-anchor="end" fill="#8A94A8" '
              f'font-family="Consolas">MAE={mae:.1f}bp ≥2bp命中={hitr:.0f}% '
              f'n={int(s.sum())}</text>')
    s_.append("</svg>")
    return "".join(s_)


def make_html(df: pd.DataFrame, last: pd.Timestamp) -> None:
    plist = [
        _panel_one(df, 10, "imp0", "#8A94A8", "XGB·基线(43v4nb,756单窗)", "actual10"),
        _panel_one(df, 10, "imp2", "#D4A017", "XGB·改进版(+regime特征+三窗融合)", "actual10"),
        _panel_one(df, 10, "impliedfu10", "#3FB950", "融合(改进XGB+NN)", "actual10"),
        _panel_one(df, 10, "impliednn10", "#58A6FF", "NN(单seed·月频)", "actual10"),
        _panel_one(df, 20, "imp20v2", "#9467BD", "XGB h20·改进版", "actual20"),
    ]
    if "implied5" in df.columns:
        plist += [_panel_one(df, 5, "implied5", "#E8A87C", "XGB h5·基线", "actual5"),
                  _panel_one(df, 15, "implied15", "#8FB8DE", "XGB h15·基线", "actual15")]
    panels = "".join(f'<div class="card">{p}</div>' for p in plist)
    d = df.dropna(subset=["p2"])
    ts = [pd.Timestamp(x) for x in d["asof"]]
    t0, t1 = ts[0], ts[-1]
    W, Hh, T, B, L, R = 1060, 150, 14, 40, 56, 14
    X = lambda t: L + (t - t0).total_seconds() / max((t1 - t0).total_seconds(), 1) * (W - L - R)
    Y = lambda v: T + (1 - v) * (Hh - T - B)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {Hh}" '
         f'style="width:100%;height:auto;background:#0B111C;border-radius:10px" '
         f'font-family="Microsoft YaHei" font-size="12">']
    s.append(f'<line x1="{L}" y1="{Y(0.5):.0f}" x2="{W - R}" y2="{Y(0.5):.0f}" '
             f'stroke="#39435C" stroke-dasharray="4 4"/>'
             f'<text x="{L - 8}" y="{Y(0.5) + 4:.0f}" text-anchor="end" fill="#556074" '
             f'font-family="Consolas">0.5</text>')
    pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(ts, d["p2"]))
    s.append(f'<polyline points="{pts}" fill="none" stroke="#3FB950" stroke-width="1.6"/>')
    for t, v in zip(ts, d["p2"]):
        col = "#3FB950" if v >= 0.5 else "#E5534B"
        s.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="2.5" fill="{col}">'
                 f'<title>{t.date()} 改进版下行概率 {v:.2f}</title></circle>')
    s.append(f'<text x="{L}" y="12" fill="#fff" font-weight="bold">'
             f'h10 改进版下行概率（>0.5 看下行）</text></svg>')
    prob = "".join(s)

    summary = (OUT / "近两年回测对比_汇总.txt").read_text(encoding="utf-8")
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>近两年回测改进对比 · 基线 vs 改进版</title><style>
body{{font-family:'Microsoft YaHei';margin:24px;background:#0E1420;color:#D8DEE9}}
h1{{color:#fff;font-size:22px}} h1 b{{color:#D4A017}}
.card{{background:#161E2E;border:1px solid #24304A;border-radius:12px;padding:16px;
margin-bottom:16px}}
pre{{white-space:pre-wrap;font-family:Consolas,monospace;font-size:12.5px;color:#A8B4C8;
background:#0B111C;border:1px solid #24304A;border-radius:8px;padding:12px}}
.lg span{{margin-right:18px;font-size:12.5px}}
svg{{width:100%;height:auto}}
</style></head><body>
<h1>近两年回测改进对比 · <b>基线 vs 改进版（L0-L3方案落地）</b></h1>
<div class="card lg">
<span style="color:#8A94A8">╌ XGB基线</span>
<span style="color:#D4A017">╌ XGB改进版</span>
<span style="color:#3FB950">╌ 融合</span>
<span style="color:#58A6FF">╌ NN</span>
<span style="color:#9467BD">╌ h20改进</span>
<span style="color:#8A94A8">白实线=实际 · 悬停看数值 · 命中判定含2bp死区</span></div>
{panels}
<div class="card">{prob}</div>
<div class="card"><b style="color:#fff">汇总指标（含变体对照/分年度/朴素基线/L1策略过滤）</b>
<pre>{summary}</pre></div>
</body></html>"""
    (OUT / "近两年回测对比.html").write_text(html, encoding="utf-8")
    (OUT / f"近两年回测对比_{last.date():%Y-%m-%d}.html").write_text(html, encoding="utf-8")


def make_js(df: pd.DataFrame) -> None:
    """40/45 内嵌数据：xgb=V0生产口径曲线，xgb2=改进版留档，附对照摘要"""
    import json
    d = df.dropna(subset=["imp2", "actual10"]).copy()
    dn = d.dropna(subset=["impliedfu10"])
    payload = {
        "dates": d["asof"].tolist(),
        "close": [round(v, 3) for v in d["close"]],
        "actual": [round(v, 3) for v in d["actual10"]],
        "xgb": [round(v, 3) for v in d["imp0"]],
        "xgb2": [round(v, 3) for v in d["imp2"]],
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
