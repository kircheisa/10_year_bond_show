# -*- coding: utf-8 -*-
"""
51_震荡市自适应开关.py — 在线元规则的生产实现（修复震荡市方向偏误）

机制（全部因果，只用已兑现信息）：
  触发条件（同时满足）：
    1) 模型近 K=126 个"已兑现" h20 OOS 预测（发出日 s <= t-20，标签已到期）
       的方向命中率 < c=0.55 —— 模型近期系统性失准；
    2) 250 个交易日 10Y 收益率累计变动 < 0 —— 长期债券牛市（模型易惯性看下行）。
  动作：
    h10/h15/h20 —— 触发时把模型"看下行"信号翻转为"看上行"；
    h5        —— 触发时判下行需融合概率 >= 0.90（减弱版动作）。
  未触发时一切照旧。

日频 OOS 来源：21协议 walk-forward（756窗/63步/2018起）在 43v4nb 特征上
逐日产生的 h20 XGB 概率（缓存于 meta_h20_daily_oos.csv，特征未变则复用）。
参数为宽平台内固定值（K63-189×c0.52-0.58 均有效；经2020/2025两段制度切换期
验证），存在事后标定残余风险，详见 meta_flag_status.json 的 disclosure 字段。

输出：
  data_new/out/meta_h20_daily_oos.csv   日频 h20 OOS 概率（含命中标记）
  data_new/out/meta_flag_series.csv     逐日旗标序列（供46回测对照）
  data_new/out/meta_flag_status.json    当前 asof 的触发状态（供40生产链路）
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data_new"
OUT = DATA / "out"
SRC = BASE / "data_ori" / "2026_ori_data_new.xlsx"
SHEET_D = "滚动稳健标准化日频"
YCOL = "中国:国债到期收益率:10年"

FEATS_FILE = DATA / "43v4nb_features.csv"
LAB_FILE = DATA / "43v3_labels_bin_h20.csv"
OOS_CACHE = OUT / "meta_h20_daily_oos.csv"
FLAG_FILE = OUT / "meta_flag_series.csv"
STATUS_FILE = OUT / "meta_flag_status.json"

PARAMS = dict(max_depth=3, n_estimators=600, learning_rate=0.05,
              min_child_weight=8.0, reg_alpha=0.5, reg_lambda=2.0,
              subsample=0.8, colsample_bytree=0.8, tree_method="hist",
              random_state=42, eval_metric="logloss", n_jobs=4)
WIN, STEP, TEST_FROM, H = 756, 63, "2018-01-01", 20
K, C, MOM, META_H, H5_THR = 126, 0.55, 250, 20, 0.90


def load_y() -> pd.Series:
    raw = pd.read_excel(SRC, sheet_name=SHEET_D, header=None)
    hi = raw.index[raw[0] == "指标名称"][0]
    names = list(raw.iloc[hi, 1:])
    df = raw.iloc[hi + 1:].copy()
    df.columns = ["date"] + names
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index().apply(pd.to_numeric, errors="coerce")
    return df[YCOL].replace(0, np.nan).ffill(limit=5)


def build_daily_oos(asof: pd.Timestamp) -> pd.DataFrame:
    """21协议日频 OOS（含asof）；特征文件未变且缓存覆盖asof时直接复用。"""
    feats = pd.read_csv(FEATS_FILE, index_col=0, parse_dates=True)
    lab = pd.read_csv(LAB_FILE, index_col=0, parse_dates=True)
    df = feats.join(lab, how="inner")
    mt_file = OUT / "meta_oos_mtime.txt"
    if OOS_CACHE.exists() and mt_file.exists():
        try:
            cached_mtime = float(mt_file.read_text(encoding="utf-8").strip())
            mtime_same = abs(cached_mtime - FEATS_FILE.stat().st_mtime) < 1
            cache = pd.read_csv(OOS_CACHE, index_col=0, parse_dates=True)
            if mtime_same and cache.index.max() >= asof:
                print("  日频OOS缓存命中，覆盖至", cache.index.max().date())
                return cache
        except Exception:
            pass
    cols = list(feats.columns)
    dates = df.index
    t0 = dates.get_loc(dates[dates >= pd.Timestamp(TEST_FROM)][0])
    starts = list(range(t0, len(dates), STEP))
    if starts[-1] < dates.get_loc(asof):
        starts.append(dates.get_loc(asof))
    rows = []
    t0w = time.time()
    for fi, s in enumerate(starts):
        tr = df.iloc[max(0, s - WIN):s]
        tr = tr[tr["label"].notna() & tr["sample_weight"].notna()]
        if len(tr) < 300:
            continue
        m = xgb.XGBClassifier(**PARAMS)
        m.fit(tr[cols], tr["label"].astype(int), sample_weight=tr["sample_weight"])
        e = starts[fi + 1] if fi + 1 < len(starts) else len(dates)
        e = min(e, dates.get_loc(asof) + 1)
        te = df.iloc[s:e]
        if not len(te):
            continue
        p = m.predict_proba(te[cols])[:, 1]
        for d, pi, yt in zip(te.index, p, te["label"].values):
            rows.append({"date": d, "p": pi, "y_true": yt})
    oos = pd.DataFrame(rows).set_index("date").sort_index()
    oos.to_csv(OOS_CACHE)
    mt_file.write_text(str(FEATS_FILE.stat().st_mtime))
    print(f"  日频OOS重建完成：{len(oos)} 天，耗时 {time.time() - t0w:.0f}s")
    return oos


def flag_series(oos: pd.DataFrame, y: pd.Series) -> pd.Series:
    m = oos.reset_index().sort_values("date").reset_index(drop=True)
    m["y10"] = y.reindex(m["date"]).ffill().values
    m["mom"] = (m["y10"] - m["y10"].shift(MOM)) * 100
    hit = ((m["p"] >= 0.5).astype(int) == m["y_true"]).astype(float)
    hit = hit.where(m["y_true"].notna())          # 未兑现标签不计
    n = len(m)
    acc = np.full(n, np.nan)
    hv = hit.values
    for i in range(n):
        j = i - META_H                            # 只用已兑现预测（发出日<=i-20）
        if j >= K - 1:
            window = hv[j - K + 1:j + 1]
            if not np.isnan(window).any():
                acc[i] = window.mean()
    flag = (acc < C) & (m["mom"].values < 0) & ~np.isnan(acc)
    s = pd.Series(flag, index=m["date"])
    s.index.name = "date"
    return s


def main() -> None:
    feats = pd.read_csv(FEATS_FILE, index_col=0, parse_dates=True)
    asof = feats.index.max()
    print(f"[51] 震荡市自适应开关 | asof={asof.date()} | K={K} c={C} mom={MOM} meta_h={META_H}")
    oos = build_daily_oos(asof)
    y = load_y()
    fl = flag_series(oos, y)
    fl.to_frame("flag").to_csv(FLAG_FILE, encoding="utf-8")
    f_now = bool(fl.loc[asof]) if asof in fl.index else False
    m = oos.reset_index().sort_values("date").reset_index(drop=True)
    m["y10"] = y.reindex(m["date"]).ffill().values
    m["mom"] = (m["y10"] - m["y10"].shift(MOM)) * 100
    hit = ((m["p"] >= 0.5).astype(int) == m["y_true"]).astype(float)
    hv = hit.where(m["y_true"].notna()).values
    i = m.index[m["date"] == asof]
    acc_now = float("nan")
    if len(i):
        i = i[0]
        j = i - META_H
        if j >= K - 1:
            w = hv[j - K + 1:j + 1]
            acc_now = float(w.mean()) if not np.isnan(w).any() else float("nan")
    i_asof = m.index[m["date"] == asof]
    mom_tr = float(m["mom"].iloc[i_asof[0]]) if len(i_asof) else float("nan")
    status = {
        "asof": asof.date().isoformat(),
        "triggered": f_now,
        "acc_recent": round(acc_now, 4) if np.isfinite(acc_now) else None,
        "acc_threshold": C, "K": K, "mom_window": MOM, "meta_h": META_H,
        "mom250_bp": round(float(mom_tr), 2) if np.isfinite(mom_tr) else None,
        "h5_action_thr": H5_THR,
        "triggered_days_pct_2018_2026": round(float(fl.mean()) * 100, 1),
        "disclosure": ("触发判定仅使用已兑现预测(s<=t-20)与截至t日的收益率，无未来信息；"
                       "参数K/c/mom为宽平台内固定值(K63-189×c0.52-0.58均有效)，"
                       "经2020与2025两段制度切换期验证，存在事后标定残余风险；"
                       "旗标基于43v4nb特征的h20日频OOS（21协议）。"),
    }
    STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(f"  触发状态: {'已触发' if f_now else '未触发'} | 近{K}已兑现命中 "
          f"{'' if not np.isfinite(acc_now) else f'{acc_now:.3f}'} | 250日动量 "
          f"{'' if not np.isfinite(mom_tr) else f'{mom_tr:+.1f}bp'} | "
          f"2018以来触发天数占比 {fl.mean()*100:.1f}%")
    print(f"  状态落盘: {STATUS_FILE}")


if __name__ == "__main__":
    main()
