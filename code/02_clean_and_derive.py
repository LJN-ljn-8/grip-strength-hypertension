# -*- coding: utf-8 -*-
"""
STEP 2: 清洗 NHANES 2011-2014 数据、构造派生变量、筛选分析样本

读取 : ../data/processed/nhanes_2011_2014_merged.csv  (STEP 1 产出)
输出 :
  ../data/processed/nhanes_2011_2014_clean.csv     全部 19,931 人 + 派生变量 + 清洗后原始变量
  ../data/processed/nhanes_2011_2014_analytic.csv  最终纳入主分析的样本（未加权，完整病例）
  ../outputs/tables/sample_flow.csv / .md          样本筛选流程（论文流程图的数据来源）
  ../outputs/tables/step2_summary.md               清洗与核对摘要

主要规则:
  1) NHANES 特殊码(7/9/77/99/777/999/7777/9999)统一转缺失
  2) 平均血压 = 可用读数的平均值；高血压 = 平均 SBP>=130 或 平均 DBP>=80 或 正在服降压药
     （另存 htn140 = >=140/90 或服药，供敏感性分析）
  3) 分类变量编码（参照组）:
       吸烟 smoking : 0 从不(参照) / 1 曾经 / 2 现在
       饮酒 drinking: 0 从不或极少(终生<12杯, 参照) / 1 曾经 / 2 过去一年饮酒(>=12杯)
       体力活动 meet_pa: 0 未达标(<150 min/周, 参照) / 1 达标(>=150 min/周 休闲 MVPA)
       糖尿病 diabetes: 0 否(参照) / 1 是
  4) 排除顺序: <20岁 -> 怀孕或妊娠不确定 -> 握力缺失 -> 血压缺失 -> 结局无法定义 -> 协变量缺失
运行环境 : Python 3.9, pandas, numpy
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

IN_CSV = PROC / "nhanes_2011_2014_merged.csv"
OUT_CLEAN = PROC / "nhanes_2011_2014_clean.csv"
OUT_ANALYTIC = PROC / "nhanes_2011_2014_analytic.csv"
FLOW_CSV = TABLES / "sample_flow.csv"
FLOW_MD = TABLES / "sample_flow.md"
SUMMARY_MD = TABLES / "step2_summary.md"

# NHANES 特殊码: 7=拒答, 9=不知道, 77/99 天数, 777/999 次数, 7777/9999 分钟数
SPECIAL_CODES = {
    "BPQ020": [7, 9],
    "BPQ040A": [7, 9],
    "BPQ050A": [7, 9],
    "SMQ020": [7, 9],
    "SMQ040": [7, 9],
    "ALQ101": [7, 9],
    "ALQ110": [7, 9],
    "ALQ151": [7, 9],
    "DIQ010": [7, 9],
    "DMDEDUC2": [7, 9],
    "PAQ650": [7, 9],
    "PAQ665": [7, 9],
    "PAQ655": [77, 99],
    "PAQ670": [77, 99],
    "PAD660": [7777, 9999],
    "PAD675": [7777, 9999],
    "PAD680": [7777, 9999],
    "ALQ120Q": [777, 999],
    "ALQ130": [777, 999],
}


def replace_special_codes(df: pd.DataFrame) -> dict:
    """把特殊码改成缺失，返回每个变量被替换的个数。"""
    replaced = {}
    for col, codes in SPECIAL_CODES.items():
        mask = df[col].isin(codes)
        replaced[col] = int(mask.sum())
        df.loc[mask, col] = np.nan
    return replaced


def main() -> None:
    df = pd.read_csv(IN_CSV)
    n_total = len(df)

    # ---------------- 1. 特殊码转缺失 ----------------
    replaced = replace_special_codes(df)

    # ---------------- 2. 血压 ----------------
    sbp_cols = [f"BPXSY{i}" for i in range(1, 5)]
    dbp_cols = [f"BPXDI{i}" for i in range(1, 5)]
    # 舒张压存储时 0 变成了 5.4e-79 这类极小浮点数，四舍五入回 0
    for c in dbp_cols:
        df.loc[df[c].abs() < 0.01, c] = 0.0
    df["n_bp_readings"] = df[sbp_cols].notna().sum(axis=1) + df[dbp_cols].notna().sum(axis=1)
    df["n_bp_readings"] = (df[sbp_cols].notna().sum(axis=1)).astype(int)
    df["sbp_mean"] = df[sbp_cols].mean(axis=1, skipna=True)
    df["dbp_mean"] = df[dbp_cols].mean(axis=1, skipna=True)
    bp_valid = df["sbp_mean"].notna() & df["dbp_mean"].notna()

    # 是否正在服降压药（依据问卷跳转逻辑）
    on_med = pd.Series(np.nan, index=df.index)
    on_med[df["BPQ020"] == 2] = 0.0                      # 没被诊断高血压 -> 未服药
    on_med[(df["BPQ020"] == 1) & (df["BPQ040A"] == 2)] = 0.0  # 被诊断但医生没说吃药
    m_asked = (df["BPQ020"] == 1) & (df["BPQ040A"] == 1)      # 被问及“现在是否服药”
    on_med[m_asked & (df["BPQ050A"] == 1)] = 1.0
    on_med[m_asked & (df["BPQ050A"] == 2)] = 0.0
    df["on_med"] = on_med

    # 高血压定义: 平均 SBP>=130 或 平均 DBP>=80 或 服降压药
    high130 = (df["sbp_mean"] >= 130) | (df["dbp_mean"] >= 80)
    high140 = (df["sbp_mean"] >= 140) | (df["dbp_mean"] >= 90)

    def make_htn(high_mask: pd.Series) -> pd.Series:
        out = pd.Series(np.nan, index=df.index)
        out[bp_valid & (high_mask | (on_med == 1))] = 1.0
        out[bp_valid & (~high_mask) & (on_med == 0)] = 0.0
        return out

    df["htn"] = make_htn(high130)
    df["htn140"] = make_htn(high140)

    # ---------------- 3. 分类协变量 ----------------
    # 吸烟: 0 从不 / 1 曾经 / 2 现在
    smoking = pd.Series(np.nan, index=df.index)
    smoking[df["SMQ020"] == 2] = 0.0
    smoking[(df["SMQ020"] == 1) & (df["SMQ040"] == 3)] = 1.0
    smoking[(df["SMQ020"] == 1) & df["SMQ040"].isin([1, 2])] = 2.0
    df["smoking"] = smoking

    # 饮酒: 0 从不或极少(终生<12杯) / 1 曾经 / 2 过去一年饮酒(>=12杯/年)
    drinking = pd.Series(np.nan, index=df.index)
    drinking[df["ALQ101"] == 1] = 2.0
    drinking[(df["ALQ101"] == 2) & (df["ALQ110"] == 1)] = 1.0
    drinking[(df["ALQ101"] == 2) & (df["ALQ110"] == 2)] = 0.0
    df["drinking"] = drinking

    # 休闲时间中高强度体力活动（分钟/周）= 高强度天数×分钟/天 + 中等强度天数×分钟/天
    vig = pd.Series(np.nan, index=df.index)
    vig[df["PAQ650"] == 2] = 0.0
    ok_v = (df["PAQ650"] == 1) & df["PAQ655"].notna() & df["PAD660"].notna()
    vig[ok_v] = df.loc[ok_v, "PAQ655"] * df.loc[ok_v, "PAD660"]

    mod = pd.Series(np.nan, index=df.index)
    mod[df["PAQ665"] == 2] = 0.0
    ok_m = (df["PAQ665"] == 1) & df["PAQ670"].notna() & df["PAD675"].notna()
    mod[ok_m] = df.loc[ok_m, "PAQ670"] * df.loc[ok_m, "PAD675"]

    df["vig_min_wk"] = vig
    df["mod_min_wk"] = mod
    df["mvpa_min_wk"] = vig + mod                      # 任一缺失则缺失
    df["meet_pa"] = np.where(df["mvpa_min_wk"].notna(),
                             (df["mvpa_min_wk"] >= 150).astype(float), np.nan)
    df["sedentary_min_day"] = df["PAD680"]

    # 糖尿病: 1 是 / 0 否(含“临界”)
    df["diabetes"] = np.where(df["DIQ010"] == 1, 1.0,
                              np.where(df["DIQ010"].isin([2, 3]), 0.0, np.nan))

    # 统一命名的分析变量
    df["age"] = df["RIDAGEYR"]
    df["sex"] = df["RIAGENDR"]          # 1 男, 2 女
    df["race"] = df["RIDRETH1"]         # 1 墨西哥裔; 2 其他西裔; 3 非西裔白人; 4 非西裔黑人; 5 其他
    df["edu"] = df["DMDEDUC2"]          # 1 <9年级 ... 5 大学及以上
    df["bmi"] = df["BMXBMI"]
    df["waist"] = df["BMXWAIST"]
    df["pir"] = df["INDFMPIR"]
    df["grip"] = df["MGDCGSZ"]
    df["wt_mec"] = df["WTMEC2YR"]
    df["psu"] = df["SDMVPSU"]
    df["strata"] = df["SDMVSTRA"]

    # ---------------- 4. 样本筛选 ----------------
    flow = [{"步骤": 0, "排除标准": "合并数据集全部参与者", "排除人数": 0, "剩余人数": n_total}]
    keep = pd.Series(True, index=df.index)

    def exclude(mask: pd.Series, step_no: int, rule: str) -> None:
        nonlocal keep
        n_excl = int((keep & mask).sum())
        keep = keep & ~mask
        flow.append({"步骤": step_no, "排除标准": rule, "排除人数": n_excl,
                     "剩余人数": int(keep.sum())})

    exclude(df["age"] < 20, 1, "年龄 < 20 岁")
    exclude(df["RIDEXPRG"].isin([1, 3]), 2, "怀孕或妊娠状态无法确定")
    exclude(df["grip"].isna(), 3, "握力（MGDCGSZ）缺失")
    exclude(~bp_valid, 4, "血压缺失（无法计算平均 SBP 或 DBP）")
    exclude(df["htn"].isna(), 5, "高血压结局无法定义")

    covars = ["edu", "bmi", "smoking", "drinking", "meet_pa", "diabetes"]
    cov_missing_masks = {c: df[c].isna() for c in covars}
    cov_any = np.logical_or.reduce([cov_missing_masks[c].values for c in covars])
    exclude(pd.Series(cov_any, index=df.index), 6, "协变量缺失（教育/吸烟/饮酒/体力活动/糖尿病/BMI 任一项）")

    # 每个协变量在“第 6 步之前”的缺失人数（用于说明）
    before6 = pd.Series(True, index=df.index)
    before6 &= df["age"] >= 20
    before6 &= ~df["RIDEXPRG"].isin([1, 3])
    before6 &= df["grip"].notna() & bp_valid & df["htn"].notna()
    cov_missing_detail = {c: int((before6 & df[c].isna()).sum()) for c in covars}

    analytic = df.loc[keep].copy()

    # 握力四分位（在最终分析样本上切分，Q1 最低）
    analytic["grip_q"] = pd.qcut(analytic["grip"], q=4, labels=[1, 2, 3, 4]).astype(int)
    cut = pd.qcut(analytic["grip"], q=4, retbins=True)[1]
    df["grip_q"] = np.nan
    df.loc[analytic.index, "grip_q"] = analytic["grip_q"]

    # ---------------- 5. 保存 ----------------
    clean_cols = [
        "SEQN", "cycle", "RIDSTATR", "age", "sex", "race", "edu", "RIDEXPRG",
        "bmi", "waist", "pir", "sbp_mean", "dbp_mean", "n_bp_readings",
        "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4",
        "grip", "on_med", "htn", "htn140", "BPQ020", "BPQ040A", "BPQ050A",
        "smoking", "SMQ020", "SMQ040",
        "drinking", "ALQ101", "ALQ110",
        "vig_min_wk", "mod_min_wk", "mvpa_min_wk", "meet_pa", "sedentary_min_day",
        "PAQ650", "PAQ655", "PAD660", "PAQ665", "PAQ670", "PAD675", "PAD680",
        "diabetes", "DIQ010",
        "wt_mec", "psu", "strata", "grip_q",
    ]
    df[clean_cols].to_csv(OUT_CLEAN, index=False, encoding="utf-8-sig")

    an_cols = ["SEQN", "cycle", "age", "sex", "race", "edu", "bmi", "waist", "pir",
               "grip", "grip_q", "sbp_mean", "dbp_mean", "n_bp_readings", "on_med",
               "htn", "htn140", "smoking", "drinking", "mvpa_min_wk", "meet_pa",
               "sedentary_min_day", "diabetes", "wt_mec", "psu", "strata"]
    analytic[an_cols].to_csv(OUT_ANALYTIC, index=False, encoding="utf-8-sig")

    flow_df = pd.DataFrame(flow)
    flow_df.to_csv(FLOW_CSV, index=False, encoding="utf-8-sig")

    # 流程图用 Markdown 表
    lines = ["# 样本筛选流程", "",
             "| 步骤 | 排除标准 | 排除人数 | 剩余人数 |",
             "|---|---|---:|---:|"]
    for _, r in flow_df.iterrows():
        lines.append(f"| {int(r['步骤'])} | {r['排除标准']} | {int(r['排除人数'])} | {int(r['剩余人数'])} |")
    FLOW_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 摘要报告
    an = analytic
    desc = [
        f"# STEP 2 清洗与派生变量摘要",
        "",
        f"- 输入: `{IN_CSV.name}` ({n_total} 行)",
        f"- 输出分析样本: `{OUT_ANALYTIC.name}` ({len(an)} 行 × {len(an_cols)} 列)",
        "",
        "## 1. 特殊码转缺失（人数）",
        "",
    ]
    for k, v in replaced.items():
        desc.append(f"- {k}: {v}")
    desc += [
        "",
        "## 2. 样本筛选流程",
        "",
        "| 步骤 | 排除标准 | 排除人数 | 剩余人数 |",
        "|---|---|---:|---:|",
    ]
    for _, r in flow_df.iterrows():
        desc.append(f"| {int(r['步骤'])} | {r['排除标准']} | {int(r['排除人数'])} | {int(r['剩余人数'])} |")
    desc += [
        "",
        "第 6 步之前，各协变量缺失人数（可重叠）: " + ", ".join(f"{k}={v}" for k, v in cov_missing_detail.items()),
        "",
        "## 3. 最终分析样本概况",
        "",
        f"- 样本量 n = {len(an)}；周期分布: " + ", ".join(f"{k}: {v}" for k, v in an["cycle"].value_counts().sort_index().items()),
        f"- 年龄 (岁): {an.age.mean():.1f} ± {an.age.std():.1f}，范围 {an.age.min():.0f}–{an.age.max():.0f}",
        f"- 男性占比: {(an.sex == 1).mean() * 100:.1f}%",
        f"- 高血压患病数: {int(an.htn.sum())} ({an.htn.mean() * 100:.1f}%)",
        f"- 高血压(140/90 定义)患病数: {int(an.htn140.sum())} ({an.htn140.mean() * 100:.1f}%)",
        f"- 服降压药人数: {int((an.on_med == 1).sum())}",
        f"- 握力 (kg): {an.grip.mean():.1f} ± {an.grip.std():.1f}；四分位切点: "
        + ", ".join(f"{x:.1f}" for x in cut),
        f"- 握力四分位人数: " + ", ".join(f"Q{i}: {int((an.grip_q == i).sum())}" for i in [1, 2, 3, 4]),
        f"- 休闲 MVPA 中位数 (分钟/周): {an.mvpa_min_wk.median():.1f}；达标 (>=150) 占比: {an.meet_pa.mean() * 100:.1f}%",
        f"- 吸烟分布 (0从不/1曾经/2现在): " + ", ".join(f"{i}: {int((an.smoking == i).sum())}" for i in [0, 1, 2]),
        f"- 饮酒分布 (0从不或极少/1曾经/2过去一年): " + ", ".join(f"{i}: {int((an.drinking == i).sum())}" for i in [0, 1, 2]),
        f"- 糖尿病 (1是): {int((an.diabetes == 1).sum())} ({an.diabetes.mean() * 100:.1f}%)",
        "",
        "## 4. 分析样本按高血压状态的主要指标（核对用）",
        "",
        "| 指标 | 非高血压 | 高血压 |",
        "|---|---:|---:|",
        f"| n | {int((an.htn == 0).sum())} | {int((an.htn == 1).sum())} |",
        f"| 年龄 (岁) | {an.loc[an.htn == 0, 'age'].mean():.1f} | {an.loc[an.htn == 1, 'age'].mean():.1f} |",
        f"| 男性 (%) | {(an.loc[an.htn == 0, 'sex'] == 1).mean() * 100:.1f} | {(an.loc[an.htn == 1, 'sex'] == 1).mean() * 100:.1f} |",
        f"| BMI (kg/m²) | {an.loc[an.htn == 0, 'bmi'].mean():.1f} | {an.loc[an.htn == 1, 'bmi'].mean():.1f} |",
        f"| 握力 (kg) | {an.loc[an.htn == 0, 'grip'].mean():.1f} | {an.loc[an.htn == 1, 'grip'].mean():.1f} |",
        f"| 收缩压 (mmHg) | {an.loc[an.htn == 0, 'sbp_mean'].mean():.1f} | {an.loc[an.htn == 1, 'sbp_mean'].mean():.1f} |",
        f"| 舒张压 (mmHg) | {an.loc[an.htn == 0, 'dbp_mean'].mean():.1f} | {an.loc[an.htn == 1, 'dbp_mean'].mean():.1f} |",
    ]
    SUMMARY_MD.write_text("\n".join(desc) + "\n", encoding="utf-8")

    # ---------------- 6. 控制台输出 ----------------
    print("===== STEP 2 完成 =====")
    print(f"清洗全表: {OUT_CLEAN}  ({df.shape[0]} x {len(clean_cols)})")
    print(f"分析样本: {OUT_ANALYTIC}  ({analytic.shape[0]} x {len(an_cols)})")
    print("\n样本筛选流程:")
    print(flow_df.to_string(index=False))
    print("\n第6步前各协变量缺失(可重叠):", cov_missing_detail)
    print("\n特殊码替换人数:", {k: v for k, v in replaced.items() if v > 0})
    print("\n最终分析样本:")
    print(f"  n={len(an)}, 高血压={int(an.htn.sum())} ({an.htn.mean()*100:.1f}%), "
          f"男={int((an.sex==1).sum())}, 年龄={an.age.mean():.1f}±{an.age.std():.1f}")
    print(f"  握力: {an.grip.mean():.1f}±{an.grip.std():.1f}, 四分位切点={np.round(cut,1)}")
    print(f"  高血压按性别: " + str(an.groupby('sex')['htn'].agg(['count','sum','mean']).round(3).to_dict('index')))
    print(f"  高血压按周期: " + str(an.groupby('cycle')['htn'].agg(['count','sum','mean']).round(3).to_dict('index')))


if __name__ == "__main__":
    import sys
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    main()
