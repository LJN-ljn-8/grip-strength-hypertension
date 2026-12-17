# -*- coding: utf-8 -*-
"""
STEP 1: 下载 NHANES 2011-2012 (G) 与 2013-2014 (H) 数据并按个人编号 SEQN 纵向合并

运行环境 : Python 3.9, pandas, numpy (urllib 为标准库)
数据来源 : CDC/NCHS, National Health and Nutrition Examination Survey
           https://wwwn.cdc.gov/nchs/nhanes/
读取位置 : 本脚本会自动在 ../data/raw/ 下查找 XPT 文件，缺失则从 CDC 官网下载；
           合并结果写入 ../data/processed/nhanes_2011_2014_merged.csv
执行顺序 : 本脚本是第 1 步；后续 02_clean.py、03_model.py 会读取合并后的 CSV。
说明     : 本步只做“下载 + 选中字段 + 按 SEQN 合并”，不做任何编码重定义或排除，
           缺失值仍保留 NHANES 原始编码（7/9/77/99/777/999 等），留到第 2 步清洗。
"""

from pathlib import Path
import urllib.request
import sys

import pandas as pd

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parents[1]          # grip_hypertension/
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_CSV = PROC_DIR / "nhanes_2011_2014_merged.csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 数据下载配置 ----------
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{name}.XPT"

CYCLES = {
    "G": {"label": "2011-2012", "yr": 2011},
    "H": {"label": "2013-2014", "yr": 2013},
}

# 每个数据文件要用到的字段（G、H 两周期字段名一致）
KEEP_COLS = {
    "DEMO": ["SEQN", "SDDSRVYR", "RIDSTATR", "RIAGENDR", "RIDAGEYR",
             "RIDRETH1", "DMDEDUC2", "RIDEXPRG", "INDFMPIR",
             "WTMEC2YR", "SDMVPSU", "SDMVSTRA"],
    "BMX":  ["SEQN", "BMXBMI", "BMXWAIST"],
    "BPX":  ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4",
             "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"],
    "BPQ":  ["SEQN", "BPQ020", "BPQ040A", "BPQ050A"],
    "MGX":  ["SEQN", "MGDCGSZ"],
    "PAQ":  ["SEQN", "PAQ650", "PAQ655", "PAD660", "PAQ665", "PAQ670", "PAD675", "PAD680"],
    "SMQ":  ["SEQN", "SMQ020", "SMQ040"],
    "ALQ":  ["SEQN", "ALQ101", "ALQ110", "ALQ120Q", "ALQ120U", "ALQ130", "ALQ151"],
    "DIQ":  ["SEQN", "DIQ010"],
}

# 合并顺序：以 DEMO 为主表，其他文件左连接
MERGE_ORDER = ["DEMO", "BMX", "BPX", "BPQ", "MGX", "PAQ", "SMQ", "ALQ", "DIQ"]


def download_if_needed(name: str, yr: int) -> Path:
    """把单个 XPT 文件下载到 data/raw/（已存在则跳过）。"""
    path = RAW_DIR / f"{name}.XPT"
    if path.exists() and path.stat().st_size > 0:
        return path
    url = BASE_URL.format(yr=yr, name=name)
    print(f"[下载] {name}.XPT <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(path, "wb") as f:
        f.write(resp.read())
    return path


def load_cycle(suffix: str) -> pd.DataFrame:
    """读取一个周期内 9 个文件，各自取字段后按 SEQN 左连接。"""
    yr = CYCLES[suffix]["yr"]
    merged = None
    for block in MERGE_ORDER:
        name = f"{block}_{suffix}"
        path = download_if_needed(name, yr)
        df = pd.read_sas(path, format="xport")
        missing = [c for c in KEEP_COLS[block] if c not in df.columns]
        if missing:
            raise KeyError(f"{name} 缺少字段: {missing}")
        df = df[KEEP_COLS[block]].copy()

        # 每个文件里 SEQN 必须唯一
        if df["SEQN"].duplicated().any():
            raise ValueError(f"{name} 中 SEQN 有重复")

        if merged is None:
            merged = df
        else:
            # 检查非主表编号是否都能在主表里找到
            extra = set(df["SEQN"]) - set(merged["SEQN"])
            if extra:
                print(f"[提示] {name} 有 {len(extra)} 个 SEQN 不在 DEMO 中，左连接时丢弃")
            merged = merged.merge(df, on="SEQN", how="left", validate="one_to_one")

    merged.insert(1, "cycle", CYCLES[suffix]["label"])
    return merged


def main() -> None:
    frames = [load_cycle(s) for s in ("G", "H")]
    all_df = pd.concat(frames, ignore_index=True, sort=False)

    # 检查：合并后行数 = 两周期 DEMO 行数之和，SEQN 唯一
    assert len(all_df) == sum(len(f) for f in frames)
    assert not all_df["SEQN"].duplicated().any()

    all_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # ---------- 控制台核对报告 ----------
    print("\n===== STEP 1 合并结果 =====")
    print(f"输出文件: {OUT_CSV}")
    print(f"总行数(参与者) x 列数: {all_df.shape[0]} x {all_df.shape[1]}")
    print("各周期人数:")
    print(all_df["cycle"].value_counts().sort_index().to_string())
    print("\n关键字段缺失数(原始, 未把 7/9 等编码转缺失):")
    key = ["RIDAGEYR", "RIAGENDR", "MGDCGSZ", "BPXSY1", "BPXDI1", "BPQ050A",
           "BMXBMI", "DMDEDUC2", "SMQ020", "ALQ101", "PAQ650", "DIQ010"]
    print(all_df[key].isna().sum().to_string())

    # 初步核对（仅参考，第 2 步会正式清洗）
    adults = all_df[all_df["RIDAGEYR"] >= 20]
    print(f"\n20 岁及以上: {len(adults)} 人")
    print(f"其中握力(MGDCGSZ)有效: {adults['MGDCGSZ'].notna().sum()} 人")
    bp_any = adults[[f"BPXSY{i}" for i in range(1, 5)]].notna().any(axis=1)
    print(f"其中至少一次收缩压读数: {bp_any.sum()} 人")
    print("\n握力(kg, 原始未清洗)描述:")
    print(adults["MGDCGSZ"].describe().round(2).to_string())
    print("\n完成。下一步(第 2 步): 对 7/9/77/99 等缺失编码统一处理、构造高血压结局、筛选样本。")


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    main()
