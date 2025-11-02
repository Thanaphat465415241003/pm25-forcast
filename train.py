# train_pm25_lstm_nodownload.py
# -*- coding: utf-8 -*-
"""
เทรน LSTM พยากรณ์ PM2.5 (หลายจังหวัดรวมกัน)
- อ่าน CSV ที่เวลาอยู่ใน "เวลาไทย" (naive)
- แปลงให้เป็น tz-aware: Asia/Bangkok -> convert เป็น UTC เพื่อรวม/รีซอมเพิลเก็บกลาง
- คำนวณฟีเจอร์เวลา (hour/dow/month + sine/cosine) บน "เวลาไทย" เสมอ
- รองรับ split แบบอัตราส่วนต่อจังหวัด หรือกำหนด global date boundary (ตีความ boundary เป็นเวลาไทย แล้วแปลงเป็น UTC)
"""

import os
import glob
import math
import json
import datetime as dt
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding, Concatenate, Flatten, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# ------------------------------
# 0) Config (NO-DOWNLOAD)
# ------------------------------
@dataclass
class Config:
    # ช่วงวันที่ใช้งานข้อมูล (ตีความเป็น "วันไทย" แล้วจึง convert เป็น UTC เพื่อกรอง)
    date_start: str = "2024-01-01"
    date_end: str = dt.date.today().isoformat()

    # โฟลเดอร์ข้อมูล/เอาต์พุต
    data_dirs: Tuple[str, ...] = (
        "./pm25_csv_id10",
        "./pm25_csv_id40",
        "./pm25_csv_id50",
        "./pm25_csv_id90",
    )
    outputs_dir: str = "./outputs"

    # คอลัมน์ที่คาดหวัง
    province_col_candidates: Tuple[str, ...] = ("จังหวัด", "province", "prov", "Province")
    ts_col_candidates: Tuple[str, ...] = ("เวลา", "timestamp", "Datetime", "date", "Date")
    pm25_hourly_candidates: Tuple[str, ...] = ("PM2.5", "pm25", "PM25")
    pm25_avg24h_candidates: Tuple[str, ...] = (
        "PM2.5 เฉลี่ย24ชั่วโมงต่อเนื่อง",
        "PM2.5_24h",
        "pm25_24h",
        "pm25_avg24h",
    )

    # Sequence/forecast settings
    window: int = 72
    horizons: Tuple[int, ...] = (1, 6, 12, 24, 48, 72)

    # การแบ่งข้อมูล
    split_mode: str = "per_province_ratio"  # "per_province_ratio" หรือ "global_dates"
    ratio_train: float = 0.70               # ใช้เมื่อ split_mode = per_province_ratio
    ratio_valid: float = 0.15               # ที่เหลือเป็น test
    purge_hours: int = 72 + 72              # กัน leakage รอบขอบเขต (window + max(horizons))

    # ใช้ก็ต่อเมื่อ split_mode = "global_dates"
    # boundary เหล่านี้ตีความเป็น "เวลาไทย" ก่อน แล้วจึง convert เป็น UTC ภายในโค้ด
    train_end: str = "2024-12-31 23:00:00"
    valid_end: str = "2025-08-09 23:00:00"

    # โมเดล
    batch_size: int = 256
    epochs: int = 100
    lstm_units: int = 128
    emb_dim: int = 8
    dense_units: int = 64
    dropout: float = 0.2
    learning_rate: float = 1e-3


CFG = Config()
os.makedirs(CFG.outputs_dir, exist_ok=True)
print("CONFIG:", CFG)


# ------------------------------
# Helpers
# ------------------------------
def detect_col(cols: List[str], candidates: Tuple[str, ...]) -> str:
    norm = lambda s: s.strip().lower()
    cols_norm = {norm(c): c for c in cols}
    for cand in candidates:
        if norm(cand) in cols_norm:
            return cols_norm[norm(cand)]
    for c in cols:
        if any(norm(cand) in norm(c) for cand in candidates):
            return c
    raise ValueError(f"Cannot detect column among {candidates} in {cols}")


def local_date_range_to_utc_bounds(date_start: str, date_end: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """ตีความ date_start/date_end เป็น 'วันไทย' แล้วแปลงเป็นขอบเขต UTC สำหรับกรองข้อมูล"""
    d0_local = pd.to_datetime(date_start).tz_localize("Asia/Bangkok")
    d1_local = (pd.to_datetime(date_end).tz_localize("Asia/Bangkok")
                + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    return d0_local.tz_convert("UTC"), d1_local.tz_convert("UTC")


# ------------------------------
# 1) Load & unify data
# ------------------------------
def load_all_csv(data_dirs: Tuple[str, ...]) -> pd.DataFrame:
    all_files = []
    for d in data_dirs:
        all_files.extend(sorted(glob.glob(os.path.join(d, "*.csv"))))

    if not all_files:
        raise SystemExit(f"ไม่พบไฟล์ CSV ใน {data_dirs}")

    frames = []
    for fp in tqdm(all_files, desc="อ่านไฟล์ CSV"):
        df = pd.read_csv(fp, encoding="utf-8-sig")

        prov_col = detect_col(df.columns.tolist(), CFG.province_col_candidates)
        ts_col   = detect_col(df.columns.tolist(), CFG.ts_col_candidates)
        pm_col_h = detect_col(df.columns.tolist(), CFG.pm25_hourly_candidates)
        try:
            pm_col_24 = detect_col(df.columns.tolist(), CFG.pm25_avg24h_candidates)
        except Exception:
            pm_col_24 = None

        ren = {prov_col: "province", ts_col: "timestamp", pm_col_h: "pm25_hourly"}
        if pm_col_24 is not None:
            ren[pm_col_24] = "pm25_avg24h"

        df = df.rename(columns=ren)

        # 1) parse เป็น naive datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])

        # 2) localize เป็นเวลาไทย (CSV เป็นเวลาไทย) แล้ว convert เป็น UTC (tz-aware)
        df["timestamp"] = (
            df["timestamp"]
            .dt.tz_localize("Asia/Bangkok", nonexistent="shift_forward", ambiguous="NaT")
            .dt.tz_convert("UTC")
        )
        df = df.dropna(subset=["timestamp"])

        frames.append(df)

    raw = pd.concat(frames, ignore_index=True)
    raw = raw.dropna(subset=["timestamp"])
    raw = raw.sort_values(["province", "timestamp"]).reset_index(drop=True)

    # กรองช่วงวันที่ (ตีความวันไทย → แปลงเป็น UTC → นำไปกรองคอลัมน์ timestamp ซึ่งเป็น UTC)
    d0_utc, d1_utc = local_date_range_to_utc_bounds(CFG.date_start, CFG.date_end)
    raw = raw[(raw["timestamp"] >= d0_utc) & (raw["timestamp"] <= d1_utc)].reset_index(drop=True)
    return raw


# ------------------------------
# 2) Clean & build features
# ------------------------------
def apply_time_splits(raw2: pd.DataFrame) -> pd.DataFrame:
    if CFG.split_mode == "global_dates":
        # boundary ที่กำหนดใน config ตีความเป็น "เวลาไทย" แล้ว convert เป็น UTC เพื่อเทียบกับคอลัมน์ timestamp (UTC)
        train_end = pd.to_datetime(CFG.train_end).tz_localize("Asia/Bangkok").tz_convert("UTC")
        valid_end = pd.to_datetime(CFG.valid_end).tz_localize("Asia/Bangkok").tz_convert("UTC")

        raw2["split"] = np.where(
            raw2["timestamp"] <= train_end, "train",
            np.where(raw2["timestamp"] <= valid_end, "valid", "test")
        )

        if CFG.purge_hours > 0:
            gap = pd.Timedelta(hours=CFG.purge_hours)
            mask = (
                ((raw2["timestamp"] > train_end - gap) & (raw2["timestamp"] <= train_end + gap)) |
                ((raw2["timestamp"] > valid_end - gap) & (raw2["timestamp"] <= valid_end + gap))
            )
            raw2.loc[mask, "split"] = "drop"
            raw2 = raw2[raw2["split"] != "drop"].reset_index(drop=True)
        return raw2

    # ----- per_province_ratio -----
    parts = []
    for prov, g in raw2.groupby("province"):
        g = g.sort_values("timestamp").copy()
        t0, tN = g["timestamp"].iloc[0], g["timestamp"].iloc[-1]
        dur = (tN - t0)

        t1 = t0 + pd.to_timedelta(CFG.ratio_train * dur)
        t2 = t0 + pd.to_timedelta((CFG.ratio_train + CFG.ratio_valid) * dur)

        g["split"] = np.select(
            [
                g["timestamp"] <= t1,
                (g["timestamp"] > t1) & (g["timestamp"] <= t2),
                g["timestamp"] > t2
            ],
            ["train", "valid", "test"],
            default="train"
        )

        if CFG.purge_hours > 0:
            gap = pd.Timedelta(hours=CFG.purge_hours)
            mask = (
                ((g["timestamp"] > t1 - gap) & (g["timestamp"] <= t1 + gap)) |
                ((g["timestamp"] > t2 - gap) & (g["timestamp"] <= t2 + gap))
            )
            g.loc[mask, "split"] = "drop"

        parts.append(g)

    raw2 = pd.concat(parts, ignore_index=True)
    raw2 = raw2[raw2["split"] != "drop"].reset_index(drop=True)
    return raw2


def build_feature_table(raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    all_provs = sorted(raw["province"].dropna().unique().tolist())
    print(f"พบจังหวัด: {len(all_provs)}")

    # ทำให้เป็นรายชั่วโมงต่อเนื่อง per province (บนแกนเวลา UTC)
    fixed = []
    for prov in tqdm(all_provs, desc="Reindex hourly per province"):
        g = raw[raw.province == prov].copy()
        g = g.dropna(subset=["timestamp"]).sort_values("timestamp")

        agg_cols = ["pm25_hourly"]
        if "pm25_avg24h" in g.columns:
            agg_cols.append("pm25_avg24h")

        g = g.set_index("timestamp")
        g = g[agg_cols].resample("H").mean()  # resample รายชั่วโมง (UTC)
        g["province"] = prov
        g = g.reset_index()
        fixed.append(g)

    raw2 = pd.concat(fixed, ignore_index=True)

    # Interpolate ช่องว่างสั้น ๆ
    raw2["pm25_hourly"] = raw2.groupby("province", group_keys=False)["pm25_hourly"].apply(
        lambda s: s.interpolate(limit=3)
    )

    # 24h rolling avg
    if "pm25_avg24h" not in raw2.columns:
        raw2["pm25_avg24h"] = raw2.groupby("province")["pm25_hourly"].transform(
            lambda s: s.rolling(24, min_periods=1).mean()
        )
    else:
        raw2["pm25_avg24h"] = raw2.groupby("province", group_keys=False)["pm25_avg24h"].apply(
            lambda s: s.interpolate(limit=3)
        )

    raw2 = raw2.dropna(subset=["pm25_hourly"]).reset_index(drop=True)

    # ===== ฟีเจอร์เวลา: คำนวณใน "เวลาไทย" =====
    ts_bkk = raw2["timestamp"].dt.tz_convert("Asia/Bangkok")
    raw2["hour"]  = ts_bkk.dt.hour
    raw2["dow"]   = ts_bkk.dt.dayofweek
    raw2["month"] = ts_bkk.dt.month

    raw2["hour_sin"] = np.sin(2*np.pi*raw2["hour"]/24)
    raw2["hour_cos"] = np.cos(2*np.pi*raw2["hour"]/24)
    raw2["dow_sin"]  = np.sin(2*np.pi*raw2["dow"]/7)
    raw2["dow_cos"]  = np.cos(2*np.pi*raw2["dow"]/7)
    raw2["mon_sin"]  = np.sin(2*np.pi*raw2["month"]/12)
    raw2["mon_cos"]  = np.cos(2*np.pi*raw2["month"]/12)

    feat_cols = [
        "pm25_hourly", "pm25_avg24h",
        "hour_sin","hour_cos","dow_sin","dow_cos","mon_sin","mon_cos"
    ]

    # Split
    raw2 = apply_time_splits(raw2)
    print(raw2["split"].value_counts())
    print(raw2.groupby(["province", "split"]).size().unstack(fill_value=0).head())

    # Province encoding
    le = LabelEncoder()
    raw2["province_id"] = le.fit_transform(raw2["province"])

    # เก็บ mapping จังหวัด (id -> ชื่อ)
    prov_classes = le.classes_.tolist()
    with open(os.path.join(CFG.outputs_dir, "province_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({int(i): p for i, p in enumerate(prov_classes)}, f, ensure_ascii=False, indent=2)

    return raw2, feat_cols, prov_classes


# ------------------------------
# 3) Build sequences & targets
# ------------------------------
def build_sequences(raw2: pd.DataFrame, feat_cols: List[str], horizons: Tuple[int, ...], window: int):
    scaler = RobustScaler()
    all_provs = sorted(raw2["province"].dropna().unique().tolist())

    Xtr, Xva, Xte = [], [], []
    Ptr, Pva, Pte = [], [], []
    Ytr, Yva, Yte = [], [], []

    for prov in tqdm(all_provs, desc="Build sequences"):
        g = raw2[raw2.province == prov].copy().sort_values("timestamp")
        g_tr = g[g["split"] == "train"]
        g_va = g[g["split"] == "valid"]
        g_te = g[g["split"] == "test"]

        if len(g_tr) >= window + max(horizons) + 1:
            scaler.fit(g_tr[feat_cols])
        else:
            scaler.fit(g[feat_cols])

        def make_xy(block: pd.DataFrame):
            if block.empty:
                return [], [], []
            vals = scaler.transform(block[feat_cols])
            pid = int(block["province_id"].iloc[0])
            pm = block["pm25_hourly"].to_numpy()
            seqs, provs, ys = [], [], []
            for i in range(len(block) - window - max(horizons)):
                seqs.append(vals[i:i+window])
                provs.append(pid)
                ys.append([pm[i+window+h] for h in horizons])
            return seqs, provs, ys

        tr_s, tr_p, tr_y = make_xy(g_tr)
        va_s, va_p, va_y = make_xy(g_va)
        te_s, te_p, te_y = make_xy(g_te)

        Xtr += tr_s; Ptr += tr_p; Ytr += tr_y
        Xva += va_s; Pva += va_p; Yva += va_y
        Xte += te_s; Pte += te_p; Yte += te_y

    Xtr = np.array(Xtr, dtype=np.float32); Xva = np.array(Xva, dtype=np.float32); Xte = np.array(Xte, dtype=np.float32)
    Ptr = np.array(Ptr, dtype=np.int32);   Pva = np.array(Pva, dtype=np.int32);   Pte = np.array(Pte, dtype=np.int32)
    Ytr = np.array(Ytr, dtype=np.float32); Yva = np.array(Yva, dtype=np.float32); Yte = np.array(Yte, dtype=np.float32)

    return (Xtr, Ptr, Ytr), (Xva, Pva, Yva), (Xte, Pte, Yte)


# ------------------------------
# 4) Model
# ------------------------------
def build_model(prov_count: int, n_feats: int, n_h: int) -> Model:
    seq_in = Input(shape=(CFG.window, n_feats), name="seq_in")
    prov_in = Input(shape=(1,), dtype="int32", name="prov_in")

    emb = Embedding(input_dim=prov_count, output_dim=CFG.emb_dim, name="prov_emb")(prov_in)
    emb_f = Flatten()(emb)

    x = LSTM(CFG.lstm_units, name="lstm")(seq_in)
    x = Dropout(CFG.dropout)(x)

    h = Concatenate()([x, emb_f])
    h = Dense(CFG.dense_units, activation="relu")(h)
    h = Dropout(CFG.dropout)(h)
    out = Dense(n_h, name="horizons_out")(h)

    model = Model(inputs=[seq_in, prov_in], outputs=out)
    opt = tf.keras.optimizers.Adam(learning_rate=CFG.learning_rate)
    model.compile(optimizer=opt, loss="mse")
    return model


# ------------------------------
# 5) Main
# ------------------------------
def main():
    raw = load_all_csv(CFG.data_dirs)
    print("ตัวอย่างข้อมูล:", raw.head(3))
    raw2, feat_cols, prov_classes = build_feature_table(raw)
    print(f"จังหวัดทั้งหมด: {len(prov_classes)}")
    print("Feature columns:", feat_cols)

    (Xtr, Ptr, Ytr), (Xva, Pva, Yva), (Xte, Pte, Yte) = build_sequences(
        raw2, feat_cols, CFG.horizons, CFG.window
    )
    print("Train:", Xtr.shape, Ptr.shape, Ytr.shape)
    print("Valid:", Xva.shape, Pva.shape, Yva.shape)
    print("Test :", Xte.shape, Pte.shape, Yte.shape)

    if len(Xtr) == 0 or len(Xva) == 0 or len(Xte) == 0:
        raise SystemExit("จำนวนตัวอย่าง train/valid/test ไม่พอ—ตรวจช่วง split หรือความยาวข้อมูล")

    model = build_model(prov_count=len(prov_classes), n_feats=len(feat_cols), n_h=len(CFG.horizons))
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1),
    ]

    hist = model.fit(
        [Xtr, Ptr], Ytr,
        validation_data=([Xva, Pva], Yva),
        epochs=CFG.epochs,
        batch_size=CFG.batch_size,
        verbose=1,
        callbacks=callbacks
    )

    # Evaluate
    Y_hat = model.predict([Xte, Pte], batch_size=CFG.batch_size)
    metrics_overall = {}
    for j, h in enumerate(CFG.horizons):
        y_true = Yte[:, j]
        y_pred = Y_hat[:, j]
        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        mae  = mean_absolute_error(y_true, y_pred)
        metrics_overall[int(h)] = {"RMSE": rmse, "MAE": mae}
    print("Overall metrics (µg/m³):", json.dumps(metrics_overall, indent=2))

    metrics_by_prov: Dict[str, Dict[int, Dict[str, float]]] = {}
    for pid in np.unique(Pte):
        mask = (Pte == pid)
        if mask.sum() == 0:
            continue
        prov_name = prov_classes[int(pid)]
        metrics_by_prov[prov_name] = {}
        for j, h in enumerate(CFG.horizons):
            y_true = Yte[mask, j]
            y_pred = Y_hat[mask, j]
            rmse = math.sqrt(mean_squared_error(y_true, y_pred))
            mae  = mean_absolute_error(y_true, y_pred)
            metrics_by_prov[prov_name][int(h)] = {"RMSE": rmse, "MAE": mae}

    with open(os.path.join(CFG.outputs_dir, "metrics_overall.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_overall, f, ensure_ascii=False, indent=2)
    with open(os.path.join(CFG.outputs_dir, "metrics_by_province.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_by_prov, f, ensure_ascii=False, indent=2)
    print(f"Saved metrics → {CFG.outputs_dir}")

    # Forecast ล่าสุดของแต่ละจังหวัด (ออปชันสำหรับ sanity check)
    WINDOW = CFG.window
    latest_inputs, latest_provs, latest_index = [], [], []
    all_provs = sorted(raw2["province"].dropna().unique().tolist())
    for prov in all_provs:
        g = raw2[raw2.province == prov].copy().sort_values("timestamp")
        if len(g) < WINDOW:
            continue
        g_trva = g[g["split"].isin(["train", "valid"])]
        loc_scaler = RobustScaler()
        loc_scaler.fit(g_trva[feat_cols] if len(g_trva) >= WINDOW else g[feat_cols])

        vals = loc_scaler.transform(g[feat_cols].iloc[-WINDOW:])
        latest_inputs.append(vals)
        latest_provs.append(int(g["province_id"].iloc[0]))
        latest_index.append((prov, g["timestamp"].iloc[-1]))

    if latest_inputs:
        latest_inputs = np.array(latest_inputs, dtype=np.float32)
        latest_provs = np.array(latest_provs, dtype=np.int32)
        fut = model.predict([latest_inputs, latest_provs], batch_size=CFG.batch_size)
        rows = []
        for (prov, ref_ts), row in zip(latest_index, fut):
            for h, val in zip(CFG.horizons, row.tolist()):
                rows.append({
                    "province": prov,
                    "ref_timestamp": pd.to_datetime(ref_ts),
                    "horizon_h": int(h),
                    "pm25_forecast": float(val)
                })
        fc_df = pd.DataFrame(rows)
        fc_df.to_csv(os.path.join(CFG.outputs_dir, "forecast_latest.csv"), index=False, encoding="utf-8-sig")
        print(fc_df.head())
        print(f"Saved forecast → {os.path.join(CFG.outputs_dir, 'forecast_latest.csv')}")
    else:
        print("ไม่พอข้อมูลหน้าต่างสำหรับทำพยากรณ์ล่าสุด")

    # Save model
    model_path = os.path.join(CFG.outputs_dir, "global_lstm_pm25_th.h5")
    model.save(model_path)
    print(f"Saved model → {model_path}")


if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    main()
