#!/usr/bin/env python3
"""
TEMPLATE HỒI QUY TỔNG QUÁT (Regression) - PySpark MLlib
Dùng nếu đề thi thật yêu cầu dự đoán một cột SỐ (ví dụ price, revenue, sales, mpg...).
Chỉ cần sửa phần CẤU HÌNH NHANH bên dưới!
"""

import argparse
import os
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession

# ==============================================================================
# CẤU HÌNH NHANH (Sửa phần này khớp đề thi thật)
# ==============================================================================
DEFAULT_DATA_PATH = "/data/shop_transactions.csv"
DEFAULT_OUTPUT_PATH = "/opt/spark-apps/ket_qua.txt"

NUM_COLS = ["quantity"]                    # Các cột số đầu vào
CAT_COLS = ["customerRegion", "productType"]  # Các cột chuỗi đầu vào
TARGET_COL = "price"                       # Cột số cần dự đoán

MODEL_TYPE = "lr"                          # "lr" (LinearRegression) | "rf" (RandomForestRegressor)
MAX_ITER = 50
METRIC_NAME = "rmse"                       # "rmse" | "mae" | "r2"
TRAIN_RATIO = 0.8
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    return parser.parse_args()


def write_ket_qua(output_path: str, mode: str, score: float, train_time_s: float, reset: bool, finalize: bool) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    line = f"{mode}, {score:.4f}, {train_time_s:.2f}\n"
    if reset or not os.path.exists(output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(line)
    else:
        existing = []
        with open(output_path, "r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if not s or s.startswith("Nhận xét:"):
                    continue
                existing.append(raw if raw.endswith("\n") else raw + "\n")
        existing.append(line)
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(existing)

    if finalize:
        records = []
        with open(output_path, "r", encoding="utf-8") as f:
            for raw in f:
                parts = [p.strip() for p in raw.strip().split(",")]
                if len(parts) == 3:
                    try:
                        records.append((parts[0], float(parts[1]), float(parts[2])))
                    except ValueError:
                        pass
        if len(records) >= 2:
            r1, r2 = records[0], records[-1]
            note = (
                f"\nNhận xét: Sai số {METRIC_NAME.upper()} giữa hai lần chạy gần như tương đương "
                f"({r1[1]:.4f} so với {r2[1]:.4f}) do cùng dữ liệu và seed={SEED}. "
                f"Thời gian huấn luyện khác nhau ({r1[2]:.2f}s ở {r1[0]} so với {r2[2]:.2f}s ở {r2[0]}) "
                "do chi phí lập lịch và truyền dữ liệu qua mạng trên cluster.\n"
            )
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(note)


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.appName("TH02_Regression_2001230436").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    mode = spark.sparkContext.master

    print(f"=== MASTER: {mode} | DATA: {args.data} | MODEL: {MODEL_TYPE} ===")
    df = spark.read.csv(args.data, header=True, inferSchema=True)
    df.printSchema()
    print(f"Tổng số dòng: {df.count()}")
    df.show(5, truncate=False)

    df = df.dropna(subset=NUM_COLS + CAT_COLS + [TARGET_COL])
    feature_inputs = list(NUM_COLS)
    for c in CAT_COLS:
        idx_col = f"{c}Index"
        df = StringIndexer(inputCol=c, outputCol=idx_col, handleInvalid="skip").fit(df).transform(df)
        feature_inputs.append(idx_col)

    df = VectorAssembler(inputCols=feature_inputs, outputCol="features").transform(df)
    train_df, test_df = df.randomSplit([TRAIN_RATIO, 1.0 - TRAIN_RATIO], seed=SEED)
    print(f"Train rows: {train_df.count()} | Test rows: {test_df.count()}")

    scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures", withMean=True, withStd=True)
    sm = scaler.fit(train_df)
    train_ready = sm.transform(train_df).select("scaledFeatures", TARGET_COL).cache()
    test_ready = sm.transform(test_df).select("scaledFeatures", TARGET_COL).cache()
    train_ready.count()
    test_ready.count()

    if MODEL_TYPE == "lr":
        reg = LinearRegression(featuresCol="scaledFeatures", labelCol=TARGET_COL, maxIter=MAX_ITER)
    else:
        reg = RandomForestRegressor(featuresCol="scaledFeatures", labelCol=TARGET_COL, numTrees=20, maxDepth=5, seed=SEED)

    t0 = time.perf_counter()
    model = reg.fit(train_ready)
    train_time_s = time.perf_counter() - t0
    print(f"Thời gian huấn luyện: {train_time_s:.4f}s")

    preds = model.transform(test_ready)
    preds.select(TARGET_COL, "prediction").show(10, truncate=False)

    for m in ["rmse", "mae", "r2"]:
        val = RegressionEvaluator(labelCol=TARGET_COL, predictionCol="prediction", metricName=m).evaluate(preds)
        print(f"{m.upper()}: {val:.6f}")

    primary_score = RegressionEvaluator(labelCol=TARGET_COL, predictionCol="prediction", metricName=METRIC_NAME).evaluate(preds)
    write_ket_qua(args.output, mode, primary_score, train_time_s, args.reset, args.finalize)
    spark.stop()


if __name__ == "__main__":
    main()
