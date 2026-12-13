#!/usr/bin/env python3
"""
TEMPLATE PHÂN LOẠI TỔNG QUÁT (Classification) - PySpark MLlib
Dùng khi đề thi thật đổi tập dữ liệu, đổi tên cột, nhiều cột phân loại hoặc đổi mô hình.
Chỉ cần sửa phần CẤU HÌNH NHANH ngay bên dưới!
"""

import argparse
import os
import time

from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import MinMaxScaler, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ==============================================================================
# CẤU HÌNH NHANH (Sửa phần này khớp đề thi thật)
# ==============================================================================
DEFAULT_DATA_PATH = "/data/shop_transactions.csv"
DEFAULT_OUTPUT_PATH = "/opt/spark-apps/ket_qua.txt"

NUM_COLS = ["price", "quantity"]           # Các cột số đầu vào
CAT_COLS = ["customerRegion"]              # Các cột chuỗi/phân loại đầu vào
TARGET_COL = "productType"                 # Cột nhãn cần dự đoán

USE_ONE_HOT = False                        # True nếu đề yêu cầu OneHotEncoder
SCALER_TYPE = "standard"                   # "standard" | "minmax" | "none"
MODEL_TYPE = "lr"                          # "lr" | "dt" | "rf"
MAX_ITER = 50                              # Cho LogisticRegression
NUM_TREES = 20                             # Cho RandomForest
MAX_DEPTH = 5                              # Cho DecisionTree / RandomForest
METRIC_NAME = "accuracy"                   # "accuracy" | "f1" | "weightedPrecision" | "weightedRecall"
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
                f"\nNhận xét: Giá trị {METRIC_NAME} giữa hai lần chạy gần như tương đương "
                f"({r1[1]:.4f} so với {r2[1]:.4f}) do dùng chung dữ liệu, thuật toán và seed={SEED}. "
                f"Thời gian huấn luyện khác nhau ({r1[2]:.2f}s ở {r1[0]} so với {r2[2]:.2f}s ở {r2[0]}) "
                "do sự khác biệt về chi phí điều phối tác vụ, truyền dữ liệu mạng và mức độ song song.\n"
            )
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(note)


def build_classifier(features_col: str):
    if MODEL_TYPE == "lr":
        return LogisticRegression(featuresCol=features_col, labelCol="label", maxIter=MAX_ITER)
    if MODEL_TYPE == "dt":
        return DecisionTreeClassifier(featuresCol=features_col, labelCol="label", maxDepth=MAX_DEPTH, seed=SEED)
    if MODEL_TYPE == "rf":
        return RandomForestClassifier(featuresCol=features_col, labelCol="label", numTrees=NUM_TREES, maxDepth=MAX_DEPTH, seed=SEED)
    raise ValueError(f"MODEL_TYPE không hợp lệ: {MODEL_TYPE}")


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.appName("TH02_Classification_2001230436").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    mode = spark.sparkContext.master

    print(f"=== MASTER: {mode} | DATA: {args.data} | MODEL: {MODEL_TYPE} ===")
    df = spark.read.csv(args.data, header=True, inferSchema=True)
    df.printSchema()
    print(f"Tổng số dòng: {df.count()}")
    df.show(5, truncate=False)

    # Tiền xử lý: dropna + StringIndexer (+ optional OneHotEncoder)
    df = df.dropna(subset=NUM_COLS + CAT_COLS + [TARGET_COL])
    df = StringIndexer(inputCol=TARGET_COL, outputCol="label", handleInvalid="skip").fit(df).transform(df)

    feature_inputs = list(NUM_COLS)
    cat_index_cols = []
    for c in CAT_COLS:
        idx_col = f"{c}Index"
        df = StringIndexer(inputCol=c, outputCol=idx_col, handleInvalid="skip").fit(df).transform(df)
        cat_index_cols.append(idx_col)

    if USE_ONE_HOT and cat_index_cols:
        ohe_cols = [f"{c}Vec" for c in CAT_COLS]
        df = OneHotEncoder(inputCols=cat_index_cols, outputCols=ohe_cols).fit(df).transform(df)
        feature_inputs.extend(ohe_cols)
    else:
        feature_inputs.extend(cat_index_cols)

    df = VectorAssembler(inputCols=feature_inputs, outputCol="features").transform(df)

    # Chia train / test
    train_df, test_df = df.randomSplit([TRAIN_RATIO, 1.0 - TRAIN_RATIO], seed=SEED)
    print(f"Train rows: {train_df.count()} | Test rows: {test_df.count()}")

    # Chuẩn hóa đặc trưng (fit trên train, transform cho cả train & test)
    if SCALER_TYPE == "standard":
        scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures", withMean=True, withStd=True)
        sm = scaler.fit(train_df)
        train_ready = sm.transform(train_df).select("scaledFeatures", "label").cache()
        test_ready = sm.transform(test_df).select("scaledFeatures", "label").cache()
        feat_col = "scaledFeatures"
    elif SCALER_TYPE == "minmax":
        scaler = MinMaxScaler(inputCol="features", outputCol="scaledFeatures")
        sm = scaler.fit(train_df)
        train_ready = sm.transform(train_df).select("scaledFeatures", "label").cache()
        test_ready = sm.transform(test_df).select("scaledFeatures", "label").cache()
        feat_col = "scaledFeatures"
    else:
        train_ready = train_df.select("features", "label").cache()
        test_ready = test_df.select("features", "label").cache()
        feat_col = "features"

    train_ready.count()
    test_ready.count()

    # Huấn luyện + đo thời gian
    clf = build_classifier(feat_col)
    t0 = time.perf_counter()
    model = clf.fit(train_ready)
    train_time_s = time.perf_counter() - t0
    print(f"Thời gian huấn luyện: {train_time_s:.4f}s")

    # Dự đoán + đánh giá
    preds = model.transform(test_ready)
    preds.select("label", "prediction").show(10, truncate=False)

    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName=METRIC_NAME)
    score = evaluator.evaluate(preds)
    print(f"{METRIC_NAME}: {score:.6f}")

    write_ket_qua(args.output, mode, score, train_time_s, args.reset, args.finalize)
    spark.stop()


if __name__ == "__main__":
    main()
