#!/usr/bin/env python3
"""
Bài làm kiểm tra thực hành Big Data (Tuần 5 - TH02)
Sinh viên: Trương Đặng Gia Lập - MSSV: 2001230436

Cách chạy trong container spark-master:
  1) Chế độ local:
     /opt/spark/bin/spark-submit --master local[*] /opt/spark-apps/bailam_2001230436.py --reset
  2) Chế độ cluster:
     /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark-apps/bailam_2001230436.py --finalize
"""

import argparse
import os
import time

from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ==============================================================================
# CẤU HÌNH NHANH (Nếu đề thi thật đổi tên file hoặc tên cột, chỉ cần sửa ở đây)
# ==============================================================================
DEFAULT_DATA_PATH = "/data/shop_transactions.csv"
DEFAULT_OUTPUT_PATH = "/opt/spark-apps/ket_qua.txt"

PRICE_COL = "price"
QTY_COL = "quantity"
CAT_FEATURE_COL = "customerRegion"
TARGET_COL = "productType"
MAX_ITER = 50
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PySpark Classification Exam - TH02")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Đường dẫn file CSV trong container")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Đường dẫn file ket_qua.txt")
    parser.add_argument("--reset", action="store_true", help="Xóa file ket_qua.txt cũ trước khi ghi")
    parser.add_argument("--finalize", action="store_true", help="Ghi thêm 1-2 câu nhận xét so sánh cuối file")
    return parser.parse_args()


def append_result_and_comment(output_path: str, mode: str, accuracy: float, train_time_s: float, reset: bool, finalize: bool) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    line = f"{mode}, {accuracy:.4f}, {train_time_s:.2f}\n"

    if reset or not os.path.exists(output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(line)
    else:
        # Giữ lại các dòng kết quả cũ (bỏ dòng nhận xét cũ nếu chạy lại)
        existing_lines = []
        with open(output_path, "r", encoding="utf-8") as f:
            for raw in f:
                stripped = raw.strip()
                if not stripped or stripped.startswith("Nhận xét:"):
                    continue
                existing_lines.append(raw if raw.endswith("\n") else raw + "\n")
        existing_lines.append(line)
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(existing_lines)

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
            local_rec = next((r for r in records if r[0].startswith("local")), records[0])
            cluster_rec = next((r for r in records if r[0].startswith("spark://")), records[-1])
            if cluster_rec[2] > local_rec[2]:
                time_comment = (
                    f"Chế độ cluster ({cluster_rec[2]:.2f}s) chạy chậm hơn local ({local_rec[2]:.2f}s) "
                    "do kích thước dữ liệu (~25MB) nhỏ và chỉ có 1 Worker nên chi phí khởi tạo executor, "
                    "lập lịch tác vụ và truyền dữ liệu qua mạng lớn hơn lợi ích phân tán."
                )
            else:
                time_comment = (
                    f"Chế độ cluster ({cluster_rec[2]:.2f}s) chạy nhanh hơn hoặc tương đương local ({local_rec[2]:.2f}s) "
                    "nhờ tận dụng tài nguyên thực thi của Worker khi lặp huấn luyện LogisticRegression."
                )
            comment = (
                "\nNhận xét: Độ chính xác (accuracy) giữa hai chế độ gần như tương đương "
                f"({local_rec[1]:.4f} so với {cluster_rec[1]:.4f}) vì dùng chung thuật toán, tập dữ liệu và seed={SEED}. "
                f"{time_comment}\n"
            )
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(comment)


def main() -> None:
    args = parse_args()

    spark = (
        SparkSession.builder
        .appName("TH02_2001230436_TruongDangGiaLap")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    mode = spark.sparkContext.master
    print("=" * 72)
    print(f"CHẾ ĐỘ CHẠY (MASTER): {mode}")
    print(f"FILE DỮ LIỆU        : {args.data}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # CÂU 2: Nạp và khảo sát dữ liệu
    # ------------------------------------------------------------------
    print("\n--- CÂU 2a: Nạp CSV, in schema, số dòng và 5 dòng đầu tiên ---")
    df = spark.read.csv(args.data, header=True, inferSchema=True)
    df.printSchema()
    total_rows = df.count()
    print(f"Tổng số dòng: {total_rows}")
    df.show(5, truncate=False)

    print("\n--- CÂU 2b: Thêm cột revenue = price * quantity, top 5 productType theo revenue trung bình ---")
    df_rev = df.withColumn("revenue", F.col(PRICE_COL) * F.col(QTY_COL))
    top5_revenue = (
        df_rev.groupBy(TARGET_COL)
        .agg(F.avg("revenue").alias("avg_revenue"))
        .orderBy(F.desc("avg_revenue"))
        .limit(5)
    )
    top5_revenue.show(5, truncate=False)

    # ------------------------------------------------------------------
    # CÂU 3: Tiền xử lý dữ liệu
    # ------------------------------------------------------------------
    print("\n--- CÂU 3a: Loại bỏ dòng thiếu dữ liệu & StringIndexer ---")
    df_clean = df.dropna()
    clean_rows = df_clean.count()
    print(f"Số dòng sau khi dropna(): {clean_rows}")

    label_indexer = StringIndexer(inputCol=TARGET_COL, outputCol="label")
    region_indexer = StringIndexer(inputCol=CAT_FEATURE_COL, outputCol="regionIndex")

    df_indexed = label_indexer.fit(df_clean).transform(df_clean)
    df_indexed = region_indexer.fit(df_indexed).transform(df_indexed)

    print("\n--- CÂU 3b: VectorAssembler -> features ---")
    assembler = VectorAssembler(
        inputCols=[PRICE_COL, QTY_COL, "regionIndex"],
        outputCol="features"
    )
    df_features = assembler.transform(df_indexed)

    print("\n--- CÂU 3c: Chia train/test 80/20 (seed=42) ---")
    train_df, test_df = df_features.randomSplit([0.8, 0.2], seed=SEED)
    train_count = train_df.count()
    test_count = test_df.count()
    print(f"Số dòng tập train (80%): {train_count}")
    print(f"Số dòng tập test  (20%): {test_count}")

    print("\n--- CÂU 3d: StandardScaler (withMean=True, withStd=True) fit trên train -> scaledFeatures ---")
    scaler = StandardScaler(
        inputCol="features",
        outputCol="scaledFeatures",
        withMean=True,
        withStd=True
    )
    scaler_model = scaler.fit(train_df)
    train_scaled = scaler_model.transform(train_df).select("scaledFeatures", "label").cache()
    test_scaled = scaler_model.transform(test_df).select("scaledFeatures", "label").cache()
    # Thực thi cache trước khi bấm giờ fit() để thời gian đo phản ánh đúng bước huấn luyện
    train_scaled.count()
    test_scaled.count()

    # ------------------------------------------------------------------
    # CÂU 4: Huấn luyện và dự đoán
    # ------------------------------------------------------------------
    print("\n--- CÂU 4a: Huấn luyện LogisticRegression (maxIter=50) và đo thời gian ---")
    lr = LogisticRegression(
        featuresCol="scaledFeatures",
        labelCol="label",
        maxIter=MAX_ITER
    )
    start_time = time.perf_counter()
    lr_model = lr.fit(train_scaled)
    train_time_s = time.perf_counter() - start_time
    print(f"Thời gian huấn luyện (train_time_s): {train_time_s:.4f} giây")

    print("\n--- CÂU 4b: Dự đoán trên tập test, in 10 dòng (label, prediction) ---")
    predictions = lr_model.transform(test_scaled)
    predictions.select("label", "prediction").show(10, truncate=False)

    # ------------------------------------------------------------------
    # CÂU 5: Đánh giá mô hình & ghi ket_qua.txt
    # ------------------------------------------------------------------
    print("\n--- CÂU 5a: Đánh giá accuracy trên tập test ---")
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy"
    )
    accuracy = evaluator.evaluate(predictions)
    print(f"Accuracy trên tập test: {accuracy:.6f}")

    print(f"\n--- CÂU 5b: Ghi kết quả vào {args.output} ---")
    append_result_and_comment(
        output_path=args.output,
        mode=mode,
        accuracy=accuracy,
        train_time_s=train_time_s,
        reset=args.reset,
        finalize=args.finalize,
    )
    print(f"Đã ghi: {mode}, {accuracy:.4f}, {train_time_s:.2f}")

    train_scaled.unpersist()
    test_scaled.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
