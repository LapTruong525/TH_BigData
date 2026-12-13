#!/usr/bin/env python3
"""
TEMPLATE PHÂN CỤM (KMeans Clustering) - PySpark MLlib
Dùng nếu đề thi thật yêu cầu phân cụm KMeans + đánh giá Silhouette.
"""

import argparse
import os
import time

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession

DEFAULT_DATA_PATH = "/data/shop_transactions.csv"
DEFAULT_OUTPUT_PATH = "/opt/spark-apps/ket_qua.txt"

NUM_COLS = ["price", "quantity"]
K_CLUSTERS = 5
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.appName("TH02_KMeans_2001230436").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    mode = spark.sparkContext.master

    df = spark.read.csv(args.data, header=True, inferSchema=True).dropna(subset=NUM_COLS)
    df.printSchema()
    print(f"Tổng số dòng: {df.count()}")

    df = VectorAssembler(inputCols=NUM_COLS, outputCol="features").transform(df)
    scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures", withMean=True, withStd=True)
    df_scaled = scaler.fit(df).transform(df).select("scaledFeatures").cache()
    df_scaled.count()

    kmeans = KMeans(featuresCol="scaledFeatures", predictionCol="prediction", k=K_CLUSTERS, seed=SEED)
    t0 = time.perf_counter()
    model = kmeans.fit(df_scaled)
    train_time_s = time.perf_counter() - t0

    preds = model.transform(df_scaled)
    preds.groupBy("prediction").count().orderBy("prediction").show()

    silhouette = ClusteringEvaluator(featuresCol="scaledFeatures", predictionCol="prediction").evaluate(preds)
    print(f"Silhouette: {silhouette:.6f} | Time: {train_time_s:.2f}s")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    flag = "w" if (args.reset or not os.path.exists(args.output)) else "a"
    with open(args.output, flag, encoding="utf-8") as f:
        f.write(f"{mode}, {silhouette:.4f}, {train_time_s:.2f}\n")
    spark.stop()


if __name__ == "__main__":
    main()
