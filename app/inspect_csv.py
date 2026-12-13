#!/usr/bin/env python3
"""
Công cụ khảo sát nhanh bất kỳ file CSV nào khi vừa nhận đề thi.
Cách chạy:
  docker exec spark-master /opt/spark/bin/spark-submit --master "local[*]" /opt/spark-apps/inspect_csv.py /data/<ten_file>.csv
"""

import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main() -> None:
    data_path = sys.argv[1] if len(sys.argv) > 1 else "/data/shop_transactions.csv"

    spark = SparkSession.builder.appName("InspectCSV").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.csv(data_path, header=True, inferSchema=True)
    print(f"\n=== FILE: {data_path} ===")
    print("\n--- 1. SCHEMA ---")
    df.printSchema()

    total = df.count()
    print(f"\n--- 2. TỔNG SỐ DÒNG: {total} | SỐ CỘT: {len(df.columns)} ---")

    print("\n--- 3. 5 DÒNG ĐẦU TIÊN ---")
    df.show(5, truncate=False)

    print("\n--- 4. SỐ GIÁ TRỊ NULL & DISTINCT THEO CỘT ---")
    null_exprs = [
        F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
        for c in df.columns
    ]
    null_row = df.agg(*null_exprs).collect()[0].asDict()
    distinct_exprs = [F.countDistinct(F.col(c)).alias(c) for c in df.columns]
    distinct_row = df.agg(*distinct_exprs).collect()[0].asDict()

    print(f"{'Column':<25} {'Type':<12} {'Nulls':>10} {'Distinct':>12}")
    print("-" * 63)
    for col_name, dtype in df.dtypes:
        print(f"{col_name:<25} {dtype:<12} {null_row[col_name]:>10} {distinct_row[col_name]:>12}")

    spark.stop()


if __name__ == "__main__":
    main()
