#!/usr/bin/env bash
set -euo pipefail

# Script chạy toàn bộ bài thi TH02 (Linux / macOS / Git Bash)
# Sử dụng:
#   bash run_exam.sh                                                  # mặc định: shop_transactions.csv + bailam_2001230436.py
#   bash run_exam.sh /data/de_thi.csv                                 # đổi file CSV
#   bash run_exam.sh /data/de_thi.csv template_classification.py      # đổi cả file CSV và script

DATA_FILE="${1:-/data/shop_transactions.csv}"
SCRIPT_NAME="${2:-bailam_2001230436.py}"
SUBMIT_DIR="2001230436_TruongDangGiaLap"

echo "=== [1/5] Khởi động Spark cluster ==="
docker compose up -d
sleep 3
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"

echo ""
echo "=== [2/5] Kiểm tra file dữ liệu trong container spark-worker-1 (Chụp hình Câu 1b) ==="
docker exec spark-worker-1 ls -lh /data

echo ""
echo "=== [3/5] Chạy lần 1: Chế độ local[*] ($SCRIPT_NAME) ==="
docker exec spark-master /opt/spark/bin/spark-submit \
  --master "local[*]" \
  "/opt/spark-apps/$SCRIPT_NAME" \
  --data "$DATA_FILE" \
  --reset

echo ""
echo "=== [4/5] Chạy lần 2: Chế độ cluster spark://spark-master:7077 ($SCRIPT_NAME) ==="
docker exec spark-master /opt/spark/bin/spark-submit \
  --master "spark://spark-master:7077" \
  "/opt/spark-apps/$SCRIPT_NAME" \
  --data "$DATA_FILE" \
  --finalize

echo ""
echo "=== [5/5] Gom file vào thư mục nộp bài: $SUBMIT_DIR ==="
mkdir -p "$SUBMIT_DIR"
cp "app/$SCRIPT_NAME" "$SUBMIT_DIR/bailam_2001230436.py"
cp app/ket_qua.txt "$SUBMIT_DIR/"

echo ""
echo "================ NỘI DUNG ket_qua.txt ================"
cat "$SUBMIT_DIR/ket_qua.txt"
echo "======================================================"
echo ""
echo "HOÀN TẤT! Chỉ cần chụp 2 ảnh Câu 1 bỏ vào thư mục $SUBMIT_DIR/:"
echo "  1. Mở http://localhost:8080 -> chụp Worker trạng thái ALIVE"
echo "  2. Chạy: docker exec spark-worker-1 ls /data -> chụp terminal"
