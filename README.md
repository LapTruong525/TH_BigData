# TH02 — Bộ Công Cụ Kiểm Tra Thực Hành Big Data (Tuần 5)
**Sinh viên:** Trương Đặng Gia Lập — **MSSV:** `2001230436`

> Cả **GitHub repo** lẫn **Docker Hub image (`laptruong525/bigdata-exam-spark:3.5.1`)** đều đang để **Public** → Lên máy phòng thi chỉ việc `git clone` và `docker compose up -d`, **KHÔNG cần đăng nhập GitHub hay Docker Hub, KHÔNG cần build lại!**

---

## 1. Quy trình 5 phút khi ngồi vào máy phòng thi

### Bước 1: Clone repo & kéo image sẵn (30 giây)
```bash
git clone https://github.com/LapTruong525/TH_BigData.git
cd TH_BigData
docker compose up -d
```
- Mặc định bật **1 Master + 1 Worker** (đúng đề mẫu).
- Nếu đề thi thật yêu cầu **2 Workers**, chỉ cần chạy:
  ```bash
  docker compose --profile 2workers up -d
  ```

### Bước 2: Chép dữ liệu thật giáo viên phát vào `data/` & soi nhanh cột
Copy file `.csv` của đề vào thư mục `data/`, sau đó soi schema + số dòng + số null trong 3 giây:
```bash
docker exec spark-master /opt/spark/bin/spark-submit --master "local[*]" /opt/spark-apps/inspect_csv.py /data/<ten_file>.csv
```

### Bước 3: Chụp 2 ảnh Câu 1
- **Câu 1a:** Mở trình duyệt vào `http://localhost:8080` → chụp màn hình thấy Worker trạng thái **`ALIVE`**.
- **Câu 1b:** Chạy lệnh sau và chụp terminal:
  ```bash
  docker exec spark-worker-1 ls /data
  ```

### Bước 4: Chọn đúng file bài làm & chạy 1 lệnh
Tùy đề thi thật hỏi bài toán nào, mở sửa đúng 5 dòng cấu hình ở đầu file tương ứng trong `app/`:

| Nếu đề thi yêu cầu | Dùng file trong `app/` | Chỉnh nhanh ở đầu file |
|---|---|---|
| Giống hệt đề mẫu (`shop_transactions.csv`) | `bailam_2001230436.py` | Chạy thẳng không cần sửa |
| Phân loại với dữ liệu / cột / mô hình mới (`LR`, `DT`, `RF`, `OneHotEncoder`, `F1`...) | `template_classification.py` | `NUM_COLS`, `CAT_COLS`, `TARGET_COL`, `MODEL_TYPE`, `USE_ONE_HOT`, `SCALER_TYPE`, `METRIC_NAME` |
| Hồi quy dự đoán cột số (`LinearRegression`, `RandomForestRegressor`, `RMSE`/`R2`) | `template_regression.py` | `NUM_COLS`, `CAT_COLS`, `TARGET_COL`, `MODEL_TYPE`, `METRIC_NAME` |
| Phân cụm `KMeans` + Silhouette | `template_clustering.py` | `NUM_COLS`, `K_CLUSTERS` |

Sau đó chạy **1 lệnh** để tự chạy đủ cả `local[*]` + `spark://spark-master:7077`, xuất `ket_qua.txt` và gom sẵn thư mục nộp bài `2001230436_TruongDangGiaLap/`:
- **Ubuntu / Linux / macOS:**
  ```bash
  bash run_exam.sh                                             # mặc định
  bash run_exam.sh /data/<ten_file>.csv                        # đổi file CSV
  bash run_exam.sh /data/<ten_file>.csv template_classification.py  # đổi cả file & template
  ```
- **Windows:**
  ```bat
  run_exam.bat
  run_exam.bat /data/<ten_file>.csv template_classification.py
  ```

### Bước 5: Nộp bài
Bỏ 2 ảnh chụp màn hình của Câu 1 vào thư mục `2001230436_TruongDangGiaLap/` (đã có sẵn `bailam_2001230436.py` và `ket_qua.txt`) → nén / nộp là xong!

---

## 2. Cấu trúc thư mục
- `Dockerfile`: `apache/spark:3.5.1` + `numpy` (đã push sẵn lên `laptruong525/bigdata-exam-spark:3.5.1`).
- `docker-compose.yml`: 1 Master + 1 Worker (có thêm profile `2workers`).
- `data/shop_transactions.csv`: Bộ dữ liệu mẫu 1.000.000 dòng.
- `app/bailam_2001230436.py`: Lời giải chuẩn 100% cho đề mẫu TH02.
- `app/inspect_csv.py`: Soi nhanh schema, số dòng, null, distinct của bất kỳ file CSV mới nào.
- `app/template_classification.py`: Template phân loại tổng quát (`LR`/`DT`/`RF`, `OneHotEncoder`, `StandardScaler`/`MinMaxScaler`).
- `app/template_regression.py`: Template hồi quy tổng quát (`LinearRegression`/`RandomForestRegressor`, `RMSE`/`MAE`/`R2`).
- `app/template_clustering.py`: Template phân cụm `KMeans` + Silhouette.
- `run_exam.sh` / `run_exam.bat`: Script chạy 1 chạm cho Linux & Windows.
