# TH02 - Kiểm Tra Thực Hành Big Data (Tuần 5)
**Sinh viên:** Trương Đặng Gia Lập — **MSSV:** `2001230436`

## 1. Cấu trúc thư mục
- `Dockerfile`: Image `apache/spark:3.5.1` + `numpy`.
- `docker-compose.yml`: Cụm Spark Standalone gồm **1 Master (`spark-master`)** + **1 Worker (`spark-worker-1`)**.
- `data/shop_transactions.csv`: Dữ liệu mẫu 1.000.000 dòng (gắn vào `/data` trong cả 2 container).
- `app/bailam_2001230436.py`: Mã nguồn PySpark đầy đủ từ **Câu 2 → Câu 5**.
- `run_exam.sh` (Linux/Ubuntu/macOS) & `run_exam.bat` (Windows): Chạy tự động cả `local[*]` và `spark://spark-master:7077`, xuất `ket_qua.txt` và gom vào thư mục nộp bài `2001230436_TruongDangGiaLap/`.

---

## 2. Quy trình chạy nhanh trong phòng thi

### Bước 1: Clone repo & kéo image sẵn từ Docker Hub (không cần build lại)
```bash
git clone https://github.com/LapTruong525/TH_BigData.git
cd TH_BigData
docker compose up -d
```
*(Image `laptruong525/bigdata-exam-spark:3.5.1` đã build sẵn có `apache/spark:3.5.1` + `numpy` và push lên Docker Hub. Nếu cần tự build lại từ `Dockerfile`: `docker build -t laptruong525/bigdata-exam-spark:3.5.1 .`)*

### Bước 2: Chép dữ liệu thật của đề thi (nếu đề đổi file)
Chép file `.csv` giáo viên phát vào thư mục `data/`.

### Bước 3: Chụp 2 ảnh Câu 1
- **Câu 1a:** Mở trình duyệt vào `http://localhost:8080`, chụp màn hình thấy 1 Worker trạng thái **`ALIVE`**.
- **Câu 1b:** Mở terminal chạy lệnh sau và chụp màn hình:
  ```bash
  docker exec spark-worker-1 ls /data
  ```

### Bước 4: Chạy bài làm (Câu 2 → Câu 5)
- Trên **Ubuntu / Linux / macOS**:
  ```bash
  bash run_exam.sh
  ```
  *(Nếu đề đổi tên file CSV: `bash run_exam.sh /data/<ten_file_moi>.csv`)*
- Trên **Windows**:
  ```bat
  run_exam.bat
  ```

Hoặc chạy tay từng lệnh trong container Master đúng như hướng dẫn đề:
```bash
docker exec spark-master /opt/spark/bin/spark-submit --master "local[*]" /opt/spark-apps/bailam_2001230436.py --reset
docker exec spark-master /opt/spark/bin/spark-submit --master "spark://spark-master:7077" /opt/spark-apps/bailam_2001230436.py --finalize
```

### Bước 5: Nộp bài
Bỏ 2 ảnh chụp màn hình của Câu 1 vào thư mục `2001230436_TruongDangGiaLap/` (đã có sẵn `bailam_2001230436.py` và `ket_qua.txt`) rồi nộp.

---

## 3. Lưu ý nhanh nếu đề thi thật thay đổi yêu cầu
Mở `app/bailam_2001230436.py` và sửa nhanh các hằng số ở đầu file (dòng 26–33):
- `DEFAULT_DATA_PATH`: Đường dẫn file CSV trong `/data/...`
- `PRICE_COL`, `QTY_COL`, `CAT_FEATURE_COL`, `TARGET_COL`: Tên các cột nếu đề đổi bộ dữ liệu.
- `MAX_ITER`, `SEED`: Tham số mô hình và `randomSplit`.
