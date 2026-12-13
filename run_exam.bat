@echo off
chcp 65001 >nul
setlocal

set "DATA_FILE=%~1"
if "%DATA_FILE%"=="" set "DATA_FILE=/data/shop_transactions.csv"
set "SCRIPT_NAME=%~2"
if "%SCRIPT_NAME%"=="" set "SCRIPT_NAME=bailam_2001230436.py"
set "SUBMIT_DIR=2001230436_TruongDangGiaLap"

echo === [1/5] Khoi dong Spark cluster ===
docker compose up -d
if errorlevel 1 exit /b 1
timeout /t 3 /nobreak >nul
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"

echo.
echo === [2/5] Kiem tra file du lieu trong spark-worker-1 (Chup hinh Cau 1b) ===
docker exec spark-worker-1 ls -lh /data

echo.
echo === [3/5] Chay lan 1: Che do local[*] (%SCRIPT_NAME%) ===
docker exec spark-master /opt/spark/bin/spark-submit --master "local[*]" "/opt/spark-apps/%SCRIPT_NAME%" --data "%DATA_FILE%" --reset
if errorlevel 1 exit /b 1

echo.
echo === [4/5] Chay lan 2: Che do cluster spark://spark-master:7077 (%SCRIPT_NAME%) ===
docker exec spark-master /opt/spark/bin/spark-submit --master "spark://spark-master:7077" "/opt/spark-apps/%SCRIPT_NAME%" --data "%DATA_FILE%" --finalize
if errorlevel 1 exit /b 1

echo.
echo === [5/5] Gom file vao thu muc nop bai: %SUBMIT_DIR% ===
if not exist "%SUBMIT_DIR%" mkdir "%SUBMIT_DIR%"
copy /Y "app\%SCRIPT_NAME%" "%SUBMIT_DIR%\bailam_2001230436.py" >nul
copy /Y "app\ket_qua.txt" "%SUBMIT_DIR%\ket_qua.txt" >nul

echo.
echo ================ NOI DUNG ket_qua.txt ================
type "%SUBMIT_DIR%\ket_qua.txt"
echo ======================================================
echo.
echo HOAN TAT! Chi can chup 2 anh Cau 1 bo vao thu muc %SUBMIT_DIR%\:
echo   1. Mo http://localhost:8080 -^> chup Worker trang thai ALIVE
echo   2. Chay: docker exec spark-worker-1 ls /data -^> chup terminal
endlocal
