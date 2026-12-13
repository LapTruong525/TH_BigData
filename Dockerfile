# Same image as the labs (apache/spark:3.5.1) plus numpy, which pyspark.ml needs.
FROM apache/spark:3.5.1
USER root
RUN pip3 install --no-cache-dir numpy
