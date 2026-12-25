# The sealed photo workspace: the same Ubuntu, GIMP and Python versions as the PC, no logins and no project files.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv ca-certificates git tesseract-ocr tesseract-ocr-eng gimp \
      libgl1 libglib2.0-0t64 fonts-dejavu-core jq less ripgrep procps file exiftool \
 && apt-get clean && rm -rf /var/lib/apt/lists/* /usr/share/doc /usr/share/man
COPY requirements.txt requirements-ml.txt /tmp/
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
 && /opt/venv/bin/pip install -r /tmp/requirements.txt \
 && (/opt/venv/bin/pip uninstall -y opencv-python opencv-python-headless || true) \
 && /opt/venv/bin/pip install --force-reinstall --no-deps opencv-contrib-python-headless==5.1.0.95 \
 && find /opt/venv -name __pycache__ -prune -exec rm -rf {} + 
RUN python3 -m venv /opt/ml && /opt/ml/bin/pip install -r /tmp/requirements-ml.txt \
 && find /opt/ml -name __pycache__ -prune -exec rm -rf {} +
COPY resynthesizer /opt/gimp/plug-ins/resynthesizer
COPY yolo11x-seg.pt /opt/models/yolo11x-seg.pt
RUN chmod 755 /opt/gimp/plug-ins/resynthesizer && chmod 644 /opt/models/yolo11x-seg.pt \
 && ln -sf /usr/bin/gimp-console-2.10 /usr/local/bin/gimp-console \
 && (userdel -r ubuntu 2>/dev/null || true) && useradd -u 1000 -M -d /tmp/home -s /bin/bash editor
COPY server.py /opt/sealed/server.py
COPY entry.sh /opt/sealed/entry.sh
RUN chmod 755 /opt/sealed/entry.sh
ENV PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=/tmp/home FRONT_ML_PYTHON=/opt/ml/bin/python \
    PYTHONPATH=/job/kit PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/home/mpl YOLO_CONFIG_DIR=/tmp/home/yolo \
    YOLO_OFFLINE=True HF_HUB_OFFLINE=1 GIMP2_DIRECTORY=/tmp/home/gimp GEGL_USE_OPENCL=no \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 LANG=C.UTF-8
WORKDIR /job
USER 1000:1000
ENTRYPOINT ["/opt/sealed/entry.sh"]
