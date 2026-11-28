FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git wget ca-certificates \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

ARG VISMATCH_COMMIT=18fc570
RUN git clone https://github.com/gmberton/vismatch.git /opt/vismatch \
    && cd /opt/vismatch \
    && git checkout ${VISMATCH_COMMIT} \
    && git submodule update --init --recursive

RUN cd /opt/vismatch/vismatch/third_party \
    && mv Se2_LoFTR/src Se2_LoFTR/se2loftr_src \
    && mv XoFTR/src XoFTR/xoftr_src \
    && grep -rl "from src\." Se2_LoFTR/configs | xargs sed -i 's/from src\./from se2loftr_src./'

COPY vismatch_overlay/ /opt/vismatch/

ARG LOMA_COMMIT=5e541b8
RUN git clone https://github.com/davnords/LoMa.git /opt/vismatch/vismatch/third_party/LoMa \
    && cd /opt/vismatch/vismatch/third_party/LoMa \
    && git checkout ${LOMA_COMMIT} \
    && pip install -e .

RUN pip install -e /opt/vismatch

ARG RDD_COMMIT=02ff372
RUN git clone https://github.com/xtcpete/rdd.git /opt/rdd_latest \
    && cd /opt/rdd_latest \
    && git checkout ${RDD_COMMIT} \
    && git submodule update --init --recursive \
    && mkdir -p weights
ENV RDD_LATEST_DIR=/opt/rdd_latest

RUN pip install poselib==2.0.5 h5py opencv-python-headless kornia==0.8.2

WORKDIR /workspace
COPY aerialmegadepth/ aerialmegadepth/
COPY blendedmvs/ blendedmvs/
COPY reference_results/ reference_results/
COPY README.md .

CMD ["bash"]
