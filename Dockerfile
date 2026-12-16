# PRIoriT with its annotation tools, for Linux, macOS and Windows hosts through Docker.
# The image is built for x86-64, the platform the bioconda annotation tools are published for;
# Docker runs it under emulation on ARM machines.
FROM --platform=linux/amd64 condaforge/miniforge3:26.9.4-2

# libgomp1 is the OpenMP runtime LightGBM needs from the system.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN conda create -y -n priorit python=3.12 pip \
    && conda clean -afy
ENV PATH=/opt/conda/envs/priorit/bin:$PATH

COPY . /opt/priorit
RUN pip install --no-cache-dir /opt/priorit

# The priorit-prokka environment, with prokka, BLAST and HMMER.
RUN priorit setup \
    && conda clean -afy

# The model and HMM profiles are not part of the image: mount their directory at /data.
ENV PRIORIT_DATA_DIR=/data
VOLUME /data
WORKDIR /work

ENTRYPOINT ["priorit"]
CMD ["--help"]
