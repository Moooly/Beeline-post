FROM r-base:4.2.2

LABEL maintainer="Aditya Pratapa <adyprat@vt.edu>"

USER root

WORKDIR /

# Replace R's slow reference BLAS with multi-threaded OpenBLAS. Installing the
# package registers it as the higher-priority libblas.so.3 provider, so Debian's
# update-alternatives auto mode selects it. Numerical results are unchanged; the
# pcor() matrix inversion (O(genes^3)) becomes multi-threaded and vectorized.
RUN apt-get update && apt-get install -y libopenblas0-pthread

RUN R -e "install.packages('ppcor', repos='https://cloud.r-project.org', dependencies=TRUE)"

COPY runPPCOR.R /

RUN mkdir data/

RUN apt-get update -o Acquire::AllowInsecureRepositories=true \
    && apt-get install -y --allow-unauthenticated debian-archive-keyring \
    && apt-get update \
    && apt-get install -y time
