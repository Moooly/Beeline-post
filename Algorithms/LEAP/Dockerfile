FROM r-base:4.2.2

LABEL maintainer="Aditya Pratapa <adyprat@vt.edu>"

USER root

WORKDIR /

# Multi-threaded OpenBLAS as R's default BLAS (auto-selected via alternatives).
# Numerical results are unchanged; LEAP's lagged correlation algebra speeds up.
RUN apt-get update && apt-get install -y libopenblas0-pthread

RUN R -e "install.packages('https://cran.r-project.org/src/contrib/Archive/LEAP/LEAP_0.2.tar.gz', type = 'source')"

COPY runLeap.R /

RUN mkdir data/

RUN apt-get update -o Acquire::AllowInsecureRepositories=true \
    && apt-get install -y --allow-unauthenticated debian-archive-keyring \
    && apt-get update \
    && apt-get install -y time
