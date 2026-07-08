FROM r-base:3.5.3

LABEL maintainer="Aditya Pratapa <adyprat@vt.edu>"

USER root

WORKDIR /

RUN apt-get update && apt-get install -y git

# Multi-threaded OpenBLAS as R's default BLAS (auto-selected via alternatives).
# This base image is older Debian, where the package is named libopenblas-base.
# Numerical results are unchanged; BTR's matrix operations speed up.
RUN apt-get update && apt-get install -y libopenblas-base

RUN apt-get install time

RUN R -e "install.packages(c('Rcpp', 'foreach', 'doParallel', 'poweRlaw', 'diptest', 'igraph', 'infotheo', 'entropy'))"

RUN R -e "install.packages('https://cran.r-project.org/src/contrib/BTR_1.2.4.tar.gz', type = 'source', dependencies = TRUE)"

RUN mkdir data/

WORKDIR /data/

COPY runBTR.R /data/runBTR.R
