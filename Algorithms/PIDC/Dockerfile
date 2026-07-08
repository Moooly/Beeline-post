# FROM julia:1.1.0-stretch
# FROM julia:1.6.0-buster
FROM julia:1.10.10-trixie

LABEL maintainer="Aditya Pratapa <adyprat@vt.edu>"

USER root

WORKDIR /
COPY installPackages.jl /

# Julia libs we want

RUN julia installPackages.jl

COPY runPIDC.jl /

# Build a system image with NetworkInference/LightGraphs precompiled so PIDC no
# longer pays Julia's JIT "time to first run" (tens of seconds) on every
# container start. A C compiler is required to link the sysimage.
RUN apt-get update && apt-get install -y build-essential
COPY precompile_pidc.jl /
RUN julia -e 'using Pkg; Pkg.add("PackageCompiler")'
RUN julia -e 'using PackageCompiler; create_sysimage([:NetworkInference, :LightGraphs]; sysimage_path="/pidc_sysimage.so", precompile_execution_file="/precompile_pidc.jl")'

RUN apt-get update && apt-get install -y time
