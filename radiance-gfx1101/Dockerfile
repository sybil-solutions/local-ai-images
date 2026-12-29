# Build only the RDNA3 plugin and its numerical test for Navi 32.
FROM docker.io/rocm/dev-ubuntu-24.04:7.2.1@sha256:fe29799baf7b8db986a707110c15579dc0fb6e39d48973fbb82dfc33a0c7e179 AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ ninja-build patch \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# Radiance v2.14.0
ADD --checksum=sha256:8e380dd8b1eb255b4ff3d11f38f77defbf64cf81b016ac9a379a357beedaca94 https://git.stilldeadco.de/radiance/radiance-ro/archive/9de96b5faed138c869a36611e8f269d229454c4c.tar.gz /tmp/radiance.tar.gz
COPY gfx1101.patch /tmp/
RUN tar -xzf /tmp/radiance.tar.gz --strip-components=1 \
    && patch -p1 --fuzz=0 < /tmp/gfx1101.patch \
    && cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DRAD_WITH_HIP=ON -DRAD_WITH_FFMPEG=OFF -DRAD_BUILD_TESTS=OFF -DRAD_HIP_RPATH=OFF \
       -DRAD_GPU_TARGETS=gfx1101 -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
       -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
       -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm \
    && cmake --build /build --parallel 4 --target libr3d r3d_selftest

FROM docker.io/stilldeadcode/radiance:2.14.0@sha256:4ffffc0fc6415aedb17a276ee1eb28c2e49bb73b7756714040c02ae59ef571b2
COPY --from=build /build/radiance_home/kernels/libr3d.so /opt/radiance/share/radiance/kernels/libr3d.so
COPY --from=build /build/bin/r3d_selftest /opt/radiance/bin/r3d_selftest
COPY qwen4.yaml /etc/radiance/qwen4.yaml
RUN ["radiance", "--config", "/etc/radiance/qwen4.yaml", "--check"]
CMD ["--config", "/etc/radiance/qwen4.yaml"]
