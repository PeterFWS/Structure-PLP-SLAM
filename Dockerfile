# Structure PLP-SLAM (ICRA 2023): headless build (no Pangolin viewer) on Ubuntu 24.04,
# the OS the authors report testing on.
#
# Build (at most 3 parallel compile jobs):
#   docker build --progress=plain -t osrr/peterfws__structure-plp-slam:demo .
#
# Demo: point+line SLAM (monocular and RGB-D) on TUM RGB-D fr3_structure_texture_far,
# ATE RMSE computed with evo and compared with Tables II and IV of the paper.
# The sequence (520 MB) is downloaded into /data if it is not already there:
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#       -v <data>:/data osrr/peterfws__structure-plp-slam:demo
# Options (environment): SEQ=<TUM sequence name>, MODES="mono rgbd", RUNS=<n>,
#   OUT_DIR=<dir for trajectories>, MONO_CFG / RGBD_CFG=<config yaml>.
#
# Other binaries are in /opt/plpslam/build (run_euroc_slam_with_line, run_slam_planeSeg, ...).
# Plane SLAM needs the authors' segmentation masks (OneDrive link in the README).

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    MAKEFLAGS=-j3

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl \
        libyaml-cpp-dev libpng-dev libjpeg-dev libtiff-dev \
        libsuitesparse-dev liblapack-dev libblas-dev libfmt-dev \
        python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Eigen 3.4.1, the version the README says was tested. Ubuntu 24.04's Eigen 3.4.0 together with
# the -ffast-math of the upstream Release flags turns Quaterniond(identity) into (0,0,0,0.707):
# corrupted rotations in g2o SE3Quat/Sim3 and in the saved trajectories.
ARG EIGEN_VERSION=3.4.1
RUN curl -fsSL https://gitlab.com/libeigen/eigen/-/archive/${EIGEN_VERSION}/eigen-${EIGEN_VERSION}.tar.gz | tar xz -C /tmp \
    && cmake -S /tmp/eigen-${EIGEN_VERSION} -B /tmp/eigen-build -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF \
    && cmake --install /tmp/eigen-build && rm -rf /tmp/eigen-${EIGEN_VERSION} /tmp/eigen-build

# OpenCV 3.4.16, the version the README says was tested (the code uses OpenCV 3 C-API
# constants such as CV_INTER_LINEAR that OpenCV 4 removed). Minimal module set, no GUI backends;
# GCC 13 needs its -Werror=address dropped and <cstdint> to compile this 2021 release.
ARG OPENCV_VERSION=3.4.16
RUN curl -fsSL https://github.com/opencv/opencv/archive/refs/tags/${OPENCV_VERSION}.tar.gz | tar xz -C /tmp \
    && sed -i '/-Werror=address/d' /tmp/opencv-${OPENCV_VERSION}/cmake/OpenCVCompilerOptions.cmake \
    && cmake -S /tmp/opencv-${OPENCV_VERSION} -B /tmp/opencv-build -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_LIST=core,imgproc,imgcodecs,videoio,highgui,features2d,flann,calib3d \
        -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
        -DBUILD_opencv_apps=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF \
        -DBUILD_JAVA=OFF -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF \
        -DWITH_V4L=OFF -DWITH_1394=OFF -DWITH_OPENCL=OFF -DWITH_CUDA=OFF -DWITH_IPP=OFF \
        -DWITH_ITT=OFF -DWITH_OPENEXR=OFF -DWITH_WEBP=OFF -DWITH_JASPER=OFF -DWITH_PROTOBUF=OFF \
        -DCPU_DISPATCH= -DCMAKE_CXX_FLAGS="-include cstdint" \
    && cmake --build /tmp/opencv-build -j3 && cmake --install /tmp/opencv-build \
    && rm -rf /tmp/opencv-${OPENCV_VERSION} /tmp/opencv-build && ldconfig

# g2o: the README says a commit of 12 July 2026 was tested
ARG G2O_COMMIT=34013227eeba
RUN git clone https://github.com/RainerKuemmerle/g2o.git /tmp/g2o \
    && git -C /tmp/g2o checkout ${G2O_COMMIT} \
    && cmake -S /tmp/g2o -B /tmp/g2o/build -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON -DG2O_BUILD_APPS=OFF -DG2O_BUILD_EXAMPLES=OFF \
        -DG2O_USE_OPENGL=OFF -DG2O_USE_CSPARSE=ON -DG2O_USE_CHOLMOD=OFF \
        -DBUILD_TESTING=OFF -DG2O_BUILD_BENCHMARKS=OFF \
    && cmake --build /tmp/g2o/build -j3 && cmake --install /tmp/g2o/build \
    && rm -rf /tmp/g2o

# DBoW2: the OpenVSLAM fork (loadFromBinaryFile API used by the code); the authors'
# OneDrive copy cannot be downloaded without a browser login.
ARG DBOW2_COMMIT=e8cc74d24705d0ad61b68df4e1086d1deff67136
RUN git clone https://github.com/shinsumicco/DBoW2.git /tmp/DBoW2 \
    && git -C /tmp/DBoW2 checkout ${DBOW2_COMMIT} \
    && cmake -S /tmp/DBoW2 -B /tmp/DBoW2/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /tmp/DBoW2/build -j3 && cmake --install /tmp/DBoW2/build \
    && rm -rf /tmp/DBoW2 && ldconfig

# evo for ATE evaluation (the tool named in the README)
RUN python3 -m venv /opt/evo && /opt/evo/bin/pip install --no-cache-dir "evo==1.38.3" \
    && ln -s /opt/evo/bin/evo_ape /usr/local/bin/evo_ape

COPY . /opt/plpslam
WORKDIR /opt/plpslam

# The bundled spdlog 1.3.1 was edited upstream to call fmt::detail (fmt >= 7), which its own
# bundled fmt 5.3 lacks: build it against the system fmt 9 (header-only) instead.
# The top-level CMakeLists copies CMAKE_C_FLAGS into CMAKE_CXX_FLAGS, so set both.
ARG FMT_FLAGS="-DSPDLOG_FMT_EXTERNAL -DFMT_HEADER_ONLY"
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="${FMT_FLAGS}" -DCMAKE_CXX_FLAGS="${FMT_FLAGS}" \
        -DBUILD_WITH_MARCH_NATIVE=OFF -DUSE_PANGOLIN_VIEWER=OFF \
        -DUSE_SOCKET_PUBLISHER=OFF -DUSE_STACK_TRACE_LOGGER=OFF \
        -DBOW_FRAMEWORK=DBoW2 -DBUILD_TESTS=OFF \
    && cmake --build build -j3 \
    && chmod +x docker/run_demo.sh

RUN useradd -m -u 1001 slam && mkdir -p /data && chown slam /data
USER slam
ENV MPLBACKEND=Agg
CMD ["/opt/plpslam/docker/run_demo.sh"]
