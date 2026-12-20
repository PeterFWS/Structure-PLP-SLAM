---
venue: ICRA
year: 2023
repo: PeterFWS__Structure-PLP-SLAM
url: https://github.com/PeterFWS/Structure-PLP-SLAM
commit: f111f54
paper: "Structure PLP-SLAM: Efficient Sparse Mapping and Localization using Point, Line and Plane for Monocular, RGB-D and Stereo Cameras"
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh
base_image: ubuntu:24.04
gpu_required: "no"
data: downloaded TUM RGB-D fr3_structure_texture_far (521 MB) and fr1_xyz (0.46 GB)
demo: point+line SLAM (monocular and RGB-D, 2 runs each) on TUM RGB-D, headless, keyframe ATE RMSE with evo against Tables II and IV (PASS if at most 2x the paper)
run_command: docker build -t osrr/peterfws__structure-plp-slam:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/peterfws__structure-plp-slam:demo
result: partial
result_detail: "point+line keyframe ATE RMSE matches the paper: fr3_st_tex_far mono 1.05/1.03 cm (Table II 1.05), RGB-D 1.02/0.76 cm (Table IV 0.98); fr1_xyz mono 1.07/1.20 cm (1.09), RGB-D 1.13/0.93 cm (1.10); plane (PLP) columns not run: segmentation masks only on a OneDrive share that needs a login"
fixes: Eigen 3.4.1 from source (Ubuntu Eigen 3.4.0 + upstream -ffast-math gives Quaterniond(identity)=(0,0,0,0.707), ATE 2-3 cm and frame trajectories off by metres); OpenCV 3.4.16 from source (CV_INTER_LINEAR removed in OpenCV 4) with -Werror=address dropped and -include cstdint for GCC 13; bundled spdlog 1.3.1 edited upstream to fmt::detail, built with SPDLOG_FMT_EXTERNAL against system fmt 9 header-only; g2o pinned to the 2026-07-12 commit named in the README; DBoW2 from shinsumicco/DBoW2 (authors' OneDrive copy needs a login); viewer off; working dir with src/PLPSLAM symlink for the hard-coded yaml path
image_size: 1.36 GB
build_minutes: 11
work_minutes: 85
date: "2026-12-20"
---

## Summary

Structure PLP-SLAM (OpenVSLAM extended with line segments and CNN-segmented planes) builds on
Ubuntu 24.04 in Docker, headless (no Pangolin), with 3 compile jobs, and runs as a non-root user
with `--cpus=3` and no GPU. The demo runs the paper's point+line SLAM on two TUM RGB-D sequences in
monocular and RGB-D mode and evaluates the keyframe trajectory with evo, the tool the README uses.
All 8 runs come within 0.25 cm of the paper's "Ours: point + line" column of Table II (monocular)
and Table IV (RGB-D).

The plane part (the "P" of PLP and the "full" columns) was not run: it needs the authors'
PlaneRecNet instance masks, which are published only on a OneDrive share that refuses
unauthenticated downloads (HTTP 403/401). Hence `partial`.

The main replication finding: built with Ubuntu 24.04's Eigen 3.4.0, the upstream Release flags
(`-O3 -ffast-math`) make `Eigen::Quaterniond(Matrix3d::Identity())` return (0, 0, 0, 0.707). This
corrupts every rotation-to-quaternion conversion (g2o `SE3Quat`/`Sim3`, trajectory output). The
SLAM still runs, but the ATE is 2 to 3 times the paper's and the frame trajectory is off by metres.
Eigen 3.4.1, the version the README says was tested, fixes it.

## Repository

- Single commit `f111f54` (2026-07-27), a cleaned-up release of the ICRA 2023 code, built on
  OpenVSLAM of early 2021. C++17, CMake.
- Dependencies (README): Ubuntu 24.04, OpenCV 3.4.16, g2o (commit of 12 July 2026), Eigen 3.4.1,
  DBoW2 from a OneDrive link. The ORB vocabulary is bundled (`orb_vocab/orb_vocab.dbow2`, 44 MB).
  The LBD line descriptor is bundled (`src/PLPSLAM/feature/line_descriptor`). The README says
  ROS and Docker are not supported or tested.
- Executables (`example/CMakeLists.txt`): points only (`run_tum_rgbd_slam`, ...), point+line
  (`run_*_with_line`), point+line+plane (`run_slam_planeSeg`, `run_euroc_slam_planeSeg`), and
  re-localization (`run_image_localization_point_line`).
- No training: PlaneRecNet segmentation is done offline, and the authors distribute the masks.
  No deep-learning code in this repo.

## Steps

1. **Paper.** arXiv 2207.06058v3 → `pdftotext`. Target: Table II (monocular, TUM RGB-D) and
   Table IV (RGB-D, TUM RGB-D), column "Ours: point + line" (the third "Ours" column; the first is
   full = point+line+plane+normal, the second point+line+plane). The values for
   fr3_structure_texture_far are 1.05 cm (mono) and 0.98 cm (RGB-D); for fr1_xyz, 1.09 cm and
   1.10 cm. Metric: ATE RMSE [cm].
2. **Pass criterion, written before the first run:** every run's keyframe-trajectory ATE RMSE is
   at most 2x the paper value. Monocular uses Sim(3) alignment (`evo_ape -as`); RGB-D uses SE(3)
   (`-a`). Two runs per mode. The criterion did not change during the replication.
3. **Data.** TUM fr3_structure_texture_far downloaded from cvg.cit.tum.de (520,806,553 bytes).
   fr1_xyz downloaded from TUM (cvg.cit.tum.de) as well. KITTI is not used.
   EuRoC and ICL-NUIM were not run, to stay within the time box. The OneDrive share
   (`1drv.ms/u/s!Atj7rBR0X5zagZwcFs1oIqXeV5r4Cw`, the masks and DBoW2) answers 403 to direct
   download and `{"error":{"code":"unauthenticated"}}` to the OneDrive shares API. No login was
   attempted.
4. **Dockerfile v1** (Ubuntu 24.04, apt OpenCV 4.6 and Eigen 3.4.0; g2o `34013227eeba` from
   source; DBoW2 `shinsumicco/DBoW2@e8cc74d`, the OpenVSLAM fork with the `loadFromBinaryFile` API
   the code calls; evo 1.38.3 in a venv). The build failed in the bundled spdlog:
   `spdlog/details/fmt_helper.h:52:39: error: 'fmt::detail' has not been declared`. Upstream edited
   the bundled spdlog 1.3.1 to call `fmt::detail::count_digits` (fmt ≥ 7), but the bundled fmt is
   5.3. Fix: `-DSPDLOG_FMT_EXTERNAL -DFMT_HEADER_ONLY` with the system `libfmt-dev` (9.1), passed in
   both `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS`, because the top-level CMakeLists overwrites the CXX
   flags with the C flags.
5. Next error: `line_extractor.cc:103:66: error: 'CV_INTER_LINEAR' was not declared` (an OpenCV 3
   C-API constant). Fix: OpenCV 3.4.16 from source, as the README states (minimal modules, no GUI
   or video backends). GCC 13 needs two more changes for this release: drop OpenCV's own
   `-Werror=address` (`persistence_base64.cpp:167` error) and add `-include cstdint`.
6. The build succeeded (see the run logs). **First demo run: FAIL.** Keyframe ATE: mono 2.15 / 2.92 cm,
   RGB-D 2.55 / 2.76 cm. All-frame ATE: 152 / 154 cm (mono), 276 / 250 cm (RGB-D).
   The saved quaternions had norms from 0.707 to 1.0, and the first pose (identity) was written as
   `0 0 0 0.707`. In the frame trajectory, positions of some frames were sign-flipped against the
   keyframes (t = 13.7 s: keyframe (2.37, 0.21, −0.53), frame (−2.19, −0.18, 0.28)).
7. Diagnosis with a 10-line test program in the image:
   `Eigen::Quaterniond(Matrix4d::Identity().inverse().block<3,3>(0,0))` prints `0 0 0 1` with
   `-O3`, but `0 0 0 0.707107` with `-O3 -ffast-math` (Eigen 3.4.0, GCC 13.3). With Eigen 3.4.1 it
   prints `0 0 0 1` under both flags. Upstream's `CMakeLists.txt` adds `-O3 -ffast-math` for
   Release, so the whole library (including the inline g2o `SE3Quat`/`Sim3` code) was affected.
   Fix: Eigen 3.4.1 from the GitLab tag (the README's tested version), installed before
   OpenCV, g2o and DBoW2; `libeigen3-dev` removed. Full rebuild: 11 min.
8. **Second demo run: PASS.** All quaternions have unit norm. Extra run on fr1_xyz with
   the `*_1.yaml` configs and the paper values 1.09 / 1.10 cm: PASS.
9. Points-only baseline (`run_tum_rgbd_slam`, same build, one run per mode on
   fr3_structure_texture_far): keyframe ATE 0.85 cm (mono) and 1.08 cm (RGB-D); all frames 1.23 cm
   and 1.11 cm. On this well-textured sequence, lines neither help nor
   hurt noticeably. The paper also shows no clear point-vs-line gap on TUM, and it reports the
   points-only variant of its own system nowhere.

Constraints: every container ran with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`. All compiles use
`-j3` (`MAKEFLAGS=-j3` plus `cmake --build -j3`). The GPU was not used. The demo runs as the
non-root user `slam`.

## Result

From the run logs, second demo run (fr3_structure_texture_far, default `docker run`):

```
[demo] mono run 1: frames tracked 916/938, keyframes 26, ATE RMSE keyframes 1.05 cm, all frames 1.58 cm (paper 1.05 cm, limit 2.10 cm)
[demo] mono run 2: frames tracked 917/938, keyframes 26, ATE RMSE keyframes 1.03 cm, all frames 1.07 cm (paper 1.05 cm, limit 2.10 cm)
[demo] rgbd run 1: frames tracked 938/938, keyframes 47, ATE RMSE keyframes 1.02 cm, all frames 1.10 cm (paper 0.98 cm, limit 1.96 cm)
[demo] rgbd run 2: frames tracked 938/938, keyframes 46, ATE RMSE keyframes 0.76 cm, all frames 0.90 cm (paper 0.98 cm, limit 1.96 cm)
[demo] RESULT: PASS (keyframe ATE RMSE: mono#1=1.05cm mono#2=1.03cm rgbd#1=1.02cm rgbd#2=0.76cm; paper mono 1.05 cm, RGB-D 0.98 cm)
```

fr1_xyz run:

```
[demo] mono run 1: frames tracked 767/798, keyframes 31, ATE RMSE keyframes 1.07 cm, all frames 0.99 cm (paper 1.09 cm, limit 2.18 cm)
[demo] mono run 2: frames tracked 750/798, keyframes 30, ATE RMSE keyframes 1.20 cm, all frames 1.24 cm (paper 1.09 cm, limit 2.18 cm)
[demo] rgbd run 1: frames tracked 798/798, keyframes 43, ATE RMSE keyframes 1.13 cm, all frames 0.98 cm (paper 1.10 cm, limit 2.20 cm)
[demo] rgbd run 2: frames tracked 798/798, keyframes 41, ATE RMSE keyframes 0.93 cm, all frames 0.98 cm (paper 1.10 cm, limit 2.20 cm)
[demo] RESULT: PASS (keyframe ATE RMSE: mono#1=1.07cm mono#2=1.20cm rgbd#1=1.13cm rgbd#2=0.93cm; paper mono 1.09 cm, RGB-D 1.10 cm)
```

| Sequence / mode | Paper (point + line), ATE RMSE [cm] | Ours keyframes, run 1 / run 2 [cm] | Ours all frames [cm] | Points-only baseline (keyframes / all) [cm] |
| --- | --- | --- | --- | --- |
| fr3 st tex far, mono (Sim3) | 1.05 (Table II) | 1.05 / 1.03 | 1.58 / 1.07 | 0.85 / 1.23 |
| fr3 st tex far, RGB-D (SE3) | 0.98 (Table IV) | 1.02 / 0.76 | 1.10 / 0.90 | 1.08 / 1.11 |
| fr1 xyz, mono (Sim3) | 1.09 (Table II) | 1.07 / 1.20 | 0.99 / 1.24 | - |
| fr1 xyz, RGB-D (SE3) | 1.10 (Table IV) | 1.13 / 0.93 | 0.98 / 0.98 | - |
| (Eigen 3.4.0 build) fr3 st tex far mono / RGB-D | 1.05 / 0.98 | 2.15 / 2.92, 2.55 / 2.76 | 152 / 154, 276 / 250 | - |

Median tracking time: 21 ms per frame (mono) and 24 ms per frame (RGB-D) on 3 CPUs (second demo run).
Monocular initialization succeeded with a homography each time. In mono, 21 to 22 of 938 frames
were untracked at the start, before initialization.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/PeterFWS__Structure-PLP-SLAM.git
cd PeterFWS__Structure-PLP-SLAM
docker build --progress=plain -t osrr/peterfws__structure-plp-slam:demo .
# <data> must be writable by uid 1001 the first time (the demo downloads the 520 MB sequence),
# or contain rgbd_dataset_freiburg3_structure_texture_far already (then it can be mounted :ro)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data \
    osrr/peterfws__structure-plp-slam:demo
# keep the trajectories: add -v <out>:/out -e OUT_DIR=/out
# fr1_xyz:
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data \
    -e SEQ=rgbd_dataset_freiburg1_xyz \
    -e MONO_CFG=/opt/plpslam/example/tum_rgbd/TUM_RGBD_mono_1.yaml \
    -e RGBD_CFG=/opt/plpslam/example/tum_rgbd/TUM_RGBD_rgbd_1.yaml \
    -e PAPER_MONO=1.09 -e PAPER_RGBD=1.10 osrr/peterfws__structure-plp-slam:demo
```

## Limitations / notes

- **Planes not reproduced.** The point+line+plane and full columns (and plane reconstruction,
  Graph-Cut RANSAC, `run_slam_planeSeg`) need the authors' PlaneRecNet masks. They are only on a
  OneDrive share that needs a browser login. Generating them with PlaneRecNet (pretrained
  inference) is possible in principle, but it is a separate repo and was out of the time box.
  Re-localization (Fig. 5), EuRoC stereo and ICL-NUIM were not run. KITTI needs registration and
  was skipped.
- **DBoW2** comes from `shinsumicco/DBoW2`, not from the authors' OneDrive copy. It loads the
  bundled vocabulary, and loop/relocalization code paths use it. Is it byte-identical to the
  authors' version? Not checked.
- Two runs per configuration. The paper averages 5 runs (stated for Table I). RGB-D varies between
  runs (0.76 vs 1.02 cm).
- The criterion uses the keyframe trajectory (the README's evo example uses
  `keyframe_trajectory.txt`). The paper does not say which trajectory it evaluates. All-frame
  values are reported too, and they also pass.
- Eigen 3.4.0 + `-ffast-math` miscomputes the quaternion. The upstream README already names Eigen
  3.4.1. On a stock Ubuntu 24.04 (Eigen 3.4.0) the system silently produces degraded results,
  which is worth telling upstream.
- The upstream CMake always adds `-mtune=native`; `-march=native` is OFF in this image. With
  `-DUSE_PANGOLIN_VIEWER=OFF` there is no viewer, and the examples run headless without code
  changes.
- No upstream file was modified. The plane mode reads `./src/PLPSLAM/planar_mapping_parameters.yaml`
  relative to the working directory, so the demo links `src/PLPSLAM` into each run's directory.

## Reviewer note (2026-12-20)
- **Checks:**
  - The first demo run FAILs with Ubuntu's Eigen 3.4.0 (keyframe ATE 2.15-2.92 cm).
  - The second demo run and the fr1_xyz run PASS after the switch to Eigen 3.4.1, the version README.md:89 says was tested. The criterion was not changed.
  - README.md:88 names the 12 July 2026 g2o commit.
- **Partial is right:**
  - The point+line ATE matches Tables II/IV within 0.25 cm.
  - The plane (PLP) columns, which give the paper its title, were not run: the PlaneRecNet masks are on a OneDrive share that needs a login.
  - EuRoC, ICL-NUIM and relocalization were not run, and there were 2 runs per configuration instead of 5.
- **For upstream:** the Eigen 3.4.0 + -ffast-math quaternion issue is a useful finding. Present it as an observation tied to that Eigen version.
