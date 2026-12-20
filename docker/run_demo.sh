#!/usr/bin/env bash
# Headless Structure PLP-SLAM demo: point+line SLAM on a TUM RGB-D sequence,
# ATE RMSE of the keyframe trajectory against ground truth (evo), compared with the paper.
#   Monocular: Table II, column "Ours: point + line" (Sim(3) alignment).
#   RGB-D:     Table IV, column "Ours: point + line" (SE(3) alignment).
# PASS when every run's keyframe ATE RMSE is at most 2x the paper's value.
set -uo pipefail

REPO=/opt/plpslam
SEQ=${SEQ:-rgbd_dataset_freiburg3_structure_texture_far}
DATA_DIR=${DATA_DIR:-/data}
MODES=${MODES:-"mono rgbd"}
RUNS=${RUNS:-2}
TIMEOUT_S=${TIMEOUT_S:-1800}
MONO_CFG=${MONO_CFG:-$REPO/example/tum_rgbd/TUM_RGBD_mono_3.yaml}
RGBD_CFG=${RGBD_CFG:-$REPO/example/tum_rgbd/TUM_RGBD_rgbd_3.yaml}
OUT_DIR=${OUT_DIR:-$(mktemp -d)}
# paper values [cm] for fr3_structure_texture_far (Table II / Table IV, point + line)
PAPER_MONO=${PAPER_MONO:-1.05}
PAPER_RGBD=${PAPER_RGBD:-0.98}

SEQ_DIR=$DATA_DIR/$SEQ
if [ ! -f "$SEQ_DIR/rgb.txt" ]; then
    fr=$(echo "$SEQ" | sed -n 's/.*\(freiburg[0-9]\).*/\1/p')
    echo "[demo] downloading $SEQ ..."
    curl -fsSL "https://cvg.cit.tum.de/rgbd/dataset/$fr/$SEQ.tgz" | tar xz -C "$DATA_DIR" || {
        echo "[demo] RESULT: FAIL (could not download $SEQ)"; exit 1; }
fi

echo "[demo] sequence: $SEQ  modes: $MODES  runs: $RUNS  output: $OUT_DIR"
n_rgb=$(grep -vc '^#' "$SEQ_DIR/rgb.txt")
status=PASS
summary=""

for mode in $MODES; do
    if [ "$mode" = mono ]; then cfg=$MONO_CFG; align="-as"; paper=$PAPER_MONO
    else cfg=$RGBD_CFG; align="-a"; paper=$PAPER_RGBD; fi
    limit=$(awk -v p="$paper" 'BEGIN{printf "%.2f", 2*p}')
    for run in $(seq 1 "$RUNS"); do
        wd=$OUT_DIR/${mode}_run$run
        mkdir -p "$wd/src"
        ln -sfn "$REPO/src/PLPSLAM" "$wd/src/PLPSLAM"   # code reads ./src/PLPSLAM/*.yaml
        echo "[demo] === $mode run $run ==="
        ( cd "$wd" && timeout "$TIMEOUT_S" "$REPO/build/run_tum_rgbd_slam_with_line" \
            -v "$REPO/orb_vocab/orb_vocab.dbow2" -d "$SEQ_DIR" -c "$cfg" \
            --no-sleep --auto-term --eval-log ) > "$wd/slam.log" 2>&1
        rc=$?
        grep -E "tracking time|initialization succeeded|tracking lost|loop" "$wd/slam.log" | tail -n 8
        if [ $rc -ne 0 ] || [ ! -s "$wd/keyframe_trajectory.txt" ]; then
            echo "[demo] $mode run $run: SLAM exit code $rc, no trajectory"
            status=FAIL; summary="$summary $mode#$run=crash"; continue
        fi
        n_fr=$(wc -l < "$wd/frame_trajectory.txt")
        n_kf=$(wc -l < "$wd/keyframe_trajectory.txt")
        kf=$(evo_ape tum "$SEQ_DIR/groundtruth.txt" "$wd/keyframe_trajectory.txt" $align --no_warnings 2>&1 \
             | awk '$1=="rmse"{printf "%.2f", 100*$2}')
        fr=$(evo_ape tum "$SEQ_DIR/groundtruth.txt" "$wd/frame_trajectory.txt" $align --no_warnings 2>&1 \
             | awk '$1=="rmse"{printf "%.2f", 100*$2}')
        echo "[demo] $mode run $run: frames tracked $n_fr/$n_rgb, keyframes $n_kf," \
             "ATE RMSE keyframes ${kf:-NA} cm, all frames ${fr:-NA} cm (paper $paper cm, limit $limit cm)"
        if [ -z "$kf" ] || awk -v a="$kf" -v l="$limit" 'BEGIN{exit !(a>l)}'; then status=FAIL; fi
        summary="$summary $mode#$run=${kf:-NA}cm"
    done
done

echo "[demo] RESULT: $status (keyframe ATE RMSE:$summary; paper mono $PAPER_MONO cm, RGB-D $PAPER_RGBD cm)"
[ "$status" = PASS ]
