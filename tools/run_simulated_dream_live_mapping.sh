#!/usr/bin/env bash
set -euo pipefail

DREAM_ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
SIM_ROOT="${SIM_ROOT:-$DREAM_ROOT/simulated data}"

TEST_ID=""
SCENE="hotel_suite_large"
INSTRUCTION=""
TARGET_QUERY=""
NUM_FRAMES=200
IMAGE_HEIGHT=240
IMAGE_WIDTH=424
CAMERA_HEIGHT=1.25
PITCH_DEG=-8.0
SEED=7
MAX_DEPTH=3.5
TRAJECTORY_MODE="robot_explore"
ROBOT_MODEL="fetch"
ROBOT_CAMERA_FORWARD_OFFSET=0.35
ROBOT_CAMERA_LATERAL_OFFSET=0.0
ROBOT_CAMERA_LOOK_AHEAD=2.0
ROBOT_MIN_PATH_DISTANCE=4.0
ROBOT_PATH_ATTEMPTS=25
EXPLORE_NUM_GOALS=12
EXPLORE_GOAL_CANDIDATES=32
EXPLORE_MIN_GOAL_DISTANCE=2.0
MOTION_STEPS_PER_FRAME=10
MOTION_STEP_DELAY=0.03
QUICK_LOAD=0
OPEN_RERUN=1
RERUN_VIEWER="browser"
RERUN_GRPC_PORT=0
RERUN_WEB_PORT=0
SHOW_OPENCV=1
STOP_ON_FOUND=1
KEEP_GUI_ON_FOUND=1
SEARCH_MODE="feature"
FOUND_SIMILARITY_THRESHOLD=0.10
FOUND_MIN_FRAMES=3
FOUND_MIN_SEMANTIC_POINTS=100
FOUND_CHECK_EVERY=1
QUERIES="bed,door,desk,toilet,shelf,chair,table,computer"

usage() {
  cat <<'EOF'
Usage:
  bash tools/run_simulated_dream_live_mapping.sh [options]

Purpose:
  Start two processes at the same time:
    1. dream env: watch completed OmniGibson RGB-D frames and update DREAM SparseVoxelMap live.
    2. isaacsim51 env: open OmniGibson GUI and move the robot along robot_path / robot_explore.

Options:
  --test-id NAME                 Test folder name, e.g. test7. Auto-increments if omitted.
  --scene NAME                   OmniGibson scene. Default: hotel_suite_large
  --instruction TEXT             English instruction. If omitted, prompt before starting.
  --target-query TEXT            Optional explicit object query used for stop-on-found.
  --num-frames N                 Stop after N RGB-D frames. Default: 200
  --image-height N               Capture and mapping height. Default: 240
  --image-width N                Capture and mapping width. Default: 424
  --camera-height M              Camera z offset in robot base frame. Default: 1.25
  --trajectory-mode MODE         robot_explore or robot_path. Default: robot_explore
  --robot-model MODEL            OmniGibson robot model. Default: fetch. Valid local models: fetch, freight, husky, locobot, turtlebot
  --explore-num-goals N          robot_explore sampled goals. Default: 12
  --explore-goal-candidates N    Candidates per exploration goal. Default: 32
  --explore-min-goal-distance M  Min distance between exploration goals. Default: 2.0
  --motion-steps-per-frame N     GUI interpolation steps between captured frames. Default: 10
  --motion-step-delay SEC        Delay between GUI interpolation steps. Default: 0.03
  --queries CSV                  End-of-run quick text queries.
  --quick-load                   Load structure-only scene for smoke tests.
  --rerun-viewer MODE            browser or native. Default: browser
  --rerun-grpc-port N            Rerun gRPC port. Default: 0 auto-selects a free port.
  --rerun-web-port N             Rerun web viewer port. Default: 0 auto-selects a free port.
  --search-mode MODE             feature or dream. Default: feature
  --found-similarity-threshold S Stop if best target similarity >= S. Default: 0.10
  --found-min-frames N           Start checking after N frames. Default: 3
  --found-min-semantic-points N  Start checking after N semantic points. Default: 100
  --found-check-every N          Check target every N frames. Default: 1
  --no-stop-on-found             Run until --num-frames even if target is found.
  --close-on-found               Close scripts normally after target is found.
  --no-rerun                     Do not open Rerun browser viewer.
  --no-opencv                    Do not open OpenCV live map window.
  -h, --help                     Show this help.

Output:
  $DREAM_ROOT/simulated data/testN/
    01_live_sim_capture/
    02_live_dream_mapping/
    logs/
    test_summary.json
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --test-id) TEST_ID="$2"; shift 2 ;;
    --scene) SCENE="$2"; shift 2 ;;
    --instruction) INSTRUCTION="$2"; shift 2 ;;
    --target-query) TARGET_QUERY="$2"; shift 2 ;;
    --num-frames) NUM_FRAMES="$2"; shift 2 ;;
    --image-height) IMAGE_HEIGHT="$2"; shift 2 ;;
    --image-width) IMAGE_WIDTH="$2"; shift 2 ;;
    --camera-height) CAMERA_HEIGHT="$2"; shift 2 ;;
    --trajectory-mode) TRAJECTORY_MODE="$2"; shift 2 ;;
    --robot-model) ROBOT_MODEL="$2"; shift 2 ;;
    --robot-camera-forward-offset) ROBOT_CAMERA_FORWARD_OFFSET="$2"; shift 2 ;;
    --robot-camera-lateral-offset) ROBOT_CAMERA_LATERAL_OFFSET="$2"; shift 2 ;;
    --robot-camera-look-ahead) ROBOT_CAMERA_LOOK_AHEAD="$2"; shift 2 ;;
    --robot-min-path-distance) ROBOT_MIN_PATH_DISTANCE="$2"; shift 2 ;;
    --robot-path-attempts) ROBOT_PATH_ATTEMPTS="$2"; shift 2 ;;
    --explore-num-goals) EXPLORE_NUM_GOALS="$2"; shift 2 ;;
    --explore-goal-candidates) EXPLORE_GOAL_CANDIDATES="$2"; shift 2 ;;
    --explore-min-goal-distance) EXPLORE_MIN_GOAL_DISTANCE="$2"; shift 2 ;;
    --motion-steps-per-frame) MOTION_STEPS_PER_FRAME="$2"; shift 2 ;;
    --motion-step-delay) MOTION_STEP_DELAY="$2"; shift 2 ;;
    --queries) QUERIES="$2"; shift 2 ;;
    --rerun-viewer) RERUN_VIEWER="$2"; shift 2 ;;
    --rerun-grpc-port) RERUN_GRPC_PORT="$2"; shift 2 ;;
    --rerun-web-port) RERUN_WEB_PORT="$2"; shift 2 ;;
    --search-mode) SEARCH_MODE="$2"; shift 2 ;;
    --found-similarity-threshold) FOUND_SIMILARITY_THRESHOLD="$2"; shift 2 ;;
    --found-min-frames) FOUND_MIN_FRAMES="$2"; shift 2 ;;
    --found-min-semantic-points) FOUND_MIN_SEMANTIC_POINTS="$2"; shift 2 ;;
    --found-check-every) FOUND_CHECK_EVERY="$2"; shift 2 ;;
    --no-stop-on-found) STOP_ON_FOUND=0; shift ;;
    --close-on-found) KEEP_GUI_ON_FOUND=0; shift ;;
    --quick-load) QUICK_LOAD=1; shift ;;
    --no-rerun) OPEN_RERUN=0; shift ;;
    --no-opencv) SHOW_OPENCV=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[error] unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

cd "$DREAM_ROOT"

validate_robot_model() {
  local model
  model="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  local valid_models=(fetch freight husky locobot turtlebot)
  local valid=0
  for candidate in "${valid_models[@]}"; do
    if [[ "$model" == "$candidate" ]]; then
      valid=1
      break
    fi
  done
  if [[ "$TRAJECTORY_MODE" == "robot_path" || "$TRAJECTORY_MODE" == "robot_explore" ]]; then
    if [[ "$valid" -ne 1 ]]; then
      echo "[error] unsupported OmniGibson robot model: $1" >&2
      echo "[error] valid local models for this adapter: ${valid_models[*]}" >&2
      if [[ "$model" == "dream" || "$model" == "feature" ]]; then
        echo "[hint] '$model' is a search mode, not a robot model. Did you mean '--search-mode $model'?" >&2
      fi
      echo "[hint] use '--robot-model fetch' for the current DREAM simulation pipeline." >&2
      echo "[hint] 'dream' is the project name / reference hardware concept, not an OmniGibson robot asset yet." >&2
      exit 2
    fi
    ROBOT_MODEL="$model"
  fi
}

validate_robot_model "$ROBOT_MODEL"

if [[ "$SEARCH_MODE" != "feature" && "$SEARCH_MODE" != "dream" ]]; then
  echo "[error] unsupported search mode: $SEARCH_MODE" >&2
  echo "[error] valid search modes: feature dream" >&2
  exit 2
fi

if [[ "$RERUN_VIEWER" != "native" && "$RERUN_VIEWER" != "browser" ]]; then
  echo "[error] unsupported rerun viewer: $RERUN_VIEWER" >&2
  echo "[error] valid rerun viewers: native browser" >&2
  exit 2
fi

if [[ "$STOP_ON_FOUND" -eq 1 && -z "$INSTRUCTION" && -z "$TARGET_QUERY" ]]; then
  read -r -p "Input English instruction for target-search stop condition: " INSTRUCTION
fi

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
elif [[ -n "${CONDA_EXE:-}" ]]; then
  CONDA_BASE="$("$CONDA_EXE" info --base)"
else
  echo "[error] conda command not found" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$CONDA_BASE/etc/profile.d/conda.sh"

activate_conda_env() {
  set +u
  conda activate "$1"
  set -u
}

if [[ -z "$TEST_ID" ]]; then
  mkdir -p "$SIM_ROOT"
  max_id=0
  shopt -s nullglob
  for path in "$SIM_ROOT"/test*; do
    name="$(basename "$path")"
    number="${name#test}"
    if [[ "$number" =~ ^[0-9]+$ ]] && (( number > max_id )); then
      max_id="$number"
    fi
  done
  TEST_ID="test$((max_id + 1))"
fi

TEST_DIR="$SIM_ROOT/$TEST_ID"
CAPTURE_DIR="$TEST_DIR/01_live_sim_capture"
MAPPING_DIR="$TEST_DIR/02_live_dream_mapping"
LOG_DIR="$TEST_DIR/logs"
mkdir -p "$CAPTURE_DIR" "$MAPPING_DIR" "$LOG_DIR"
STOP_SIGNAL_PATH="$CAPTURE_DIR/stop_capture.json"
rm -f "$STOP_SIGNAL_PATH"

echo "[layout] test_dir=$TEST_DIR"
echo "[layout] capture_dir=$CAPTURE_DIR"
echo "[layout] mapping_dir=$MAPPING_DIR"
echo "[config] instruction=$INSTRUCTION"
echo "[config] target_query=$TARGET_QUERY"
echo "[config] stop_on_found=$STOP_ON_FOUND search_mode=$SEARCH_MODE threshold=$FOUND_SIMILARITY_THRESHOLD"
echo "[config] open_rerun=$OPEN_RERUN rerun_viewer=$RERUN_VIEWER rerun_grpc_port=$RERUN_GRPC_PORT rerun_web_port=$RERUN_WEB_PORT show_opencv=$SHOW_OPENCV"

MAPPING_ARGS=(
  python tools/live_simulated_dream_mapping.py
  --capture-dir "$CAPTURE_DIR"
  --output-dir "$MAPPING_DIR"
  --expected-frames "$NUM_FRAMES"
  --height "$IMAGE_HEIGHT"
  --width "$IMAGE_WIDTH"
  --max-depth "$MAX_DEPTH"
  --queries "$QUERIES"
  --require-markers
  --instruction "$INSTRUCTION"
  --target-query "$TARGET_QUERY"
  --search-mode "$SEARCH_MODE"
  --found-similarity-threshold "$FOUND_SIMILARITY_THRESHOLD"
  --found-min-frames "$FOUND_MIN_FRAMES"
  --found-min-semantic-points "$FOUND_MIN_SEMANTIC_POINTS"
  --found-check-every "$FOUND_CHECK_EVERY"
)
if [[ "$STOP_ON_FOUND" -eq 1 ]]; then
  MAPPING_ARGS+=(--stop-on-found)
fi
if [[ "$KEEP_GUI_ON_FOUND" -eq 1 ]]; then
  MAPPING_ARGS+=(--keep-viewers-open-on-found)
fi
if [[ "$OPEN_RERUN" -eq 1 ]]; then
  MAPPING_ARGS+=(
    --open-rerun
    --rerun-viewer "$RERUN_VIEWER"
    --rerun-grpc-port "$RERUN_GRPC_PORT"
    --rerun-web-port "$RERUN_WEB_PORT"
  )
fi
if [[ "$SHOW_OPENCV" -eq 1 ]]; then
  MAPPING_ARGS+=(--show-opencv)
fi

(
  activate_conda_env dream
  "${MAPPING_ARGS[@]}"
) 2>&1 | tee "$LOG_DIR/02_live_dream_mapping.log" &
MAPPING_PID=$!

cleanup() {
  if kill -0 "$MAPPING_PID" >/dev/null 2>&1; then
    kill "$MAPPING_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

echo "[1/2] DREAM live mapping watcher pid=$MAPPING_PID"
sleep 2

echo "[2/2] OmniGibson GUI capture: $SCENE"
activate_conda_env isaacsim51
CAPTURE_ARGS=(
  python tools/export_omnigibson_scene_for_dream.py
  --scene "$SCENE"
  --num-frames "$NUM_FRAMES"
  --image-height "$IMAGE_HEIGHT"
  --image-width "$IMAGE_WIDTH"
  --camera-height "$CAMERA_HEIGHT"
  --trajectory-mode "$TRAJECTORY_MODE"
  --robot-model "$ROBOT_MODEL"
  --robot-camera-forward-offset "$ROBOT_CAMERA_FORWARD_OFFSET"
  --robot-camera-lateral-offset "$ROBOT_CAMERA_LATERAL_OFFSET"
  --robot-camera-look-ahead "$ROBOT_CAMERA_LOOK_AHEAD"
  --robot-min-path-distance "$ROBOT_MIN_PATH_DISTANCE"
  --robot-path-attempts "$ROBOT_PATH_ATTEMPTS"
  --explore-num-goals "$EXPLORE_NUM_GOALS"
  --explore-goal-candidates "$EXPLORE_GOAL_CANDIDATES"
  --explore-min-goal-distance "$EXPLORE_MIN_GOAL_DISTANCE"
  --motion-steps-per-frame "$MOTION_STEPS_PER_FRAME"
  --motion-step-delay "$MOTION_STEP_DELAY"
  --pitch-deg "$PITCH_DEG"
  --seed "$SEED"
  --max-depth-export "$MAX_DEPTH"
  --output-dir "$CAPTURE_DIR"
  --visualize-robot-motion
  --write-live-frame-markers
  --stop-signal-path "$STOP_SIGNAL_PATH"
)
if [[ "$KEEP_GUI_ON_FOUND" -eq 1 ]]; then
  CAPTURE_ARGS+=(--keep-gui-open-on-stop)
fi
if [[ "$QUICK_LOAD" -eq 1 ]]; then
  CAPTURE_ARGS+=(--quick-load)
fi
"${CAPTURE_ARGS[@]}" 2>&1 | tee "$LOG_DIR/01_live_sim_capture.log"

echo "[wait] waiting for live mapping process..."
wait "$MAPPING_PID"
trap - EXIT

python - "$TEST_DIR" "$SCENE" "$NUM_FRAMES" "$TRAJECTORY_MODE" "$ROBOT_MODEL" "$OPEN_RERUN" "$SHOW_OPENCV" "$INSTRUCTION" "$TARGET_QUERY" "$STOP_ON_FOUND" "$KEEP_GUI_ON_FOUND" "$SEARCH_MODE" "$FOUND_SIMILARITY_THRESHOLD" "$RERUN_VIEWER" "$RERUN_GRPC_PORT" "$RERUN_WEB_PORT" <<'PY'
import json
import sys
import time
from pathlib import Path

test_dir = Path(sys.argv[1])
summary = {
    "created_at_unix": int(time.time()),
    "mode": "live_simulated_dream_mapping",
    "scene": sys.argv[2],
    "num_frames": int(sys.argv[3]),
    "trajectory_mode": sys.argv[4],
    "robot_model": sys.argv[5],
    "open_rerun": bool(int(sys.argv[6])),
    "show_opencv": bool(int(sys.argv[7])),
    "rerun_viewer": sys.argv[14],
    "rerun_grpc_port": int(sys.argv[15]),
    "rerun_web_port": int(sys.argv[16]),
    "instruction": sys.argv[8],
    "target_query": sys.argv[9],
    "stop_on_found": bool(int(sys.argv[10])),
    "keep_gui_on_found": bool(int(sys.argv[11])),
    "search_mode": sys.argv[12],
    "found_similarity_threshold": float(sys.argv[13]),
    "paths": {
        "live_sim_capture": str(test_dir / "01_live_sim_capture"),
        "live_dream_mapping": str(test_dir / "02_live_dream_mapping"),
        "logs": str(test_dir / "logs"),
        "semantic_map": str(test_dir / "02_live_dream_mapping" / "semantic_map.pkl"),
        "latest_map_image": str(test_dir / "02_live_dream_mapping" / "live_map_latest.png"),
    },
}
(test_dir / "test_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
PY

echo "[done] test summary: $TEST_DIR/test_summary.json"
echo "[done] live map image: $MAPPING_DIR/live_map_latest.png"
echo "[done] semantic map: $MAPPING_DIR/semantic_map.pkl"
