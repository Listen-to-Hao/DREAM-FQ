#!/usr/bin/env bash
set -euo pipefail

DREAM_ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
SIM_ROOT="${SIM_ROOT:-$DREAM_ROOT/simulated data}"

TEST_ID=""
SCENE="hotel_suite_large"
INSTRUCTION=""
NUM_FRAMES=100
IMAGE_HEIGHT=240
IMAGE_WIDTH=424
CAMERA_HEIGHT=1.25
LOOK_MODE="mixed"
PITCH_DEG=-8.0
SEED=7
MAX_DEPTH=3.5
QUERIES="bed,door,desk,toilet,shelf,chair,table,computer"
PARSER="llm"
SCENE_SELECTOR="llm"
SCENE_SELECTION_ORDER="llm_free"
TRAJECTORY_MODE="robot_path"
ROBOT_MODEL="fetch"
ROBOT_CAMERA_FORWARD_OFFSET=0.35
ROBOT_CAMERA_LATERAL_OFFSET=0.0
ROBOT_CAMERA_LOOK_AHEAD=2.0
ROBOT_MIN_PATH_DISTANCE=4.0
ROBOT_PATH_ATTEMPTS=25
EXPLORE_NUM_GOALS=8
EXPLORE_GOAL_CANDIDATES=24
EXPLORE_MIN_GOAL_DISTANCE=2.0
SHOW_SIM=0
VISUALIZE_ROBOT_MOTION=0
MOTION_STEPS_PER_FRAME=8
MOTION_STEP_DELAY=0.02
SKIP_CAPTURE=0
SKIP_MAPPING=0
SKIP_LOCALIZATION=0
SKIP_2D=0
QUICK_LOAD=0

# Local-only optional LLM config placeholders.
# Fill these in your private machine if you do not want to export environment
# variables each time. Keep them empty before sharing or publishing code.
HARDCODED_LLM_API_KEY=""
HARDCODED_LLM_BASE_URL=""
HARDCODED_LLM_MODEL=""

usage() {
  cat <<'EOF'
Usage:
  bash tools/run_simulated_dream_pipeline.sh [options]

Options:
  --test-id NAME              Test folder name, e.g. test2. Auto-increments if omitted.
  --scene NAME                OmniGibson scene name. Default: hotel_suite_large
  --instruction TEXT          English instruction for target localization.
  --num-frames N              Number of simulated RGB-D frames. Default: 100
  --image-height N            Capture and mapping height. Default: 240
  --image-width N             Capture and mapping width. Default: 424
  --camera-height M           Camera height / robot camera z offset in meters. Default: 1.25
  --trajectory-mode MODE      floating_random, robot_path, or robot_explore. Default: robot_path
  --robot-model MODEL         OmniGibson robot model. Default: fetch
  --robot-camera-forward-offset M  Camera x offset in robot base frame. Default: 0.35
  --robot-camera-lateral-offset M  Camera y offset in robot base frame. Default: 0.0
  --robot-camera-look-ahead M      Camera forward look distance. Default: 2.0
  --robot-min-path-distance M      Minimum sampled robot path length. Default: 4.0
  --robot-path-attempts N          Attempts to sample a valid path. Default: 25
  --explore-num-goals N            robot_explore sampled navigation goals. Default: 8
  --explore-goal-candidates N      Candidates per exploration goal. Default: 24
  --explore-min-goal-distance M    Min distance between exploration goals. Default: 2.0
  --show-sim                 Open OmniGibson GUI during capture instead of headless mode.
  --visualize-robot-motion   Interpolate robot poses in GUI so movement is visible.
  --motion-steps-per-frame N GUI interpolation steps between captured frames. Default: 8
  --motion-step-delay SEC    Sleep between GUI interpolation steps. Default: 0.02
  --look-mode MODE            center, random, or mixed. Default: mixed
  --pitch-deg DEG             Camera pitch. Default: -8.0
  --seed N                    Viewpoint sampling seed. Default: 7
  --max-depth M               Depth export / mapping max depth. Default: 3.5
  --queries CSV               Mapping-time quick text queries.
  --parser MODE               llm or heuristic. Default: llm
  --scene-selector MODE       llm or geometry. Default: llm
  --scene-selection-order MODE llm_free, reference_first, or pairwise. Default: llm_free
  --quick-load                Load structure-only scene for fast smoke tests.
  --skip-capture              Reuse 01_sim_capture.
  --skip-mapping              Reuse 02_dream_mapping/semantic_map.pkl.
  --skip-localization         Only capture and map.
  --skip-2d                   Skip 2D semantic candidate annotation.
  -h, --help                  Show this help.

Environment:
  LLM_API_KEY                 Required when --parser llm or --scene-selector llm is used.
  LLM_BASE_URL                Optional OpenAI-compatible endpoint. Default is script default.
  LLM_MODEL                   Optional model name. Default is script default.

Output layout:
  $DREAM_ROOT/simulated data/testN/
    01_sim_capture/
    02_dream_mapping/
    03_localization_visualization/
    logs/
    test_summary.json
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --test-id) TEST_ID="$2"; shift 2 ;;
    --scene) SCENE="$2"; shift 2 ;;
    --instruction) INSTRUCTION="$2"; shift 2 ;;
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
    --show-sim) SHOW_SIM=1; shift ;;
    --visualize-robot-motion) VISUALIZE_ROBOT_MOTION=1; shift ;;
    --motion-steps-per-frame) MOTION_STEPS_PER_FRAME="$2"; shift 2 ;;
    --motion-step-delay) MOTION_STEP_DELAY="$2"; shift 2 ;;
    --look-mode) LOOK_MODE="$2"; shift 2 ;;
    --pitch-deg) PITCH_DEG="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-depth) MAX_DEPTH="$2"; shift 2 ;;
    --queries) QUERIES="$2"; shift 2 ;;
    --parser) PARSER="$2"; shift 2 ;;
    --scene-selector) SCENE_SELECTOR="$2"; shift 2 ;;
    --scene-selection-order) SCENE_SELECTION_ORDER="$2"; shift 2 ;;
    --quick-load) QUICK_LOAD=1; shift ;;
    --skip-capture) SKIP_CAPTURE=1; shift ;;
    --skip-mapping) SKIP_MAPPING=1; shift ;;
    --skip-localization) SKIP_LOCALIZATION=1; shift ;;
    --skip-2d) SKIP_2D=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[error] unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

cd "$DREAM_ROOT"

if [[ -z "${LLM_API_KEY:-}" && -n "$HARDCODED_LLM_API_KEY" ]]; then
  export LLM_API_KEY="$HARDCODED_LLM_API_KEY"
fi
if [[ -z "${LLM_BASE_URL:-}" && -n "$HARDCODED_LLM_BASE_URL" ]]; then
  export LLM_BASE_URL="$HARDCODED_LLM_BASE_URL"
fi
if [[ -z "${LLM_MODEL:-}" && -n "$HARDCODED_LLM_MODEL" ]]; then
  export LLM_MODEL="$HARDCODED_LLM_MODEL"
fi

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

if [[ "$TEST_ID" != test* ]]; then
  echo "[error] --test-id must look like testN, e.g. test3" >&2
  exit 2
fi

TEST_DIR="$SIM_ROOT/$TEST_ID"
CAPTURE_DIR="$TEST_DIR/01_sim_capture"
MAPPING_DIR="$TEST_DIR/02_dream_mapping"
LOCALIZATION_DIR="$TEST_DIR/03_localization_visualization"
LOG_DIR="$TEST_DIR/logs"

mkdir -p "$CAPTURE_DIR" "$MAPPING_DIR" "$LOCALIZATION_DIR" "$LOG_DIR"

if [[ "$SKIP_LOCALIZATION" -eq 0 && -z "$INSTRUCTION" ]]; then
  read -r -p "Input English instruction for DREAM localization: " INSTRUCTION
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
  # Some CUDA activation scripts read unset shell variables. Temporarily relax
  # nounset around conda activation while keeping strict mode for our script.
  set +u
  conda activate "$1"
  set -u
}

echo "[layout] test_dir=$TEST_DIR"
echo "[layout] capture_dir=$CAPTURE_DIR"
echo "[layout] mapping_dir=$MAPPING_DIR"
echo "[layout] localization_dir=$LOCALIZATION_DIR"

if [[ "$SKIP_CAPTURE" -eq 0 ]]; then
  echo "[1/3] simulation RGB-D capture: $SCENE"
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
    --look-mode "$LOOK_MODE"
    --pitch-deg "$PITCH_DEG"
    --seed "$SEED"
    --max-depth-export "$MAX_DEPTH"
    --output-dir "$CAPTURE_DIR"
  )
  if [[ "$SHOW_SIM" -eq 0 ]]; then
    CAPTURE_ARGS+=(--headless)
  fi
  if [[ "$VISUALIZE_ROBOT_MOTION" -eq 1 ]]; then
    CAPTURE_ARGS+=(--visualize-robot-motion)
  fi
  if [[ "$QUICK_LOAD" -eq 1 ]]; then
    CAPTURE_ARGS+=(--quick-load)
  fi
  if [[ "$SHOW_SIM" -eq 1 ]]; then
    "${CAPTURE_ARGS[@]}" 2>&1 | tee "$LOG_DIR/01_sim_capture.log"
  else
    OMNIGIBSON_HEADLESS=1 "${CAPTURE_ARGS[@]}" 2>&1 | tee "$LOG_DIR/01_sim_capture.log"
  fi
else
  echo "[1/3] skip simulation capture, reusing $CAPTURE_DIR"
fi

if [[ "$SKIP_MAPPING" -eq 0 ]]; then
  echo "[2/3] DREAM offline semantic mapping"
  activate_conda_env dream
  python tools/run_office_service_side_mapping.py \
    --dataset-dir "$CAPTURE_DIR" \
    --depth-dir "$CAPTURE_DIR/depth_pro_results" \
    --output-dir "$MAPPING_DIR" \
    --stride 1 \
    --limit 0 \
    --height "$IMAGE_HEIGHT" \
    --width "$IMAGE_WIDTH" \
    --depth-scale 1000 \
    --max-depth "$MAX_DEPTH" \
    --queries "$QUERIES" \
    2>&1 | tee "$LOG_DIR/02_dream_mapping.log"
else
  echo "[2/3] skip DREAM mapping, reusing $MAPPING_DIR/semantic_map.pkl"
fi

if [[ "$SKIP_LOCALIZATION" -eq 0 ]]; then
  echo "[3/3] DREAM text localization and 2D/3D visualization"
  activate_conda_env dream
  LOCALIZATION_ARGS=(
    python tools/parse_instruction_for_dream.py
    --instruction "$INSTRUCTION"
    --parser "$PARSER"
    --output-dir "$LOCALIZATION_DIR/structured_parses"
    --execute-on-scene
    --map "$MAPPING_DIR/semantic_map.pkl"
    --scene-output-dir "$LOCALIZATION_DIR"
    --scene-selector "$SCENE_SELECTOR"
    --scene-selection-order "$SCENE_SELECTION_ORDER"
  )
  if [[ "$SKIP_2D" -eq 1 ]]; then
    LOCALIZATION_ARGS+=(--skip-2d)
  fi
  "${LOCALIZATION_ARGS[@]}" 2>&1 | tee "$LOG_DIR/03_localization_visualization.log"
else
  echo "[3/3] skip localization"
fi

python - "$TEST_DIR" "$SCENE" "$INSTRUCTION" "$NUM_FRAMES" "$IMAGE_HEIGHT" "$IMAGE_WIDTH" "$PARSER" "$SCENE_SELECTOR" "$TRAJECTORY_MODE" "$ROBOT_MODEL" "$CAMERA_HEIGHT" "$MAX_DEPTH" "$SHOW_SIM" "$VISUALIZE_ROBOT_MOTION" "$MOTION_STEPS_PER_FRAME" "$MOTION_STEP_DELAY" "$EXPLORE_NUM_GOALS" "$EXPLORE_GOAL_CANDIDATES" "$EXPLORE_MIN_GOAL_DISTANCE" <<'PY'
import json
import sys
import time
from pathlib import Path

test_dir = Path(sys.argv[1])
summary = {
    "created_at_unix": int(time.time()),
    "scene": sys.argv[2],
    "instruction": sys.argv[3],
    "num_frames": int(sys.argv[4]),
    "image_height": int(sys.argv[5]),
    "image_width": int(sys.argv[6]),
    "parser": sys.argv[7],
    "scene_selector": sys.argv[8],
    "trajectory_mode": sys.argv[9],
    "robot_model": sys.argv[10],
    "camera_height": float(sys.argv[11]),
    "max_depth": float(sys.argv[12]),
    "show_sim": bool(int(sys.argv[13])),
    "visualize_robot_motion": bool(int(sys.argv[14])),
    "motion_steps_per_frame": int(sys.argv[15]),
    "motion_step_delay": float(sys.argv[16]),
    "explore_num_goals": int(sys.argv[17]),
    "explore_goal_candidates": int(sys.argv[18]),
    "explore_min_goal_distance": float(sys.argv[19]),
    "paths": {
        "sim_capture": str(test_dir / "01_sim_capture"),
        "dream_mapping": str(test_dir / "02_dream_mapping"),
        "localization_visualization": str(test_dir / "03_localization_visualization"),
        "logs": str(test_dir / "logs"),
        "semantic_map": str(test_dir / "02_dream_mapping" / "semantic_map.pkl"),
    },
}
(test_dir / "test_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
PY

echo "[done] test summary: $TEST_DIR/test_summary.json"
if [[ "$SKIP_LOCALIZATION" -eq 0 ]]; then
  echo "[done] visualization root: $LOCALIZATION_DIR"
fi
