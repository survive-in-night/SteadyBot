"""Central project paths for revision 30."""

from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parents[3]
MODEL_XML=PROJECT_ROOT/"models"/"steadybot_two_link_wheel_legs.xml"
SOFT_CONFIG=PROJECT_ROOT/"config"/"soft_pid.json"
TUNED_CONFIG=PROJECT_ROOT/"config"/"tuned_lqi_v30.json"
BOOTSTRAP_CONFIG=PROJECT_ROOT/"config"/"bootstrap_lqi_v30.json"
FAILED_TUNING_CONFIG=PROJECT_ROOT/"config"/"tuning_failed_v30.json"
LOG_DIR=PROJECT_ROOT/"logs"

LEGACY_TUNED_CONFIGS=(
    PROJECT_ROOT/"config"/"tuned_pid_v27.json",
    PROJECT_ROOT/"config"/"tuned_pid_v26.json",
    PROJECT_ROOT/"config"/"tuned_pid_v25.json",
    PROJECT_ROOT/"config"/"tuned_pid_v24.json",
    PROJECT_ROOT/"config"/"tuned_pid_v23.json",
    PROJECT_ROOT/"config"/"tuned_pid_v22.json",
    PROJECT_ROOT/"config"/"tuned_pid_v21.json",
    PROJECT_ROOT/"config"/"tuned_pid_v20.json",
    PROJECT_ROOT/"config"/"tuned_pid_v19.json",
    PROJECT_ROOT/"config"/"tuned_pid_v18.json",
    PROJECT_ROOT/"config"/"tuned_pid_v17.json",
    PROJECT_ROOT/"config"/"tuned_pid_v16.json",
    PROJECT_ROOT/"config"/"tuned_pid.json",
)
