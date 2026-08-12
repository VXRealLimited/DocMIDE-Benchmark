"""Evaluation-run configuration: which vLLM services to sweep, and where
everything lives. Edit MODELS to change which models run_eval.py evaluates --
each entry's "service" must match a service name in docker/docker-compose.yml.
"""

from common.paths import DATA_DIR, DOCKER_DIR, RESULTS_DIR

# vLLM services, matching docker/docker-compose.yml -- add/remove entries here
# to change which models run_eval.py evaluates.
MODELS = {
    "eagle":               {"service": "eagle",          "port": 33372},
    "qianfan-ocr":         {"service": "qianfan",        "port": 33373},
    "internvl-3_5":        {"service": "internvl",       "port": 33374},
    "minicpm-v":           {"service": "minicpm",        "port": 33375},
    "qwen-vl":             {"service": "qwen-vl",        "port": 33376},
    "qwen3.5-4b-grpo-old": {"service": "qwen-4b-grpo-old", "port": 33384},
    "qwen3.5-4b-sft-old":  {"service": "qwen-4b-sft-old",  "port": 33382},
    "qwen3.5-4b-sft-new":  {"service": "qwen-4b-sft-new",  "port": 33383},
    "qwen3.5-4b-grpo-new": {"service": "qwen-4b-grpo-new", "port": 33385},
}

COMPOSE_DIR = DOCKER_DIR
TEST_JSONL = DATA_DIR / "test.jsonl"

HF_DATASET_REPO = "VXRealLimited/ImplicitIR"

MAX_WORKERS = 16
TEMPERATURE = 0.0
USE_THINKING = True

MAX_EDGE = 1800
IMG_QUAL = 95
