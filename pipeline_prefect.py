import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger

VENV_DIR = Path("venv")
PYTHON_BIN = VENV_DIR / "bin" / "python"
MAIN_PY = Path("main.py")
TARGETS = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def _run(cmd):
    """Run a command; raise if it fails so the task becomes Failed."""
    get_run_logger().info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec


# ---------- Task: install dependencies ----------
@task(name="install-dependencies")
def install_dependencies():
    if not VENV_DIR.exists():
        _run([sys.executable, "-m", "venv", str(VENV_DIR)])
    _run([str(PYTHON_BIN), "-m", "pip", "install", "-r", "requirements.txt"])


# ---------- Tasks: code tracking ----------
@task(name="format-code")
def format_code():
    _run([str(PYTHON_BIN), "-m", "black", *TARGETS])


@task(name="code-quality")
def code_quality():
    _run([str(PYTHON_BIN), "-m", "flake8", *TARGETS, "--max-line-length=88"])


@task(name="code-security")
def code_security():
    _run([str(PYTHON_BIN), "-m", "bandit", "-ll", *TARGETS])


@task(name="unit-tests")
def unit_tests():
    _run([str(PYTHON_BIN), "-m", "pytest", "tests", "-v"])


# ---------- Tasks: data / model ----------
@task(name="prepare-data")
def prepare_data():
    _run([str(PYTHON_BIN), str(MAIN_PY), "--prepare"])


@task(name="train-model")
def train_model():
    _run([str(PYTHON_BIN), str(MAIN_PY), "--train"])


@task(name="save-model")
def save_model():
    _run([str(PYTHON_BIN), str(MAIN_PY), "--save"])


@task(name="load-model")
def load_model():
    _run([str(PYTHON_BIN), str(MAIN_PY), "--load"])


@task(name="evaluate-model")
def evaluate_model():
    _run([str(PYTHON_BIN), str(MAIN_PY), "--evaluate"])


# ---------- Flows ----------
@flow(name="code", log_prints=True)
def flow_code():
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train", log_prints=True)
def flow_train():
    prepare_data()
    train_model()
    save_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    load_model()
    evaluate_model()


@flow(name="all", log_prints=True)
def flow_all():
    install_dependencies()
    flow_code()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()


FLOWS = {
    "code": flow_code,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "all": flow_all,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=list(FLOWS), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
