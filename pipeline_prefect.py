import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger

VENV_DIR = Path("venv").resolve()
PYTHON_BIN = VENV_DIR / "bin" / "python"

MAIN_PY = "main.py"
TARGETS = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8000"

REPO_URL = "https://github.com/fares-ben-kheder/mlops_project.git"


def _run(cmd, cwd="."):
    """Run a command; raise if it fails so the task becomes Failed."""
    get_run_logger().info("Running: %s", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True, cwd=cwd)


# ---------- Task: fetch GitHub repository ----------


@task(name="fetch-repo")
def fetch_repo(repo_url=REPO_URL, dest="project"):
    if (Path(dest) / ".git").exists():
        _run(["git", "-C", dest, "pull"])
    elif Path(dest).exists():
        raise RuntimeError(f"{dest} exists but is not a Git repository.")
    else:
        _run(["git", "clone", repo_url, dest])


# ---------- Task: install dependencies ----------


@task(name="install-dependencies")
def install_dependencies(project_dir="."):
    if not VENV_DIR.exists():
        _run([sys.executable, "-m", "venv", str(VENV_DIR)])

    _run(
        [str(PYTHON_BIN), "-m", "pip", "install", "-r", "requirements.txt"],
        cwd=project_dir,
    )


# ---------- Tasks: code tracking ----------


@task(name="format-code")
def format_code(project_dir="."):
    _run([str(PYTHON_BIN), "-m", "black", *TARGETS], cwd=project_dir)


@task(name="code-quality")
def code_quality(project_dir="."):
    _run(
        [str(PYTHON_BIN), "-m", "flake8", *TARGETS, "--max-line-length=88"],
        cwd=project_dir,
    )


@task(name="code-security")
def code_security(project_dir="."):
    _run([str(PYTHON_BIN), "-m", "bandit", "-ll", *TARGETS], cwd=project_dir)


@task(name="unit-tests")
def unit_tests(project_dir="."):
    _run([str(PYTHON_BIN), "-m", "pytest", "tests", "-v"], cwd=project_dir)


# ---------- Tasks: data / model ----------


@task(name="prepare-data")
def prepare_data(project_dir="."):
    _run([str(PYTHON_BIN), MAIN_PY, "--prepare"], cwd=project_dir)


@task(name="train-model")
def train_model(project_dir="."):
    _run([str(PYTHON_BIN), MAIN_PY, "--train"], cwd=project_dir)


@task(name="save-model")
def save_model(project_dir="."):
    _run([str(PYTHON_BIN), MAIN_PY, "--save"], cwd=project_dir)


@task(name="load-model")
def load_model(project_dir="."):
    _run([str(PYTHON_BIN), MAIN_PY, "--load"], cwd=project_dir)


@task(name="evaluate-model")
def evaluate_model(project_dir="."):
    _run([str(PYTHON_BIN), MAIN_PY, "--evaluate"], cwd=project_dir)


@task(name="start-api")
def start_api():
    _run(
        [
            str(PYTHON_BIN),
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            API_HOST,
            "--port",
            API_PORT,
        ]
    )


# ---------- Flows ----------


@flow(name="code", log_prints=True)
def flow_code(project_dir="."):
    format_code(project_dir)
    code_quality(project_dir)
    code_security(project_dir)
    unit_tests(project_dir)


@flow(name="train", log_prints=True)
def flow_train(project_dir="."):
    prepare_data(project_dir)
    train_model(project_dir)
    save_model(project_dir)


@flow(name="evaluate", log_prints=True)
def flow_evaluate(project_dir="."):
    load_model(project_dir)
    evaluate_model(project_dir)


@flow(name="all", log_prints=True)
def flow_all():
    fetch_repo()
    install_dependencies("project")
    flow_code("project")
    prepare_data("project")
    train_model("project")
    save_model("project")
    evaluate_model("project")


@flow(name="api", log_prints=True)
def flow_api():
    start_api()


FLOWS = {
    "code": flow_code,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "all": flow_all,
    "api": flow_api,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=list(FLOWS), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
