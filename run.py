"""One-command launcher for the whole project.

    python run.py            IntelliRAG: React app + API on http://localhost:8000 (opens the browser)
    python run.py --dev      same, with the React dev server (hot reload) on http://localhost:5173
    python run.py --classic  the original Student Early-Warning app (student_engine/, port 8502)
    python run.py --test     run all tests

Works from the project root, with no paths to pass. On the first run it creates the virtual
environment, installs requirements, builds the React app and copies .env.example to .env.
"""
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
STUDENT = ROOT / "student_engine"
VENV = BACKEND / "venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
NPM = shutil.which("npm") or shutil.which("npm.cmd")
URL = "http://localhost:8000"


def ensure_python(requirements, probe):
    if not PY.exists():
        print("First run: creating virtual environment ...")
        venv.create(VENV, with_pip=True)
    if subprocess.run([str(PY), "-c", probe], capture_output=True).returncode != 0:
        print(f"Installing {requirements.parent.name} requirements (first run only) ...")
        subprocess.check_call([str(PY), "-m", "pip", "install", "-r", str(requirements)])


def ensure_env_file():
    env, example = BACKEND / ".env", BACKEND / ".env.example"
    if not env.exists() and example.exists():
        shutil.copy(example, env)
        print("Created backend/.env - add your XAI_API_KEY there to enable answer generation.")


def ensure_frontend(build):
    if not NPM:
        sys.exit("Node.js is required for the React app: install it from https://nodejs.org")
    if not (FRONTEND / "node_modules").exists():
        print("Installing frontend packages (first run only) ...")
        subprocess.check_call([NPM, "install"], cwd=FRONTEND)
    if build and not (FRONTEND / "dist" / "index.html").exists():
        print("Building the React app ...")
        subprocess.check_call([NPM, "run", "build"], cwd=FRONTEND)


def wait_for_backend(proc, timeout=180):
    print("Starting backend (loading the embedding model) ...")
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            sys.exit("Backend stopped unexpectedly - see the error above.")
        try:
            urllib.request.urlopen(f"{URL}/api/health", timeout=2)
            return
        except OSError:
            time.sleep(2)
    sys.exit("Backend did not become ready in time.")


def run_app(dev=False):
    ensure_python(BACKEND / "requirements.txt", "import fastapi, sentence_transformers")
    ensure_env_file()
    ensure_frontend(build=not dev)
    procs = [subprocess.Popen([str(PY), "-m", "uvicorn", "app.main:app", "--port", "8000"], cwd=BACKEND)]
    try:
        wait_for_backend(procs[0])
        open_url = URL
        if dev:
            procs.append(subprocess.Popen([NPM, "run", "dev"], cwd=FRONTEND))
            open_url = "http://localhost:5173"
            time.sleep(4)
        webbrowser.open(open_url)
        print(f"\nIntelliRAG is running:  {open_url}   (API docs: {URL}/docs)\nPress Ctrl+C to stop.")
        procs[0].wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()


def run_classic():
    ensure_python(STUDENT / "requirements.txt", "import streamlit, numpy, pandas, matplotlib")
    print("Student Early-Warning app: http://localhost:8502   (Ctrl+C to stop)")
    try:
        subprocess.call([str(PY), "-m", "streamlit", "run", "app.py", "--server.port", "8502", "--server.headless", "true"], cwd=STUDENT)
    except KeyboardInterrupt:
        pass


def run_tests():
    ensure_python(BACKEND / "requirements.txt", "import fastapi, pytest")
    code = subprocess.call([str(PY), "-m", "pytest", "-q"], cwd=BACKEND)
    code |= subprocess.call([str(PY), "-m", "pytest", "tests", "-q"], cwd=STUDENT)
    sys.exit(code)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "--classic":
        run_classic()
    elif arg == "--test":
        run_tests()
    else:
        run_app(dev=(arg == "--dev"))
