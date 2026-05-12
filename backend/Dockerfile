FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app/backend

ARG TORCH_VERSION=2.5.1+cpu

# -----------------------------------------------------------------------------
# Dependency layer
# -----------------------------------------------------------------------------

RUN python -m pip install --upgrade pip

COPY backend/pyproject.toml ./

RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    "torch==${TORCH_VERSION}"

RUN python -c "import subprocess, sys, tomllib; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *deps])"

# -----------------------------------------------------------------------------
# Application layer
# -----------------------------------------------------------------------------

COPY backend/app ./app
COPY tracecollapse.config.yaml /app/tracecollapse.config.yaml

RUN python -m pip install --no-deps -e .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
