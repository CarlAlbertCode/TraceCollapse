#!/usr/bin/env bash
set -u

failures=0

info() {
  printf '%s\n' "$1"
}

ok() {
  printf 'OK: %s\n' "$1"
}

warn() {
  printf 'WARN: %s\n' "$1"
}

fail() {
  printf 'FAIL: %s\n' "$1"
  failures=$((failures + 1))
}

command_exists() {
  command -v "$1" >/dev/null 2>&1
}

version_at_least() {
  local actual="$1"
  local required="$2"
  printf '%s\n%s\n' "$required" "$actual" | sort -V -C
}

suggest_docker_start() {
  info ""
  info "Docker daemon is not reachable."
  if command_exists systemctl; then
    info "Start it with:"
    info "  sudo systemctl start docker"
    if [ -d /run/systemd/system ]; then
      info "Optional boot enable:"
      info "  sudo systemctl enable docker"
      info "  sudo systemctl enable containerd"
    fi
  else
    info "systemctl was not found. Start Docker Desktop or your Docker daemon."
  fi
  info "If docker.sock says permission denied, add your user to the docker group and restart the shell:"
  info "  sudo usermod -aG docker \$USER"
}

info "TraceCollapse developer setup check"
info ""

# -----------------------------------------------------------------------------
# Docker CLI
# -----------------------------------------------------------------------------

if command_exists docker; then
  ok "docker CLI found: $(docker --version)"
else
  fail "docker CLI was not found. Install Docker Engine or Docker Desktop."
fi

# -----------------------------------------------------------------------------
# Docker daemon
# -----------------------------------------------------------------------------

if command_exists docker; then
  docker_info_output="$(docker info 2>&1)"
  docker_info_status=$?
  if [ "$docker_info_status" -eq 0 ]; then
    ok "Docker daemon is reachable."
  else
    fail "Docker daemon is not reachable."
    info "$docker_info_output"
    suggest_docker_start
  fi
fi

# -----------------------------------------------------------------------------
# Docker Compose
# -----------------------------------------------------------------------------

if command_exists docker; then
  compose_output="$(docker compose version 2>&1)"
  compose_status=$?
  if [ "$compose_status" -eq 0 ]; then
    ok "docker compose works: $compose_output"
  else
    fail "docker compose did not run."
    info "$compose_output"
  fi
fi

# -----------------------------------------------------------------------------
# Python
# -----------------------------------------------------------------------------

python_cmd=""
if command_exists python3.11; then
  python_cmd="python3.11"
elif command_exists python3; then
  python_cmd="python3"
fi

if [ -n "$python_cmd" ]; then
  python_version="$("$python_cmd" -c 'import platform; print(platform.python_version())')"
  if version_at_least "$python_version" "3.11"; then
    ok "Python version is compatible: $python_version ($python_cmd)"
  else
    fail "Python >=3.11 is required; found $python_version."
  fi
else
  fail "python3 was not found. Install Python 3.11 or newer."
fi

# -----------------------------------------------------------------------------
# Node
# -----------------------------------------------------------------------------

if command_exists node; then
  node_version="$(node -p 'process.versions.node')"
  node_major="$(node -p 'Number(process.versions.node.split(".")[0])')"
  if [ "$node_major" -ge 20 ]; then
    ok "Node version is compatible: $node_version"
  else
    fail "Node >=20 is recommended for this Vite setup; found $node_version."
  fi
else
  fail "node was not found. Install Node 20 or newer."
fi

if [ "$failures" -eq 0 ]; then
  info ""
  ok "Developer setup checks passed."
  exit 0
fi

info ""
fail "$failures setup check(s) failed."
exit 1
