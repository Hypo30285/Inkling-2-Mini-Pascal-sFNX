#!/usr/bin/env bash
# serve/inkling_ctl.sh — Portable sfnx-inkling2-pascal server profile controller.
# Default port: 8098 (never collides with Q4R on :8099).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -x "${REPO}/.venv/bin/python" ]; then
    PY="${REPO}/.venv/bin/python"
else
    PY="$(command -v python3)"
fi

HOST="127.0.0.1"
PORT="8098"
ACTION=""
PROFILE=""
CUSTOM_JSON=""

usage() {
    cat <<'EOF'
Usage: serve/inkling_ctl.sh [--host HOST] [--port PORT] <--switch PROFILE | --apply-custom FILE | --stop | --status | --list>

Hardware Presets (GP102 & GP104 Pure Pascal sm_61):
  2xp6000-pf-opt    2x Quadro P6000 / P40 (48 GB) · Kraken Wave 2 Loop-Aware PF-Optimum + DSpark (262K)
  2xp6000-pf-q4_1   2x Quadro P6000 / P40 (48 GB) · Kraken Wave 2 PF-Q4_1 + DSpark (262K)
  2xp6000-pf-q8_0   2x Quadro P6000 / P40 (48 GB) · Kraken Wave 2 PF-Q8_0 + DSpark (131K)
  2xp6000-q8_0      2x Quadro P6000 / P40 (48 GB) · Pure Q8_0 + DSpark (131K)
  2xp6000-opt       2x Quadro P6000 / P40 (48 GB) · P6000-Optimum + DSpark (262K)
  2xp6000-q4_1      2x Quadro P6000 / P40 (48 GB) · GP104-Q4_1 + DSpark (262K, max free VRAM)
  1xp6000-opt       1x Quadro P6000 / P40 (24 GB) · P6000-Optimum + KV8 + DSpark (64K)
  2xp5000-q8_0      2x Quadro P5000 (32 GB)       · Pure Q8_0 + KV8 + DSpark (32K)
  1xp5000-q4_0      1x Quadro P5000 (16 GB)       · GP104-Q4_0 + KV8 + ExpertCache (32K)
  2x1080ti-pf-q4_1  2x GTX 1080 Ti / Titan Xp     · Kraken Wave 2 PF-Q4_1 + DSpark (64K, nvdriver)
  2x1080ti-q4_1     2x GTX 1080 Ti / Titan Xp     · GP104-Q4_1 + DSpark (64K, requires nvdriver)
  4x8gb-gp104-q4_1  4x 8 GB GP104 (1070/1080/P4K) · GP104-Q4_1 + DSpark (64K, nvdriver for GTX)
  2x8gb-gp104-q4_0  2x 8 GB GP104 (1070/1080/P4K) · GP104-Q4_0 + KV8 + ExpertCache (32K)
EOF
}

profile_to_config() {
    case "$1" in
        2xp6000-pf-opt)   echo "serve/2xp6000-pf-opt.json" ;;
        2xp6000-pf-q4_1)  echo "serve/2xp6000-pf-q4_1.json" ;;
        2xp6000-pf-q8_0)  echo "serve/2xp6000-pf-q8_0.json" ;;
        2xp6000-q8_0)     echo "serve/2xp6000-q8_0.json" ;;
        2xp6000-opt)      echo "serve/2xp6000-opt.json" ;;
        2xp6000-q4_1)     echo "serve/2xp6000-q4_1.json" ;;
        1xp6000-opt)      echo "serve/1xp6000-opt.json" ;;
        2xp5000-q8_0)     echo "serve/2xp5000-q8_0.json" ;;
        1xp5000-q4_0)     echo "serve/1xp5000-q4_0.json" ;;
        2x1080ti-pf-q4_1) echo "serve/2x1080ti-pf-q4_1.json" ;;
        2x1080ti-q4_1)    echo "serve/2x1080ti-q4_1.json" ;;
        4x8gb-gp104-q4_1) echo "serve/4x8gb-gp104-q4_1.json" ;;
        2x8gb-gp104-q4_0) echo "serve/2x8gb-gp104-q4_0.json" ;;
        *) return 1 ;;
    esac
}

while [ $# -gt 0 ]; do
    case "$1" in
        --host)
            [ $# -ge 2 ] || { echo "--host requires a value" >&2; exit 2; }
            HOST="$2"; shift 2 ;;
        --port)
            [ $# -ge 2 ] || { echo "--port requires a value" >&2; exit 2; }
            PORT="$2"; shift 2 ;;
        --switch)
            [ $# -ge 2 ] || { echo "--switch requires a profile ID" >&2; exit 2; }
            ACTION="switch"; PROFILE="$2"; shift 2 ;;
        --apply-custom)
            [ $# -ge 2 ] || { echo "--apply-custom requires a JSON config path" >&2; exit 2; }
            ACTION="custom"; CUSTOM_JSON="$2"; shift 2 ;;
        --stop)
            ACTION="stop"; shift ;;
        --status)
            ACTION="status"; shift ;;
        --list)
            usage; exit 0 ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

[ -n "$ACTION" ] || { usage >&2; exit 2; }

PIDFILE="/tmp/sfnx-inkling-${PORT}.pid"
LOGFILE="/tmp/sfnx-inkling-${PORT}.log"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

stop_pid_tree() {
    local pid="$1"
    [ -n "$pid" ] || return 0
    kill -0 "$pid" 2>/dev/null || return 0
    local children
    children="$(pgrep -P "$pid" 2>/dev/null || true)"
    for cpid in $children; do
        kill -TERM "$cpid" 2>/dev/null || true
    done
    kill -TERM "$pid" 2>/dev/null || true
}

stop_server() {
    local pids=""
    if [ -f "$PIDFILE" ]; then
        local fpid
        fpid="$(cat "$PIDFILE" 2>/dev/null || true)"
        [ -n "$fpid" ] && pids="$fpid"
    fi
    local matched
    matched="$(pgrep -f "front\\.server.*--port[= ]${PORT}(\$| )" 2>/dev/null || true)"
    for mpid in $matched; do
        pids="${pids} ${mpid}"
    done
    local uniq_pids
    uniq_pids="$(printf '%s\n' $pids | awk 'NF && !seen[$0]++')"

    for pid in $uniq_pids; do
        stop_pid_tree "$pid"
    done

    for _ in $(seq 1 32); do
        local alive=0
        for pid in $uniq_pids; do
            if kill -0 "$pid" 2>/dev/null; then
                alive=1
                break
            fi
        done
        [ "$alive" -eq 0 ] && break
        sleep 0.25
    done

    for pid in $uniq_pids; do
        if kill -0 "$pid" 2>/dev/null; then
            local children
            children="$(pgrep -P "$pid" 2>/dev/null || true)"
            for cpid in $children; do
                kill -KILL "$cpid" 2>/dev/null || true
            done
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
    rm -f "$PIDFILE"
}

start_with_config() {
    local cfg_path="$1"
    [ -f "$cfg_path" ] || {
        echo "Missing config: $cfg_path" >&2
        exit 1
    }
    stop_server
    cd "$REPO"
    nohup setsid "$PY" -m front.server \
        --config "$cfg_path" \
        --host "$HOST" \
        --port "$PORT" >"$LOGFILE" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    echo "Started sfnx-inkling2-pascal (pid=$(cat "$PIDFILE"), port=${PORT}, cfg=${cfg_path}, log=${LOGFILE})"
}

case "$ACTION" in
    stop)
        stop_server
        echo "Stopped sfnx-inkling2-pascal on port ${PORT}"
        ;;
    status)
        "$PY" - "$HOST" "$PORT" <<'PY'
import sys, urllib.request
host, port = sys.argv[1], sys.argv[2]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
print(opener.open(f"http://{host}:{port}/health", timeout=2).read().decode())
PY
        ;;
    switch)
        CFG="$(profile_to_config "$PROFILE")" || {
            echo "Unknown profile: $PROFILE" >&2
            usage >&2
            exit 2
        }
        start_with_config "${REPO}/${CFG}"
        ;;
    custom)
        if [[ "$CUSTOM_JSON" = /* ]]; then
            start_with_config "$CUSTOM_JSON"
        else
            start_with_config "${REPO}/${CUSTOM_JSON}"
        fi
        ;;
esac
