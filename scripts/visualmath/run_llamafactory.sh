#!/usr/bin/env bash
# 日常 UI 入口：直接使用项目解释器，无需 conda activate；所有启动输出追加到日志。
# 请用 bash 本脚本运行，不要用 source，以免改变当前终端的目录或环境变量。
set -u

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
PYTHON_BIN="$PROJECT_ROOT/envs/llamafactory/bin/python"
LOG_FILE="$PROJECT_ROOT/outputs/logs/visualmath/llamafactory/webui.log"

if [[ ! -x "$PYTHON_BIN" ]]; then
    printf '找不到项目环境：%s\n' "$PYTHON_BIN" >&2
    exit 1
fi
mkdir -p "$(dirname -- "$LOG_FILE")" || exit 1
cd "$PROJECT_ROOT/repos/LlamaFactory" || exit 1

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export GRADIO_SERVER_NAME=127.0.0.1
export GRADIO_SERVER_PORT="${GRADIO_SERVER_PORT:-7860}"
export GRADIO_SHARE=0
export GRADIO_ANALYTICS_ENABLED=False
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export GRADIO_TEMP_DIR="$PROJECT_ROOT/.cache/gradio"
export PYTHONUNBUFFERED=1
# 服务器只提供网页，不调用 VS Code 的自动打开浏览器程序。
export BROWSER=true

printf 'Python：%s\n访问：http://127.0.0.1:%s（需转发端口）\n日志：%s\n' \
    "$PYTHON_BIN" "$GRADIO_SERVER_PORT" "$LOG_FILE"
"$PYTHON_BIN" -m llamafactory.cli webui 2>&1 | tee -a "$LOG_FILE"
APP_STATUS=${PIPESTATUS[0]}
if [[ "$APP_STATUS" -ne 0 && "$APP_STATUS" -ne 130 ]]; then
    printf '\n启动进程退出，退出码：%s。报错保存在：%s\n' "$APP_STATUS" "$LOG_FILE" >&2
fi
exit "$APP_STATUS"
