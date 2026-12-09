#!/usr/bin/env bash
# 一键启动：API + Streamlit 界面
# 用法：bash web/start.sh  （在项目根目录执行）
set -e
cd "$(dirname "$0")/.."
PY=.venv311/Scripts/python

echo "启动后端 API (http://127.0.0.1:8000)..."
$PY -m uvicorn logbb_agent.api.app:app --host 127.0.0.1 --port 8000 &
API_PID=$!

echo "启动前端界面 (http://127.0.0.1:8501)..."
$PY -m streamlit run web/app.py --server.port 8501 &
WEB_PID=$!

echo "API PID=$API_PID  Web PID=$WEB_PID"
echo "浏览器打开 http://127.0.0.1:8501"
echo "按 Ctrl+C 停止两个服务"
trap "kill $API_PID $WEB_PID 2>/dev/null || true" EXIT
wait
