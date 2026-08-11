@echo off
rem 计划任务的执行入口：跑 auto_fills 并把输出追加到日志。
rem 仓库根 = 本文件上两级目录，不写死路径，可直接双击测试。
cd /d "%~dp0..\.."
set PYTHONIOENCODING=utf-8
set TQDM_DISABLE=1
set "PYTHON314=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if exist "%PYTHON314%" (
    "%PYTHON314%" -B -m src.paper_trading.auto_fills >> "data\paper\auto_fills.log" 2>&1
) else (
    py -3.14 -B -m src.paper_trading.auto_fills >> "data\paper\auto_fills.log" 2>&1
)
exit /b %ERRORLEVEL%
