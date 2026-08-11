@echo off
rem 晚间闭环入口：数据更新、面板重建、信号/日报/仪表盘一条龙，输出追加到日志。
rem 仓库根 = 本文件上两级目录，不写死路径，可直接双击测试。
cd /d "%~dp0..\.."
set PYTHONIOENCODING=utf-8
set TQDM_DISABLE=1
set "PYTHON314=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if exist "%PYTHON314%" (
    "%PYTHON314%" -B -m src.paper_trading.evening_loop >> "data\paper\evening_loop.log" 2>&1
) else (
    py -3.14 -B -m src.paper_trading.evening_loop >> "data\paper\evening_loop.log" 2>&1
)
exit /b %ERRORLEVEL%
