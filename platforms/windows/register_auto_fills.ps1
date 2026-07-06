# 注册 Windows 计划任务：每个交易日 09:35 自动记录纸面盘成交价（auto_fills）。
# 用法（仓库根或任意位置）：
#   powershell -NoProfile -ExecutionPolicy Bypass -File platforms\windows\register_auto_fills.ps1
# 卸载：
#   powershell -NoProfile -Command "Unregister-ScheduledTask -TaskName CB_AutoFills -Confirm:$false"
#
# 说明：
#   - 触发器是每天 09:35，脚本自己判断交易日/时间窗口，非交易日静默退出。
#   - StartWhenAvailable：错过触发（机器关机/睡眠）则开机后补跑，auto_fills 会自动
#     降级为今开价口径（AUTO_OPEN），不假装是 09:35 的盘口价。
#   - WakeToRun：允许从睡眠唤醒（关机状态无法唤醒，属 Windows 限制）。
#   - 日志追加到 data\paper\auto_fills.log（gitignore 区域）。

$ErrorActionPreference = "Stop"

# 仓库根 = 本脚本上两级目录（platforms\windows\ -> 仓库根）
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$TaskName = "CB_AutoFills"
$LogPath = Join-Path $RepoRoot "data\paper\auto_fills.log"

$Cmd = "cd /d `"$RepoRoot`" && set PYTHONIOENCODING=utf-8 && py -3.14 -B -m src.paper_trading.auto_fills >> `"$LogPath`" 2>&1"
$Action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c $Cmd"
$Trigger = New-ScheduledTaskTrigger -Daily -At 09:35
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun `
    -DontStopOnIdleEnd -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger `
    -Settings $Settings -Description "可转债纸面盘：交易日 09:35 自动记录真实成交价到 trades.csv" -Force | Out-Null

$Task = Get-ScheduledTask -TaskName $TaskName
$Info = Get-ScheduledTaskInfo -TaskName $TaskName
Write-Host "已注册计划任务 $TaskName（状态 $($Task.State)），下次运行 $($Info.NextRunTime)"
Write-Host "日志：$LogPath"
