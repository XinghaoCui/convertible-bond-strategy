# 注册 Windows 计划任务：每个交易日 09:35 自动记录纸面盘成交价（auto_fills）。
# 用法（仓库根或任意位置）：
#   powershell -NoProfile -ExecutionPolicy Bypass -File platforms\windows\register_auto_fills.ps1
# 卸载：
#   powershell -NoProfile -Command "Unregister-ScheduledTask -TaskName CB_AutoFills -Confirm:$false"
#
# 说明：
#   - 实际执行走 run_auto_fills.bat（路径自算），避免内联长命令行的引号陷阱。
#   - 触发器是每天 09:35，auto_fills 自己判断交易日/时间窗口，非交易日静默退出。
#   - AllowStartIfOnBatteries：笔记本用电池也照跑（PowerShell 默认是电池不启动，
#     这个默认值会让 09:35 任务静默哑火，2026-07-06 实测踩过）。
#   - StartWhenAvailable：错过触发（关机/睡眠）则开机后补跑，auto_fills 自动降级为
#     今开价口径（AUTO_OPEN），不假装是 09:35 的盘口价。
#   - WakeToRun：允许从睡眠唤醒（关机状态无法唤醒，属 Windows 限制）。
#   - 日志追加到 data\paper\auto_fills.log（gitignore 区域）。

$ErrorActionPreference = "Stop"

# 仓库根 = 本脚本上两级目录（platforms\windows\ -> 仓库根）
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$TaskName = "CB_AutoFills"
$BatPath = Join-Path $PSScriptRoot "run_auto_fills.bat"
$LogPath = Join-Path $RepoRoot "data\paper\auto_fills.log"

# 若旧任务有排队/运行中的实例，先停掉再覆盖注册
try { Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue } catch {}

$Action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$BatPath`""
$Trigger = New-ScheduledTaskTrigger -Daily -At 09:35
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -DontStopOnIdleEnd -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger `
    -Settings $Settings -Description "可转债纸面盘：交易日 09:35 自动记录真实成交价到 trades.csv" -Force | Out-Null

$Task = Get-ScheduledTask -TaskName $TaskName
$Info = Get-ScheduledTaskInfo -TaskName $TaskName
Write-Host "已注册计划任务 $TaskName（状态 $($Task.State)），下次运行 $($Info.NextRunTime)"
Write-Host "电池也启动: $(-not $Task.Settings.DisallowStartIfOnBatteries)  错过补跑: $($Task.Settings.StartWhenAvailable)  睡眠唤醒: $($Task.Settings.WakeToRun)"
Write-Host "日志: $LogPath"
