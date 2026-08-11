# 注册两个 Windows 计划任务，把纸面盘日常闭环完全自动化：
#   CB_EveningLoop  每天 20:00  晚间闭环（数据更新、面板重建、信号/日报/仪表盘）
#   CB_AutoFills    每天 09:35  记录可验证的实时盘口代理成交价
# 用法（仓库根或任意位置）：
#   powershell -NoProfile -ExecutionPolicy Bypass -File platforms\windows\register_auto_fills.ps1
# 卸载：
#   powershell -NoProfile -Command "Unregister-ScheduledTask -TaskName CB_AutoFills -Confirm:$false; Unregister-ScheduledTask -TaskName CB_EveningLoop -Confirm:$false"
#
# 说明：
#   - 实际执行走各自的 .bat（路径自算），避免内联长命令行的引号陷阱。
#   - 两个脚本都自己判断交易日，非交易日静默退出，触发器只管每天到点。
#   - AllowStartIfOnBatteries：笔记本用电池也照跑（PowerShell 默认电池不启动，
#     会让定时任务静默哑火，2026-07-06 实测踩过）。
#   - StartWhenAvailable：错过触发（关机/睡眠）会在开机后启动程序；auto_fills 若已离开
#     09:30~10:15 实时窗口会明确退出，不用今开倒填。evening_loop 可照常补跑。
#   - WakeToRun：允许从睡眠唤醒（关机状态无法唤醒，属 Windows 限制）。
#   - 日志：data\paper\auto_fills.log 与 data\paper\evening_loop.log。

$ErrorActionPreference = "Stop"

# 仓库根 = 本脚本上两级目录（platforms\windows\ -> 仓库根）
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Register-CbTask {
    param([string]$Name, [string]$BatFile, [string]$At, [string]$Desc, [int]$LimitMinutes)
    try { Stop-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue } catch {}
    $BatPath = Join-Path $PSScriptRoot $BatFile
    $Action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$BatPath`""
    $Trigger = New-ScheduledTaskTrigger -Daily -At $At
    $Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -DontStopOnIdleEnd -ExecutionTimeLimit (New-TimeSpan -Minutes $LimitMinutes)
    Register-ScheduledTask -TaskName $Name -Action $Action -Trigger $Trigger `
        -Settings $Settings -Description $Desc -Force | Out-Null
    $Task = Get-ScheduledTask -TaskName $Name
    $Info = Get-ScheduledTaskInfo -TaskName $Name
    Write-Host "已注册 $Name（状态 $($Task.State)），下次运行 $($Info.NextRunTime)"
    Write-Host "  电池也启动: $(-not $Task.Settings.DisallowStartIfOnBatteries)  错过补跑: $($Task.Settings.StartWhenAvailable)  睡眠唤醒: $($Task.Settings.WakeToRun)"
}

Register-CbTask -Name "CB_EveningLoop" -BatFile "run_evening_loop.bat" -At "20:00" `
    -Desc "可转债纸面盘：交易日 20:00 晚间闭环（数据/面板/信号/日报/仪表盘）" -LimitMinutes 120
Register-CbTask -Name "CB_AutoFills" -BatFile "run_auto_fills.bat" -At "09:35" `
    -Desc "可转债纸面盘：交易日 09:35 记录公共实时盘口代理价" -LimitMinutes 30

Write-Host "日志目录: $(Join-Path $RepoRoot 'data\paper')（auto_fills.log / evening_loop.log）"
