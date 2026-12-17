<#
.SYNOPSIS
    从比赛小电脑（NUC）拉取素材：满 30 分钟额度后自动取回本机，校验通过才删除小电脑上的库存。

.DESCRIPTION
    流程（只在本机执行，小电脑只需跑现成的 sshd）：
      1. 依次探测候选地址（有线 192.168.10.2 → Wi-Fi 192.168.1.135 → .235），
         都没连上就什么都不做，保留小电脑库存
      2. 问小电脑：额度是否已满、有没有待取的场次
      3. 让小电脑把 captures/ 下的场次打成 tar，取回本机
      4. 本机校验 sha256，一致才展开
      5. 让小电脑按同一个 sha256 删除素材并清零额度 → 下一次录制才被允许

.PARAMETER NucHost
    候选地址列表，按顺序尝试，用第一个能连上的。

.PARAMETER Loop
    持续轮询（默认每 60 秒），适合先手动跑着看效果。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\nuc_pull.ps1 -Loop

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\nuc_pull.ps1 -Force
#>
param(
    [string]$NucUser     = 'rcs',
    [string[]]$NucHost   = @('192.168.10.2', '192.168.1.135', '192.168.1.235'),
    [string]$RemoteRoot  = '/home/rcs/dart_vision',
    [string]$Dest        = 'D:\work\rm飞镖\dart_captures',
    [double]$MinMinutes  = 30,
    [int]$IntervalSec    = 60,
    [int]$SshTimeout     = 8,
    [switch]$Loop,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$SshOpts = @('-o', 'BatchMode=yes', '-o', "ConnectTimeout=$SshTimeout", '-o', 'StrictHostKeyChecking=accept-new')
$ActiveHost = $null

function Write-Log {
    param([string]$Msg, [string]$Level = 'INFO')
    $line = "[{0}] {1,-5} {2}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Msg
    Write-Host $line
    try {
        if (-not (Test-Path $Dest)) { New-Item -ItemType Directory -Path $Dest -Force | Out-Null }
        Add-Content -Path (Join-Path $Dest 'sync.log') -Value $line -Encoding UTF8
    } catch { }
}

function Invoke-Remote {
    param([string]$Command, [string]$Target = $null)
    if (-not $Target) { $Target = "$NucUser@$ActiveHost" }
    $out = & ssh @SshOpts $Target $Command 2>&1
    return @{ Code = $LASTEXITCODE; Out = ($out | Where-Object { $_ -notmatch '^Warning: Permanently added' }) }
}

function ConvertFrom-KvLines {
    param([string[]]$Lines)
    $h = @{}
    foreach ($l in $Lines) {
        if ($l -match '^\s*([A-Z][A-Z0-9_]*)=(.*)$') { $h[$matches[1]] = $matches[2].Trim() }
    }
    return $h
}

# 依次尝试候选地址，返回第一个能 ssh 通的主机
function Resolve-NucHost {
    foreach ($h in $NucHost) {
        if (-not (Test-Connection -ComputerName $h -Count 1 -Quiet -ErrorAction SilentlyContinue)) { continue }
        $r = Invoke-Remote -Command 'echo alive' -Target "$NucUser@$h"
        if ($r.Code -eq 0 -and ($r.Out -join '') -match 'alive') {
            $script:ActiveHost = $h
            return $h
        }
    }
    return $null
}

function Get-OffloadStatus {
    $r = Invoke-Remote "bash $RemoteRoot/scripts/offload.sh status --root $RemoteRoot"
    if ($r.Code -ne 0) { return $null }
    return (ConvertFrom-KvLines $r.Out)
}

function Invoke-OffloadOnce {
    $host_ = Resolve-NucHost
    if (-not $host_) {
        Write-Log ("小电脑不在线（试过 {0}），保留库存，稍后再试" -f ($NucHost -join ' / ')) 'SKIP'
        return 'offline'
    }

    $st = Get-OffloadStatus
    if (-not $st) {
        Write-Log "读取小电脑状态失败（脚本是否已部署到 $RemoteRoot/scripts/offload.sh？）" 'ERROR'
        return 'error'
    }

    $budget    = [double]$st['BUDGET_SECONDS']
    $limit     = [double]$st['LIMIT_SECONDS']
    $sessions  = [int]$st['SESSIONS']
    $bytes     = [double]$st['BYTES']
    $budgetMin = [math]::Round($budget / 60.0, 1)
    $limitMin  = [math]::Round($limit / 60.0, 1)

    if ($sessions -le 0) {
        Write-Log ("$host_ 上没有待取素材（额度 $budgetMin/$limitMin 分钟）") 'SKIP'
        return 'empty'
    }

    if (-not $Force -and $budget -lt $MinMinutes * 60) {
        Write-Log ("$host_ 额度未满：{0}/{1} 分钟，{2} 场次 {3:N1} MB 先留着继续录" -f `
                   $budgetMin, $limitMin, $sessions, ($bytes / 1MB)) 'WAIT'
        return 'notfull'
    }

    Write-Log ("$host_ 触发回传：{0} 场次 / {1:N1} MB（额度 {2}/{3} 分钟）" -f `
               $sessions, ($bytes / 1MB), $budgetMin, $limitMin)

    # 1) 小电脑打包
    $prep = Invoke-Remote "bash $RemoteRoot/scripts/offload.sh prepare --root $RemoteRoot"
    $p = ConvertFrom-KvLines $prep.Out
    if ($p['STATE'] -ne 'READY') {
        Write-Log ("打包失败：STATE={0} {1}" -f $p['STATE'], ($prep.Out -join ' ')) 'ERROR'
        return 'error'
    }
    $sha  = $p['SHA256']
    $tar  = $p['TAR']
    $size = [double]$p['BYTES']
    Write-Log ("小电脑已打包：{0}（{1:N1} MB, sha256 {2}）" -f $tar, ($size / 1MB), $sha.Substring(0, 12))

    # 2) 取回本机（先落到 .part，再改名）
    if (-not (Test-Path $Dest)) { New-Item -ItemType Directory -Path $Dest -Force | Out-Null }
    $stamp  = Get-Date -Format 'yyyyMMdd_HHmmss'
    $tmpTar = Join-Path $Dest ".incoming_$stamp.tar.gz.part"
    $target = Join-Path $Dest $stamp

    & scp @SshOpts "${NucUser}@${host_}:$tar" $tmpTar 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $tmpTar)) {
        Write-Log "scp 失败，保留小电脑库存，稍后重试" 'ERROR'
        Remove-Item $tmpTar -Force -ErrorAction SilentlyContinue
        return 'error'
    }

    # 3) 校验
    $localSize = (Get-Item $tmpTar).Length
    $localSha  = (Get-FileHash -Path $tmpTar -Algorithm SHA256).Hash.ToLower()
    if ($localSize -ne [long]$size -or $localSha -ne $sha) {
        Write-Log ("校验失败：本地 {0} 字节 / {1}，远端 {2} 字节 / {3}；不删除小电脑库存" -f `
                   $localSize, $localSha.Substring(0,12), [long]$size, $sha.Substring(0,12)) 'ERROR'
        Remove-Item $tmpTar -Force -ErrorAction SilentlyContinue
        return 'error'
    }
    Write-Log "校验通过（大小与 sha256 均一致）"

    # 4) 展开
    if (-not (Test-Path $target)) { New-Item -ItemType Directory -Path $target -Force | Out-Null }
    & tar -xzf $tmpTar -C $target
    if ($LASTEXITCODE -ne 0) {
        Write-Log "解包失败，保留小电脑库存与已下载文件供排查" 'ERROR'
        return 'error'
    }
    Remove-Item $tmpTar -Force -ErrorAction SilentlyContinue
    Write-Log ("已展开到 $target")

    # 5) 通知小电脑删除并清零额度
    $cl = Invoke-Remote "bash $RemoteRoot/scripts/offload.sh cleanup --root $RemoteRoot --sha $sha"
    $c = ConvertFrom-KvLines $cl.Out
    if ($c['STATE'] -ne 'CLEANED') {
        Write-Log ("小电脑清理失败：STATE={0}；本机已有副本，可手动清理" -f $c['STATE']) 'ERROR'
        return 'error'
    }
    Write-Log "小电脑素材已删除、额度已清零 → 允许下一次录制" 'DONE'
    return 'done'
}

# ---------------------------------------------------------------- 主循环
if ($Loop) {
    Write-Log ("开始轮询：{0}（每 {1} 秒），额度阈值 {2} 分钟，落地 {3}" -f `
               ($NucHost -join ' / '), $IntervalSec, $MinMinutes, $Dest)
    while ($true) {
        try { Invoke-OffloadOnce | Out-Null }
        catch { Write-Log "本轮异常：$($_.Exception.Message)" 'ERROR' }
        Start-Sleep -Seconds $IntervalSec
    }
} else {
    $r = Invoke-OffloadOnce
    switch ($r) {
        'offline' { exit 0 }
        'empty'   { exit 0 }
        'notfull' { exit 0 }
        'done'    { exit 0 }
        default   { exit 1 }
    }
}