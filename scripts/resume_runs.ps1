# Relaunch Ouroboros runs after a reboot or power loss. Called at logon by the Task Scheduler task
# "Ouroboros resume runs" (added 2026-12-11 after two outages in one day: a Windows Update restart, then a flat battery).
#
#   Remove the task:  Unregister-ScheduledTask -TaskName 'Ouroboros resume runs' -Confirm:$false
#   Run it by hand:   powershell -NoProfile -ExecutionPolicy Bypass -File D:\Ouroboros\scripts\resume_runs.ps1
#
# - Waits until the laptop is on AC power: starting GPU training on battery is how the runs died the second time.
# - Starts only what isn't running (v1's LOCK file, the chain's chain.pid), so running it twice is harmless.
# - Launches through WMI, so the runs don't depend on this script or any terminal staying alive.
# - The GPU chain skips experiments that already finished, so an empty queue costs only a few seconds.

$root = 'D:\Ouroboros'
$log  = Join-Path $root 'runs\resume.log'
function Write-ResumeLog($m) { Add-Content -Path $log -Value ('{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) }

function Test-PidAlive($file) {
    if (-not (Test-Path $file)) { return $false }
    $p = 0
    if (-not [int]::TryParse(((Get-Content $file -TotalCount 1) -split '\s+')[0], [ref]$p)) { return $false }
    $proc = Get-Process -Id $p -ErrorAction SilentlyContinue      # name check: Windows reuses PIDs of dead processes
    return [bool]($proc -and $proc.ProcessName -in @('python', 'powershell'))
}

function Start-Detached($cmd) {
    $si = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]7 } -ClientOnly
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $cmd; CurrentDirectory = $root; ProcessStartupInformation = $si }
    return "rc=$($r.ReturnValue) pid=$($r.ProcessId)"
}

Add-Type -AssemblyName System.Windows.Forms
$waited = $false
while ([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -ne 'Online') {
    if (-not $waited) { Write-ResumeLog 'on battery: waiting for AC power before starting runs'; $waited = $true }
    Start-Sleep -Seconds 60
}
Write-ResumeLog 'on AC power'

$py = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'     # full paths: WMI may not have the user PATH
if (Test-PidAlive (Join-Path $root 'runs\mind\LOCK')) {
    Write-ResumeLog 'v1 (mind) already running'
} else {
    Write-ResumeLog ('v1 (mind) started: ' + (Start-Detached "`"$py`" -m ouroboros live --run mind --hours 10"))
}
if (Test-PidAlive (Join-Path $root 'runs\forge\chain.pid')) {
    Write-ResumeLog 'GPU chain already running'
} else {
    Write-ResumeLog ('GPU chain started: ' + (Start-Detached "powershell.exe -NoProfile -ExecutionPolicy Bypass -File $root\scripts\gpu_chain.ps1"))
}
