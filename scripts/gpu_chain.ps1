# Ouroboros GPU chain: runs the forge experiments one after another, detached from any chat.
#
# Start (from any PowerShell). WMI makes it a child of the WMI service, outside the caller's process tree and
# console, so closing or interrupting the terminal (or a Claude Code chat) that launched it can't stop it:
#   Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Minimized -File D:\Ouroboros\scripts\gpu_chain.ps1'; CurrentDirectory='D:\Ouroboros'}
# Watch:    Get-Content D:\Ouroboros\runs\forge\chain.log -Tail 20 -Wait
# Stop after the current step:  New-Item D:\Ouroboros\runs\forge\CHAIN_STOP
# Stop now: close the minimized "gpu_chain" PowerShell window, or kill the chain and its python (see README).
#
# Each step resumes from its own state.json, so a stopped or crashed step continues where it left off.
# A failed step is retried once after 60 s (the RTX 5060 sometimes throws a transient "CUDA error: unknown").
# If it fails twice, the chain stops so a broken run is not silently followed by the next one.
# -From <step> skips the steps before it (e.g. -From kod_s0 after the replication runs have finished).

param([string]$From = '')
$ErrorActionPreference = 'Continue'
$root = 'D:\Ouroboros'
Set-Location $root
$fpy  = Join-Path $root '.forge-venv\Scripts\python.exe'
$dir  = Join-Path $root 'runs\forge'
$log  = Join-Path $dir 'chain.log'
$stop = Join-Path $dir 'CHAIN_STOP'
$pidf = Join-Path $dir 'chain.pid'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$host.UI.RawUI.WindowTitle = 'gpu_chain'
# A stray Ctrl+C killed the first launch (2026-12-10 23:40) without any log line, because PowerShell stops a
# script on Ctrl+C. Treat it as input instead; if the python step dies from it, the retry below resumes it.
try { [Console]::TreatControlCAsInput = $true } catch { }

function Write-ChainLog($m) {
    Add-Content -Path $log -Value ('{0} [chain] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m)
}

$steps = @(
    @{ name = 'rep_s1';  exe = $fpy;     args = '-m ouroboros.forge --run rep_s1 --seed 1' },
    @{ name = 'rep_s2';  exe = $fpy;     args = '-m ouroboros.forge --run rep_s2 --seed 2' },
    @{ name = 'kod_s0';  exe = $fpy;     args = '-m ouroboros.forge.loop_kod --run kod_s0 --seed 0' },
    @{ name = 'kod_s1';  exe = $fpy;     args = '-m ouroboros.forge.loop_kod --run kod_s1 --seed 1' },   # pre-registered H6/H7 (2026-12-11)
    @{ name = 'summary'; exe = $fpy;     args = '-m ouroboros.forge.summary' }   # full path: WMI-started processes may lack the user PATH
)

Remove-Item $stop -ErrorAction SilentlyContinue      # a leftover stop file from an earlier chain must not stop this one
Set-Content -Path $pidf -Value $PID
if ($From) {
    $i = [array]::FindIndex($steps, [Predicate[object]]{ param($x) $x.name -eq $From })
    if ($i -lt 0) { Write-ChainLog "unknown -From step '$From'"; exit 1 }
    $steps = $steps[$i..($steps.Count - 1)]
}
Write-ChainLog "start (pid $PID) steps: $(($steps | ForEach-Object { $_.name }) -join ', ')"
foreach ($s in $steps) {
    if (Test-Path $stop) { Write-ChainLog "CHAIN_STOP found; not starting $($s.name)"; break }
    $flog = Join-Path $dir "$($s.name)\forge.log"         # forge runs end their log with "done. Report: ..."
    if ((Test-Path $flog) -and (Select-String -Path $flog -Pattern 'done\. Report:' -Quiet)) {
        Write-ChainLog "step $($s.name): already finished, skipped"
        continue
    }
    $ok = $false
    for ($try = 1; $try -le 2; $try++) {
        Write-ChainLog "step $($s.name): try $try"
        # cmd does the redirection: Windows PowerShell 5.1 would wrap the child's stderr lines in error records
        cmd /c "`"$($s.exe)`" $($s.args) >> `"$log`" 2>&1"
        $rc = $LASTEXITCODE
        Write-ChainLog "step $($s.name): exit code $rc"
        if ($rc -eq 0) { $ok = $true; break }
        if (Test-Path $stop) { break }
        Start-Sleep -Seconds 60
    }
    if (-not $ok) { Write-ChainLog "step $($s.name) did not finish; chain stopped"; break }
}
Write-ChainLog 'end'
Remove-Item $pidf -ErrorAction SilentlyContinue
