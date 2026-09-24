# Daily live run: one paper step for the agents, then mirror their book onto Upbit.
# Real orders go out only after `arm-live`; otherwise upbit-sync --live stops before sending anything.
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "data\daily.log"
"==== $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
python -m darwinbot --config deploy/live.yaml run *>&1 | Out-File -Append -Encoding utf8 $log
python -m darwinbot --config deploy/live.yaml upbit-sync --live *>&1 | Out-File -Append -Encoding utf8 $log
