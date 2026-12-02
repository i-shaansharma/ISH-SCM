$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot
& "$projectRoot\.venv\Scripts\python.exe" "$projectRoot\showcase_dashboard.py"
