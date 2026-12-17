# Start the Challenge Concierge Gradio UI (local + optional share link)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv")) {
    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt
}
if (Test-Path ".env") {
    Get-Content .env | Where-Object { $_ -match '^\s*([A-Z_]+)\s*=\s*([^#]*)' } | ForEach-Object {
        $v = $Matches[2].Trim(); if ($v) { Set-Item -Path "env:$($Matches[1])" -Value $v }
    }
}
.\.venv\Scripts\python gradio_app.py
