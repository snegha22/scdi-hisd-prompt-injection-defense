# Start SCDI-HISD Backend API (port 8000) and Frontend Dashboard (port 5173)
$ErrorActionPreference = "Stop"
$env:USE_TF = "0"
$env:TOKENIZERS_PARALLELISM = "false"

Write-Host "Starting SCDI-HISD Backend API on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000" -PassThru

Write-Host "Starting SCDI-HISD Frontend on http://localhost:5173 ..." -ForegroundColor Cyan
$frontend = Start-Process -FilePath "npm" -ArgumentList "run", "dev" -WorkingDirectory "$PSScriptRoot\frontend" -PassThru

Write-Host ""
Write-Host "SCDI-HISD is running:" -ForegroundColor Green
Write-Host "  Frontend UI : http://localhost:5173"
Write-Host "  Backend API : http://127.0.0.1:8000/docs"
Write-Host "Press Ctrl+C to stop both services."

try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    if (!$backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    if (!$frontend.HasExited) { Stop-Process -Id $frontend.Id -Force }
}
