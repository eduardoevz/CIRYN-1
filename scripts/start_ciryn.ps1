<#
.SYNOPSIS
    Lanzador local de 1 comando para CIRYN-1 Local Studio (API FastAPI + Next.js).
.DESCRIPTION
    Arranca el backend local en http://127.0.0.1:8000 y la aplicacion web compilada
    en http://127.0.0.1:3000, abre el navegador predeterminado al estar listos y
    detiene ambos procesos limpiamente con Ctrl+C.
#>
param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000,
    [ValidateSet("start", "dev")]
    [string]$Mode = "start",
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  CIRYN-1 Local Studio (100% offline, CPU FP32)" -ForegroundColor Cyan
Write-Host "  API: http://127.0.0.1:$ApiPort  |  Web: http://127.0.0.1:$WebPort" -ForegroundColor Gray
Write-Host "============================================================" -ForegroundColor Cyan

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($Url)
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
                if ($resp.StatusCode -eq 200) {
                    Start-Process $Url
                    break
                }
            } catch {
                # Esperando arranque de Next.js
            }
        }
    } -ArgumentList "http://127.0.0.1:$WebPort" | Out-Null
}

uv run python scripts/start_ciryn_local.py --api-port $ApiPort --web-port $WebPort --mode $Mode
