# Versión para Windows (PowerShell) de ejecutar_experimentos.sh
#   .\scripts\ejecutar_experimentos.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$env:PYTHONUTF8 = "1"
function Paso($titulo, [scriptblock]$cmd) {
    Write-Host "`n== $titulo ==" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FALLÓ: $titulo" -ForegroundColor Red; exit 1 }
}
Paso "1. Particion (1 foto sellada por estudiante)" { python -m src.datos.particion }
Paso "2. EDA y figuras" { python -m src.eda --anonimizar }
Paso "3. Ruta B en validacion (tarda varios minutos)" { python -m src.galeria comparar }
Paso "4. Analisis de frecuencias" { python -m src.galeria frecuencias }
Paso "5. PRUEBA SELLADA (una sola vez)" { python -m src.galeria evaluar --confirmar-prueba --anonimizar }
Paso "6. Registro en MLflow" { python -m src.registrar_modelo registrar }
Write-Host "`nLISTO. Resultados en la carpeta figuras\" -ForegroundColor Green
