# Versión para Windows (PowerShell): prueba con datos FALSOS que todo funciona (~3-5 min).
# Al final BORRA lo generado, para que no se mezcle con tus datos reales.
#   .\scripts\prueba_humo.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$env:PYTHONUTF8 = "1"
function Limpiar {
    foreach ($c in "data\raw", "data\splits", "data\cache", "salidas", "mlruns") { if (Test-Path $c) { Remove-Item -Recurse -Force $c } }
    if (Test-Path "mlflow.db") { Remove-Item -Force "mlflow.db" }
    Get-ChildItem models, figuras -Exclude ".gitkeep" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
}
function Paso($titulo, [scriptblock]$cmd) {
    Write-Host "`n== $titulo ==" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FALLÓ: $titulo  (copia el error y envíaselo a Claude)" -ForegroundColor Red; exit 1 }
}
Limpiar
Paso "Datos falsos" { python scripts/generar_datos_sinteticos.py --estudiantes 7 --sesiones 5 --frames 1 --desconocidos 80 }
Paso "Particion" { python -m src.datos.particion }
Paso "Comparar (descarga los pesos de FaceNet la primera vez)" { python -m src.galeria comparar --representaciones pixeles hog_lbp facenet:imagen facenet:fft }
Paso "Evaluar" { python -m src.galeria evaluar --confirmar-prueba }
Paso "Registrar" { python -m src.registrar_modelo registrar }
Limpiar
Write-Host "`nPRUEBA DE HUMO OK - todo funciona. Ya se borraron los datos falsos." -ForegroundColor Green
