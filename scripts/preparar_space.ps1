# Arma la carpeta ..\space_hf con lo necesario para subir la API a Hugging Face Spaces.
# Uso (desde la raiz del repo):  powershell -ExecutionPolicy Bypass -File scripts\preparar_space.ps1
$ErrorActionPreference = "Stop"
$raiz = (Resolve-Path "$PSScriptRoot\..").Path
$dest = Join-Path (Split-Path $raiz -Parent) "space_hf"

if (Test-Path $dest) { Remove-Item $dest -Recurse -Force }
New-Item -ItemType Directory -Path $dest | Out-Null

foreach ($d in @("configs", "src", "servicio")) {
    Copy-Item (Join-Path $raiz $d) (Join-Path $dest $d) -Recurse
}
Get-ChildItem $dest -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

# Galeria: models\produccion si existe; si no, models\sistema
$modelo = Join-Path $raiz "models\produccion"
if (-not (Test-Path (Join-Path $modelo "metadata.json"))) { $modelo = Join-Path $raiz "models\sistema" }
if (-not (Test-Path (Join-Path $modelo "metadata.json"))) { throw "No encuentro la galeria en models\produccion ni en models\sistema" }
New-Item -ItemType Directory -Path (Join-Path $dest "models") | Out-Null
Copy-Item $modelo (Join-Path $dest "models\produccion") -Recurse

# Nombres de los estudiantes (opcional): sin este archivo la interfaz muestra E01, E02...
New-Item -ItemType Directory -Path (Join-Path $dest "data\privado") -Force | Out-Null
$roster = Join-Path $raiz "data\privado\roster.csv"
if (Test-Path $roster) { Copy-Item $roster (Join-Path $dest "data\privado\roster.csv") }
else { Set-Content (Join-Path $dest "data\privado\LEEME.txt") "Sin roster: se muestran IDs" }

Copy-Item (Join-Path $raiz "despliegue_hf\Dockerfile") $dest
Copy-Item (Join-Path $raiz "despliegue_hf\README.md") $dest

Write-Host ""
Write-Host "Listo. Carpeta para subir: $dest" -ForegroundColor Green
Write-Host "Galeria copiada desde: $modelo"
Get-ChildItem $dest | Format-Table Name
