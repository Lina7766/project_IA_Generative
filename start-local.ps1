$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (!(Test-Path $python)) { throw 'Installer les dépendances dans .venv (voir README).' }
docker compose up -d --wait
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python -m src.maintenance
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8502 --server.headless=true --server.maxUploadSize=25 --server.enableXsrfProtection=true
exit $LASTEXITCODE
