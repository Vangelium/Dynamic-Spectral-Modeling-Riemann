# Script Simple para Configurar GitHub
param(
    [Parameter(Mandatory=$true)]
    [string]$GitHubUsername,
    
    [Parameter(Mandatory=$false)]
    [string]$RepositoryName = "Dynamic-Spectral-Modeling-Riemann"
)

Write-Host "=== Configuracion GitHub ===" -ForegroundColor Cyan
Write-Host "Usuario: $GitHubUsername" -ForegroundColor Green
Write-Host "Repositorio: $RepositoryName" -ForegroundColor Green
Write-Host ""

# Verificar Git
if (-not (Test-Path ".git")) {
    Write-Host "ERROR: No hay repositorio Git aqui." -ForegroundColor Red
    exit 1
}

# Verificar estado
Write-Host "1. Verificando estado..." -ForegroundColor Yellow
$status = git status --porcelain
if ($status) {
    Write-Host "Hay cambios sin commitear." -ForegroundColor Yellow
    git status --short
}

# Configurar remoto
Write-Host "2. Configurando remoto..." -ForegroundColor Yellow
$repoUrl = "https://github.com/$GitHubUsername/$RepositoryName.git"
Write-Host "URL: $repoUrl" -ForegroundColor White

# Remover remoto existente si existe
git remote remove origin 2>$null

# Agregar nuevo remoto
git remote add origin $repoUrl
if ($LASTEXITCODE -eq 0) {
    Write-Host "Remoto configurado correctamente." -ForegroundColor Green
} else {
    Write-Host "Error configurando remoto." -ForegroundColor Red
    exit 1
}

# Verificar
Write-Host "3. Verificando..." -ForegroundColor Yellow
git remote -v

# Mostrar commit actual
Write-Host "4. Commit actual:" -ForegroundColor Yellow
git log --oneline -1

Write-Host ""
Write-Host "=== LISTO ===" -ForegroundColor Green
Write-Host "Para subir a GitHub:" -ForegroundColor Yellow
Write-Host "git push -u origin master" -ForegroundColor White
Write-Host ""
Write-Host "Estado del proyecto: 4/5 criterios Spec+ cumplidos" -ForegroundColor Cyan
Write-Host "- Mediana: OK 0.040%" -ForegroundColor Green
Write-Host "- P95: OK 0.041%" -ForegroundColor Green  
Write-Host "- K-factor: OK 1.0004" -ForegroundColor Green
Write-Host "- Bias: OK 0.006" -ForegroundColor Green
Write-Host "- Slope: PENDIENTE (10.56)" -ForegroundColor Red