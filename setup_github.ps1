# Script de Configuración Automática para GitHub
# Dynamic Spectral Modeling Project

param(
    [Parameter(Mandatory=$true)]
    [string]$GitHubUsername,
    
    [Parameter(Mandatory=$false)]
    [string]$RepositoryName = "dynamic-spectral-modeling"
)

Write-Host "=== Configuración de GitHub para Dynamic Spectral Modeling ===" -ForegroundColor Cyan
Write-Host "Usuario: $GitHubUsername" -ForegroundColor Green
Write-Host "Repositorio: $RepositoryName" -ForegroundColor Green
Write-Host ""

# Verificar que estamos en un repositorio Git
if (-not (Test-Path ".git")) {
    Write-Host "ERROR: No se encontró un repositorio Git en el directorio actual." -ForegroundColor Red
    Write-Host "Asegúrate de estar en el directorio del proyecto." -ForegroundColor Yellow
    exit 1
}

# Verificar estado del repositorio
Write-Host "1. Verificando estado del repositorio local..." -ForegroundColor Yellow
$gitStatus = git status --porcelain
if ($gitStatus) {
    Write-Host "ADVERTENCIA: Hay cambios sin commitear:" -ForegroundColor Yellow
    git status --short
    Write-Host ""
    $continue = Read-Host "¿Deseas continuar de todos modos? (y/N)"
    if ($continue -ne "y" -and $continue -ne "Y") {
        Write-Host "Operación cancelada." -ForegroundColor Red
        exit 1
    }
}

# Verificar si ya existe un remoto
Write-Host "2. Verificando configuración de remotos..." -ForegroundColor Yellow
$existingRemote = git remote get-url origin 2>$null
if ($existingRemote) {
    Write-Host "ADVERTENCIA: Ya existe un remoto configurado:" -ForegroundColor Yellow
    Write-Host "  $existingRemote" -ForegroundColor White
    $overwrite = Read-Host "¿Deseas sobrescribirlo? (y/N)"
    if ($overwrite -eq "y" -or $overwrite -eq "Y") {
        git remote remove origin
        Write-Host "Remoto anterior eliminado." -ForegroundColor Green
    } else {
        Write-Host "Operación cancelada." -ForegroundColor Red
        exit 1
    }
}

# Configurar el remoto de GitHub
Write-Host "3. Configurando remoto de GitHub..." -ForegroundColor Yellow
$repoUrl = "https://github.com/$GitHubUsername/$RepositoryName.git"
Write-Host "URL del repositorio: $repoUrl" -ForegroundColor White

try {
    git remote add origin $repoUrl
    Write-Host "✓ Remoto configurado exitosamente." -ForegroundColor Green
} catch {
    Write-Host "ERROR: No se pudo configurar el remoto." -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}

# Verificar la configuración
Write-Host "4. Verificando configuración..." -ForegroundColor Yellow
git remote -v

# Mostrar información del commit actual
Write-Host "5. Información del commit actual:" -ForegroundColor Yellow
$lastCommit = git log --oneline -1
Write-Host "  $lastCommit" -ForegroundColor White

# Preguntar si desea hacer push
Write-Host ""
Write-Host "=== LISTO PARA SUBIR A GITHUB ===" -ForegroundColor Cyan
Write-Host "El repositorio local está configurado y listo." -ForegroundColor Green
Write-Host ""
Write-Host "IMPORTANTE:" -ForegroundColor Yellow
Write-Host "1. Asegúrate de haber creado el repositorio '$RepositoryName' en GitHub" -ForegroundColor White
Write-Host "2. El repositorio debe estar VACÍO (sin README, .gitignore, o LICENSE)" -ForegroundColor White
Write-Host ""

$doPush = Read-Host "¿Deseas hacer push ahora? (y/N)"
if ($doPush -eq "y" -or $doPush -eq "Y") {
    Write-Host "6. Subiendo código a GitHub..." -ForegroundColor Yellow
    
    try {
        # Hacer push con seguimiento de la rama
        git push -u origin master
        
        Write-Host ""
        Write-Host "=== ¡ÉXITO! ===" -ForegroundColor Green
        Write-Host "El proyecto ha sido subido exitosamente a GitHub." -ForegroundColor Green
        Write-Host "URL del repositorio: https://github.com/$GitHubUsername/$RepositoryName" -ForegroundColor Cyan
        Write-Host ""
        Write-Host "Próximos pasos recomendados:" -ForegroundColor Yellow
        Write-Host "1. Visita el repositorio en GitHub para verificar" -ForegroundColor White
        Write-Host "2. Configura topics y descripción del repositorio" -ForegroundColor White
        Write-Host "3. Considera agregar badges al README.md" -ForegroundColor White
        Write-Host "4. Continúa con la corrección de pendiente (slope)" -ForegroundColor White
        
    } catch {
        Write-Host ""
        Write-Host "ERROR durante el push:" -ForegroundColor Red
        Write-Host $_.Exception.Message -ForegroundColor Red
        Write-Host ""
        Write-Host "Posibles causas:" -ForegroundColor Yellow
        Write-Host "1. El repositorio no existe en GitHub" -ForegroundColor White
        Write-Host "2. No tienes permisos de escritura" -ForegroundColor White
        Write-Host "3. El repositorio no está vacío" -ForegroundColor White
        Write-Host "4. Problemas de autenticación" -ForegroundColor White
        Write-Host ""
        Write-Host "Solución manual:" -ForegroundColor Cyan
        Write-Host "git push -u origin master" -ForegroundColor White
    }
} else {
    Write-Host ""
    Write-Host "Configuración completada." -ForegroundColor Green
    Write-Host "Para subir manualmente más tarde, ejecuta:" -ForegroundColor Yellow
    Write-Host "git push -u origin master" -ForegroundColor White
}

Write-Host ""
Write-Host "=== Estado del Proyecto ===" -ForegroundColor Cyan
Write-Host "Criterios Spec+ cumplidos: 4/5" -ForegroundColor Green
Write-Host "- Mediana: OK 0.040% (menor o igual a 0.15%)" -ForegroundColor Green
Write-Host "- P95: OK 0.041% (menor o igual a 0.30%)" -ForegroundColor Green
Write-Host "- K-factor: OK 1.0004 (0.5-1.5)" -ForegroundColor Green
Write-Host "- Bias: OK 0.006 (rango -0.1 a 0.1)" -ForegroundColor Green
Write-Host "- Slope: FAIL 10.56 (debe ser menor o igual a -0.5) - PENDIENTE" -ForegroundColor Red
Write-Host ""