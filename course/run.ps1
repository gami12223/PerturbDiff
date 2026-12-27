param(
 [ValidateSet('smoke','validation','test','both','preview')][string]$Part='both',
 [string]$Python='python',
 [int]$Batch=64,
 [string]$Out='runs',
 [switch]$Fetch
)
$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='3'
$env:OPENBLAS_NUM_THREADS='1'
function Invoke-CourseModule {
    param([string]$Module,[string[]]$Options=@())
    Write-Host "python -B -u -m $Module $Options" -ForegroundColor Cyan
    & $Python -B -u -m $Module @Options
    Write-Host "exit=$LASTEXITCODE" -ForegroundColor Cyan
    if($LASTEXITCODE -ne 0){ throw "$Module failed" }
}
if($Fetch){
    Invoke-CourseModule course.assets @('--download')
    Invoke-CourseModule course.prepare
}
Invoke-CourseModule course.check
if($Part -eq 'smoke'){
    Invoke-CourseModule course.frozen
} else {
    Invoke-CourseModule course.evaluate @($Part,'--batch',"$Batch",'--out',$Out)
    if($Part -in 'both','test'){
        Invoke-CourseModule course.metrics @("$Out/test")
    }
}
