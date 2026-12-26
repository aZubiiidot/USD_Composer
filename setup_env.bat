@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PY=%~dp0runtime\python\python.exe"
if not exist "%PY%" (
    echo [ERROR] Portable Python runtime not found at: %PY%
    echo Run .\bootstrap_deps.ps1 first to install Python 3.11 and SDK dependencies.
    exit /b 1
)

rem Strip Houdini / Side Effects directories from PATH to avoid OpenUSD ABI collisions
set "CLEAN_PATH="
for %%P in ("%PATH:;=" "%") do (
    set "ITEM=%%~P"
    if not "!ITEM!"=="" (
        echo "!ITEM!" | findstr /I /C:"Houdini" /C:"Side Effects" >nul
        if errorlevel 1 (
            if defined CLEAN_PATH (
                set "CLEAN_PATH=!CLEAN_PATH!;!ITEM!"
            ) else (
                set "CLEAN_PATH=!ITEM!"
            )
        )
    )
)
set "PATH=!CLEAN_PATH!"
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set OCIO=

set "SDK_PXR_SITE=%~dp0third_party\OpenUSD-SDK\Lib\site-packages"
if exist "%SDK_PXR_SITE%\pxr" (
    echo [INFO] Custom OpenUSD-SDK detected at third_party\OpenUSD-SDK\Lib\site-packages\pxr
    set "SITE_PKGS=%~dp0runtime\python\Lib\site-packages"
    if not exist "!SITE_PKGS!" mkdir "!SITE_PKGS!"
    >"!SITE_PKGS!\openusd_sdk.pth" echo !SDK_PXR_SITE!
    echo [INFO] Updated openusd_sdk.pth ^(usd-core excluded from requirements.txt^).
) else (
    echo [WARN] Custom OpenUSD-SDK pxr not found at %SDK_PXR_SITE%\pxr
)

"%PY%" -s -m pip show usd-core >nul 2>&1
if not errorlevel 1 (
    echo [WARN] PyPI usd-core is installed in runtime\python and may shadow custom OpenUSD-SDK pxr!
)

echo Installing/updating dependencies from requirements.txt into runtime\python\...
"%PY%" -s -m pip install --no-user -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo [ERROR] pip install failed.
    exit /b 1
)

echo Done. Launch USD Composer using run_composer.bat.
endlocal
