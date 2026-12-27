@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

rem Isolate embedded runtime from system Houdini/Side Effects DLLs, user site-packages, and OCIO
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
set "SDK_ROOT=%~dp0third_party"
if exist "!SDK_ROOT!\MDL-SDK-2026.0.2-391700.2276-nt-x86-64\lib\" set "PATH=!SDK_ROOT!\MDL-SDK-2026.0.2-391700.2276-nt-x86-64\lib;!PATH!"
if exist "!SDK_ROOT!\MDL-SDK-2026.0.2-391700.2276-nt-x86-64\bin\" set "PATH=!SDK_ROOT!\MDL-SDK-2026.0.2-391700.2276-nt-x86-64\bin;!PATH!"
if exist "!SDK_ROOT!\usd-mdl\plugin\usd\" set "PATH=!SDK_ROOT!\usd-mdl\plugin\usd;!PATH!"
if exist "!SDK_ROOT!\usd-mdl\lib\" set "PATH=!SDK_ROOT!\usd-mdl\lib;!PATH!"
if exist "!SDK_ROOT!\OpenUSD-SDK\lib\" set "PATH=!SDK_ROOT!\OpenUSD-SDK\lib;!PATH!"
if exist "!SDK_ROOT!\OpenUSD-SDK\bin\" set "PATH=!SDK_ROOT!\OpenUSD-SDK\bin;!PATH!"
set PYTHONNOUSERSITE=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHONPATH=
set OCIO=

"%~dp0runtime\python\python.exe" -s -B -X faulthandler -m usd_composer.main %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] USD Composer exited with code %RC%.
    pause
)
endlocal & exit /b %RC%
