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
set PYTHONNOUSERSITE=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHONPATH=
set OCIO=

"%~dp0runtime\python\python.exe" -s -B -X faulthandler -m usd_composer.main %*
endlocal
