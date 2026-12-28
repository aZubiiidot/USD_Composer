<#
.SYNOPSIS
    Bootstraps USD Composer build and runtime dependencies cleanly on Windows 10/11 x64.

.DESCRIPTION
    Sets up isolated embedded Python 3.11, Python packages (excluding PyPI `usd-core`),
    OpenUSD 26.11 + MaterialX 1.39.5 + NVIDIA usd-mdl (prebuilt Release ZIP or -FromSource),
    NVIDIA MDL SDK 2026.0.2, optional NVIDIA Omni Core Materials 2.1.0, VC++ runtime check,
    optional OptiX SDK 9.1.0 detection, and compiles `usd_composer_native` via CMake.

    Note: `bc7enc_rdo` (MIT/Unlicense) is automatically fetched via CMake FetchContent
    if `third_party/bc7enc_rdo` is absent (only `bc7enc.cpp` + `rgbcx.cpp`; `ispc.exe` excluded).

.PARAMETER FromSource
    Build OpenUSD v26.11 (with MaterialX) and NVIDIA usd-mdl (with patches/plugin_loader_distiller.patch)
    from upstream source repositories instead of downloading the prebuilt SDK release archive.

.PARAMETER NoCoreMdl
    Skip downloading NVIDIA Omni Core Materials (`third_party/mdl/core/`).

.PARAMETER SkipOptiX
    Force OpenGL-only native build (`-DUC_ENABLE_OPTIX=OFF`) even if CUDA/OptiX SDK are present.

.PARAMETER SkipTests
    Skip post-build smoke/isolation verification tests.

.EXAMPLE
    .\bootstrap_deps.ps1

.EXAMPLE
    .\bootstrap_deps.ps1 -FromSource -NoCoreMdl
#>

[CmdletBinding()]
param(
    [switch]$FromSource,
    [switch]$NoCoreMdl,
    [switch]$SkipOptiX,
    [switch]$SkipTests,
    [string]$PythonNugetUrl = "https://www.nuget.org/api/v2/package/python/3.11.9",
    [string]$SdkArchiveUrl = "https://github.com/aZubiiidot/USD_Composer/releases/download/sdk-openusd-26.11-win64/usdcomposer-sdk-openusd26.11-usdmdl-win64.zip",
    [string]$SdkArchiveSha256 = "31fd1129a178db47f352edf5df5fa7c8a9063242eb90ce58cbee0ce4c1adb1f0",
    [string]$MdlSdkUrl = "https://github.com/NVIDIA/MDL-SDK/releases/download/2026.0.2/mdl-sdk-2026.0.2-391700.2276-nt-x86-64.zip",
    [string]$MdlSdkSha256 = "",
    [string]$CoreMdlUrl = "https://github.com/aZubiiidot/USD_Composer/releases/download/sdk-openusd-26.11-win64/omni-core-materials-2.1.0.zip",
    [string]$CoreMdlSha256 = "1014e511c1f26d76c1ec99b4c011a8423e8fa79b1414e4df0b3332c657411cc2",
    [string]$VcRedistUrl = "https://aka.ms/vs/17/release/vc_redist.x64.exe",
    [string]$CMakeGenerator = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $RepoRoot

function Invoke-IsolatedEnv {
    $env:PATH = ($env:PATH -split ';' | Where-Object { $_ -and ($_ -notmatch 'Houdini|Side Effects|\\hfs') }) -join ';'
    $env:PYTHONNOUSERSITE = "1"
    $env:PYTHONPATH = ""
    $env:OCIO = ""
}

function Invoke-Native {
    <# Runs an external command safely under Windows PowerShell 5.1 ErrorActionPreference=Stop without 2>&1 traps. #>
    param(
        [Parameter(Mandatory = $true)][scriptblock]$Command,
        [string]$FailureMessage = "",
        [switch]$Quiet
    )
    $prevEap = $ErrorActionPreference
    $global:LASTEXITCODE = 0
    try {
        $ErrorActionPreference = "Continue"
        if ($Quiet) {
            & $Command 1>$null 2>$null
        } else {
            & $Command | Out-Host
        }
        $rc = [int]$LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prevEap
    }
    if ($FailureMessage -and $rc -ne 0) {
        throw "$FailureMessage (exit code: $rc)"
    }
    return $rc
}

function Verify-FileSha256 {
    param([string]$FilePath, [string]$ExpectedSha256)
    if ([string]::IsNullOrWhiteSpace($ExpectedSha256)) {
        Write-Warning "No SHA-256 checksum supplied for $FilePath; skipping digest verification."
        return
    }
    $actual = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToUpperInvariant()
    $expected = $ExpectedSha256.Trim().ToUpperInvariant()
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch for ${FilePath}: expected $expected, got $actual"
    }
    Write-Host "[OK] SHA-256 verified for $(Split-Path -Leaf $FilePath)" -ForegroundColor Green
}

function Get-DownloadFile {
    param([string]$Url, [string]$OutFile, [string]$Sha256 = "")
    Write-Host "[DL] Downloading $Url -> $OutFile" -ForegroundColor Cyan
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
    Verify-FileSha256 -FilePath $OutFile -ExpectedSha256 $Sha256
}

try {
    Invoke-IsolatedEnv
    $RuntimeDir = Join-Path $RepoRoot "runtime\python"
    $PythonExe = Join-Path $RuntimeDir "python.exe"
    $ThirdPartyDir = Join-Path $RepoRoot "third_party"
    $OpenUsdDir = Join-Path $ThirdPartyDir "OpenUSD-SDK"
    $UsdMdlDir = Join-Path $ThirdPartyDir "usd-mdl"
    $MdlSdkDir = Join-Path $ThirdPartyDir "MDL-SDK-2026.0.2-391700.2276-nt-x86-64"
    $CoreMdlDir = Join-Path $ThirdPartyDir "mdl\core"
    $TmpDlDir = Join-Path ([System.IO.Path]::GetTempPath()) ("usdcomposer_bootstrap_" + $PID)
    New-Item -ItemType Directory -Path $ThirdPartyDir, $TmpDlDir -Force | Out-Null

    # ------------------------------------------------------------------
    # 1. Portable Python 3.11 Runtime (with Include/ + libs/ for CMake)
    # ------------------------------------------------------------------
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        Write-Host "[1/8] Bootstrapping portable Python 3.11 into runtime\python\..." -ForegroundColor Yellow
        $pyPkgZip = Join-Path $TmpDlDir "python311-nuget.zip"
        Get-DownloadFile -Url $PythonNugetUrl -OutFile $pyPkgZip
        $pyExtract = Join-Path $TmpDlDir "py_extract"
        Expand-Archive -LiteralPath $pyPkgZip -DestinationPath $pyExtract -Force
        $toolsDir = Join-Path $pyExtract "tools"
        if (-not (Test-Path -LiteralPath (Join-Path $toolsDir "python.exe"))) {
            throw "Downloaded Python archive did not contain tools\python.exe"
        }
        New-Item -ItemType Directory -Path $RuntimeDir -Force | Out-Null
        Copy-Item -Path (Join-Path $toolsDir "*") -Destination $RuntimeDir -Recurse -Force
    } else {
        Write-Host "[1/8] Found Python runtime: $PythonExe" -ForegroundColor Green
    }

    # Ensure `import site` is active if a python311._pth file exists
    Get-ChildItem -Path $RuntimeDir -Filter "*._pth" -ErrorAction SilentlyContinue | ForEach-Object {
        $pthText = Get-Content -LiteralPath $_.FullName -Raw
        if ($pthText -match '#import site') {
            $pthText = $pthText -replace '#import site', 'import site'
            Set-Content -LiteralPath $_.FullName -Value $pthText -Encoding ASCII
        }
    }

    # Ensure pip is available
    if ((Invoke-Native { & $PythonExe -s -m pip --version } -Quiet) -ne 0) {
        Write-Host "      Bootstrapping pip via ensurepip..."
        [void](Invoke-Native { & $PythonExe -s -m ensurepip --upgrade } -FailureMessage "ensurepip failed.")
    }

    # ------------------------------------------------------------------
    # 2. Python Requirements (NEVER install PyPI usd-core!)
    # ------------------------------------------------------------------
    Write-Host "[2/8] Installing Python dependencies from requirements.txt..." -ForegroundColor Yellow
    if ((Invoke-Native { & $PythonExe -s -m pip show usd-core } -Quiet) -eq 0) {
        throw "Detected PyPI 'usd-core' in $RuntimeDir! Uninstall it (`python -m pip uninstall -y usd-core`) so custom OpenUSD ABI & usdMdl are preserved."
    }
    [void](Invoke-Native { & $PythonExe -s -m pip install --no-user -r (Join-Path $RepoRoot "requirements.txt") } -FailureMessage "pip install failed.")

    # ------------------------------------------------------------------
    # 3. Clean Windows 11 C++ Runtime / OpenMP / Intel TBB Verification
    #    - OpenUSD & usd_composer_native require MSVCP140*.dll, CONCRT140.dll,
    #      and VCOMP140.DLL (OpenMP `/openmp`). On virgin Windows 11 machines
    #      without Visual Studio installed, install vc_redist.x64.exe OR ensure
    #      PySide6's VC++ DLLs aren't relied upon before `import PySide6`.
    #    - Note on tbb12.dll ABI: OpenUSD bundles tbb12.dll 2021.12.0 while
    #      pyoidn bundles tbb12.dll 2023.1.0. Never put pyoidn/oidn/bin ahead of
    #      third_party/OpenUSD-SDK/bin in PATH; renderer/__init__.py isolates order.
    # ------------------------------------------------------------------
    Write-Host "[3/8] Checking VC++ 2015-2022 Runtime & OpenMP (VCOMP140.DLL)..." -ForegroundColor Yellow
    $sys32 = [Environment]::GetFolderPath("System")
    $needVcRedist = -not (
        (Test-Path (Join-Path $sys32 "MSVCP140.dll")) -and
        (Test-Path (Join-Path $sys32 "CONCRT140.dll")) -and
        (Test-Path (Join-Path $sys32 "VCOMP140.DLL"))
    )
    if ($needVcRedist) {
        Write-Warning "System VC++ / OpenMP runtime DLLs missing in System32. Downloading vc_redist.x64.exe..."
        $vcExe = Join-Path $TmpDlDir "vc_redist.x64.exe"
        Get-DownloadFile -Url $VcRedistUrl -OutFile $vcExe
        Write-Host "      Running vc_redist.x64.exe /install /passive /norestart (elevation may be required)..."
        Start-Process -FilePath $vcExe -ArgumentList "/install", "/passive", "/norestart" -Wait
    } else {
        Write-Host "      [OK] System MSVCP140/CONCRT140/VCOMP140 present." -ForegroundColor Green
    }

    # ------------------------------------------------------------------
    # 4. OpenUSD v26.11 + MaterialX 1.39.5 + NVIDIA usd-mdl
    # ------------------------------------------------------------------
    $NeedUsdSdk = -not (Test-Path -LiteralPath (Join-Path $OpenUsdDir "pxrConfig.cmake"))
    $NeedUsdMdl = -not (Test-Path -LiteralPath (Join-Path $UsdMdlDir "lib\cmake\usdMdl\usdMdlConfig.cmake"))

    if ($NeedUsdSdk -or $NeedUsdMdl) {
        if ($FromSource) {
            Write-Host "[4/8] Building OpenUSD v26.11 (with MaterialX) + NVIDIA usd-mdl from source..." -ForegroundColor Yellow
            $srcUsd = Join-Path $ThirdPartyDir "_build_openusd\OpenUSD"
            if (-not (Test-Path -LiteralPath $srcUsd)) {
                New-Item -ItemType Directory -Path (Split-Path $srcUsd) -Force | Out-Null
                [void](Invoke-Native { git clone --branch v26.11 --depth 1 https://github.com/PixarAnimationStudios/OpenUSD.git $srcUsd } -FailureMessage "Failed to clone OpenUSD v26.11")
            }
            if ($NeedUsdSdk) {
                [void](Invoke-Native {
                    & $PythonExe (Join-Path $srcUsd "build_scripts\build_usd.py") `
                        --materialx --no-tests --no-docs --no-examples --no-tutorials --no-imaging --no-usdview --build-shared --build-variant release `
                        $OpenUsdDir
                } -FailureMessage "OpenUSD source build failed.")
            }
            $srcMdlPlug = Join-Path $ThirdPartyDir "_build_usd_mdl\usd-mdl"
            if (-not (Test-Path -LiteralPath $srcMdlPlug)) {
                New-Item -ItemType Directory -Path (Split-Path $srcMdlPlug) -Force | Out-Null
                [void](Invoke-Native { git clone --depth 1 https://github.com/NVIDIA-Omniverse/usd-mdl.git $srcMdlPlug } -FailureMessage "Failed to clone NVIDIA usd-mdl")
                $patchFile = Join-Path $RepoRoot "patches\plugin_loader_distiller.patch"
                if (Test-Path -LiteralPath $patchFile) {
                    Push-Location $srcMdlPlug
                    try {
                        [void](Invoke-Native { git apply $patchFile } -FailureMessage "Failed to apply patches/plugin_loader_distiller.patch")
                    }
                    finally {
                        Pop-Location
                    }
                }
            }
            if ($NeedUsdMdl) {
                if (-not (Test-Path -LiteralPath (Join-Path $MdlSdkDir "include\mi\mdl_sdk.h"))) {
                    throw "Building usd-mdl from source requires MDL SDK at $MdlSdkDir first."
                }
                $mdlPlugBuild = Join-Path $ThirdPartyDir "_build_usd_mdl\build"
                $genArgs = if ($CMakeGenerator) { @("-G", $CMakeGenerator) } else { @() }
                $usdFwd = $OpenUsdDir.Replace('\', '/')
                $tbbDir = "$usdFwd/lib/cmake/TBB"
                $mtlxDir = "$usdFwd/lib/cmake/MaterialX"
                $mdlFwd = $MdlSdkDir.Replace('\', '/')
                $mdlConfigDir = "$mdlFwd/share/mdl"
                $mdlPlugFwd = $UsdMdlDir.Replace('\', '/')
                $pyFwd = $PythonExe.Replace('\', '/')
                if (-not (Test-Path -LiteralPath "$tbbDir/TBBConfig.cmake")) {
                    throw "TBBConfig.cmake not found under $tbbDir"
                }
                if (-not (Test-Path -LiteralPath "$mdlConfigDir/mdl-config.cmake")) {
                    throw "mdl-config.cmake not found under $mdlConfigDir"
                }
                [void](Invoke-Native {
                    cmake -S $srcMdlPlug -B $mdlPlugBuild @genArgs -A x64 `
                        "-DCMAKE_PREFIX_PATH=$usdFwd;$usdFwd/lib/cmake;$mdlFwd;$mdlConfigDir" `
                        "-Dpxr_DIR=$usdFwd" `
                        "-DTBB_DIR=$tbbDir" `
                        "-DMaterialX_DIR=$mtlxDir" `
                        "-Dmdl_DIR=$mdlConfigDir" `
                        "-DPython3_EXECUTABLE=$pyFwd" `
                        "-DCMAKE_INSTALL_PREFIX=$mdlPlugFwd"
                } -FailureMessage "usd-mdl CMake configure failed.")
                [void](Invoke-Native { cmake --build $mdlPlugBuild --config Release } -FailureMessage "usd-mdl CMake build failed.")
                [void](Invoke-Native { cmake --install $mdlPlugBuild --config Release } -FailureMessage "usd-mdl source build failed.")
            }
        } else {
            Write-Host "[4/8] Downloading prebuilt OpenUSD 26.11 + MaterialX + usd-mdl SDK archive..." -ForegroundColor Yellow
            $sdkZip = Join-Path $TmpDlDir "usdcomposer-sdk.zip"
            Get-DownloadFile -Url $SdkArchiveUrl -OutFile $sdkZip -Sha256 $SdkArchiveSha256
            Expand-Archive -LiteralPath $sdkZip -DestinationPath $ThirdPartyDir -Force
        }
    } else {
        Write-Host "[4/8] Found OpenUSD-SDK and usd-mdl under third_party\." -ForegroundColor Green
    }

    # Dynamically generate relocatable openusd_sdk.pth
    $PxrSite = Join-Path $OpenUsdDir "Lib\site-packages"
    if (Test-Path -LiteralPath (Join-Path $PxrSite "pxr")) {
        $SitePkgs = Join-Path $RuntimeDir "Lib\site-packages"
        New-Item -ItemType Directory -Path $SitePkgs -Force | Out-Null
        $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText((Join-Path $SitePkgs "openusd_sdk.pth"), ($PxrSite.TrimEnd("`r", "`n") + "`r`n"), $Utf8NoBom)
        Write-Host "      [OK] Wrote relocatable openusd_sdk.pth (UTF-8 no-BOM) -> $PxrSite" -ForegroundColor Green
    } else {
        Write-Warning "OpenUSD Python bindings not found at $PxrSite\pxr"
    }

    # Make prebuilt pxrConfig.cmake & pxrTargets.cmake paths relocatable
    $pxrCfg = Join-Path $OpenUsdDir "pxrConfig.cmake"
    if (Test-Path -LiteralPath $pxrCfg) {
        $cfgRaw = Get-Content -LiteralPath $pxrCfg -Raw
        $escapedPy = $PythonExe.Replace("\", "/")
        if ($cfgRaw -notmatch [regex]::Escape($PythonExe) -and $cfgRaw -notmatch [regex]::Escape($escapedPy)) {
            Write-Host "      Patching pxrConfig.cmake relocatable paths -> $PythonExe"
            $pyLib = (Join-Path $RuntimeDir "libs\python311.lib").Replace("\", "/")
            $pyInc = (Join-Path $RuntimeDir "Include").Replace("\", "/")
            $cfgRaw = [regex]::Replace($cfgRaw, '(?s)(if\s*\(\s*NOT\s+DEFINED\s+Python3_EXECUTABLE\s*\)\s+if\s*\(\s*NOT\s+)\[\[[^\]]*\]\](\s+STREQUAL\s+""\s*\)\s+set\s*\(\s*Python3_EXECUTABLE\s+)\[\[[^\]]*\]\]', { param($m) $m.Groups[1].Value + "[[$escapedPy]]" + $m.Groups[2].Value + "[[$escapedPy]]" })
            $cfgRaw = [regex]::Replace($cfgRaw, '(?s)(if\s*\(\s*NOT\s+DEFINED\s+Python3_LIBRARY\s*\)\s+if\s*\(\s*NOT\s+)\[\[[^\]]*\]\](\s+STREQUAL\s+""\s*\)\s+set\s*\(\s*Python3_LIBRARY\s+)\[\[[^\]]*\]\]', { param($m) $m.Groups[1].Value + "[[$pyLib]]" + $m.Groups[2].Value + "[[$pyLib]]" })
            $cfgRaw = [regex]::Replace($cfgRaw, '(?s)(if\s*\(\s*NOT\s+DEFINED\s+Python3_INCLUDE_DIR\s*\)\s+if\s*\(\s*NOT\s+)\[\[[^\]]*\]\](\s+STREQUAL\s+""\s*\)\s+set\s*\(\s*Python3_INCLUDE_DIR\s+)\[\[[^\]]*\]\]', { param($m) $m.Groups[1].Value + "[[$pyInc]]" + $m.Groups[2].Value + "[[$pyInc]]" })
            $cfgRaw = [regex]::Replace($cfgRaw, '(?i)\[\[[^\]]*[/\\]lib[/\\]cmake[/\\]MaterialX\]\]', { param($m) '[[${PXR_CMAKE_DIR}/lib/cmake/MaterialX]]' })
            $cfgRaw = [regex]::Replace($cfgRaw, '(?i)"[A-Za-z]:[/\\][^"]*[/\\]include"', { param($m) '"${PXR_CMAKE_DIR}/include"' })
            if ($cfgRaw -notmatch 'TBB_DIR' -and $cfgRaw -match 'find_dependency\(TBB') {
                $cfgRaw = $cfgRaw.Replace('find_dependency(TBB', 'if (NOT DEFINED TBB_DIR AND EXISTS "${PXR_CMAKE_DIR}/lib/cmake/TBB/TBBConfig.cmake")' + "`n        set(TBB_DIR " + '"${PXR_CMAKE_DIR}/lib/cmake/TBB")' + "`n    endif()`n    find_dependency(TBB")
            }
            [System.IO.File]::WriteAllText($pxrCfg, $cfgRaw, (New-Object System.Text.UTF8Encoding($false)))
        }
    }
    $pxrTargets = Join-Path $OpenUsdDir "cmake\pxrTargets.cmake"
    if (Test-Path -LiteralPath $pxrTargets) {
        $ptRaw = Get-Content -LiteralPath $pxrTargets -Raw
        $ptNew = [regex]::Replace($ptRaw, ';[A-Za-z]:[/\\][^";]*(?i:include[^";]*)', { param($m) ';${Python3_INCLUDE_DIRS}' })
        $ptNew = [regex]::Replace($ptNew, 'INTERFACE_SYSTEM_INCLUDE_DIRECTORIES\s+"[A-Za-z]:[/\\][^"]+"', { param($m) 'INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${Python3_INCLUDE_DIRS}"' })
        if ($ptNew -ne $ptRaw) {
            [System.IO.File]::WriteAllText($pxrTargets, $ptNew, (New-Object System.Text.UTF8Encoding($false)))
        }
    }

    # ------------------------------------------------------------------
    # 5. NVIDIA MDL SDK 2026.0.2 & Optional Omni Core Materials 2.1.0
    # ------------------------------------------------------------------
    if (-not (Test-Path -LiteralPath (Join-Path $MdlSdkDir "include\mi\mdl_sdk.h"))) {
        Write-Host "[5/8] Downloading NVIDIA MDL SDK 2026.0.2..." -ForegroundColor Yellow
        $mdlZip = Join-Path $TmpDlDir "mdl-sdk.zip"
        Get-DownloadFile -Url $MdlSdkUrl -OutFile $mdlZip -Sha256 $MdlSdkSha256
        Expand-Archive -LiteralPath $mdlZip -DestinationPath $ThirdPartyDir -Force
        # Remove CC-BY-ND documentation images per MDL SDK LICENSE_IMAGES.md
        foreach ($img in @("doc\images\mdl_material_examples.jpg", "doc\images\mdl_local_coordinates.jpg", "doc\images\mdl_icon.png")) {
            $imgPath = Join-Path $MdlSdkDir $img
            if (Test-Path -LiteralPath $imgPath) { Remove-Item -LiteralPath $imgPath -Force }
        }
    } else {
        Write-Host "[5/8] Found NVIDIA MDL SDK: $MdlSdkDir" -ForegroundColor Green
    }

    if (-not $NoCoreMdl) {
        if (-not (Test-Path -LiteralPath (Join-Path $CoreMdlDir "Base"))) {
            Write-Host "      Downloading NVIDIA Omni Core Materials v2.1.0 (use -NoCoreMdl to skip)..." -ForegroundColor Yellow
            try {
                $cmZip = Join-Path $TmpDlDir "omni-core-materials.zip"
                Get-DownloadFile -Url $CoreMdlUrl -OutFile $cmZip -Sha256 $CoreMdlSha256
                $cmExtract = Join-Path $TmpDlDir "core_mdl_extract"
                Expand-Archive -LiteralPath $cmZip -DestinationPath $cmExtract -Force
                $targetSrc = $null
                if (Test-Path -LiteralPath (Join-Path $cmExtract "Base")) {
                    $targetSrc = $cmExtract
                } else {
                    $srcSub = Get-ChildItem -Path $cmExtract -Directory | Select-Object -First 1
                    if ($null -ne $srcSub) {
                        if (Test-Path -LiteralPath (Join-Path $srcSub.FullName "Base")) {
                            $targetSrc = $srcSub.FullName
                        } elseif (Test-Path -LiteralPath (Join-Path $srcSub.FullName "mdl\core\Base")) {
                            $targetSrc = Join-Path $srcSub.FullName "mdl\core"
                        } else {
                            $targetSrc = $srcSub.FullName
                        }
                    }
                }
                if ($targetSrc) {
                    New-Item -ItemType Directory -Path $CoreMdlDir -Force | Out-Null
                    Copy-Item -Path (Join-Path $targetSrc "*") -Destination $CoreMdlDir -Recurse -Force
                }
            } catch {
                Write-Warning "Failed to download optional NVIDIA Omni Core Materials from $CoreMdlUrl ($($_.Exception.Message)). Continuing without third_party\mdl\core\; built-in MaterialX, UsdPreviewSurface, and custom MDL shaders still work, or populate $CoreMdlDir manually."
            }
        } else {
            Write-Host "      [OK] Found Omni Core Materials: $CoreMdlDir" -ForegroundColor Green
        }
    } else {
        Write-Host "      Skipping Omni Core Materials (-NoCoreMdl set)."
    }

    # ------------------------------------------------------------------
    # 6. GPU / CUDA / OptiX SDK 9.1.0 Detection & Native C++20/CUDA Release Build
    #    (bc7enc_rdo is handled automatically via CMake FetchContent if missing)
    # ------------------------------------------------------------------
    Write-Host "[6/8] Detecting GPU, CUDA & OptiX SDK 9.1.0 and configuring native CMake build..." -ForegroundColor Yellow
    $OptixSwitch = "ON"
    if ($SkipOptiX) {
        $OptixSwitch = "OFF"
        Write-Host "      -SkipOptiX requested -> configuring OpenGL 4.5 Lookdev build (-DUC_ENABLE_OPTIX=OFF)."
    } else {
        $gpuNames = @()
        try {
            $gpus = Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue
            if ($null -eq $gpus) {
                $gpus = Get-WmiObject -Class Win32_VideoController -ErrorAction SilentlyContinue
            }
            $gpuNames = @($gpus | ForEach-Object { $_.Name } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
        } catch {
            $gpuNames = @()
        }
        $hasNvidiaGpu = [bool]($gpuNames | Where-Object { $_ -match 'NVIDIA' })
        $gpuSummary = if ($gpuNames.Count -gt 0) { $gpuNames -join ', ' } else { 'unknown' }

        $optixCand = $env:OPTIX_SDK_DIR
        if (-not $optixCand) { $optixCand = $env:OptiX_INSTALL_DIR }
        if (-not $optixCand) { $optixCand = "C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0" }
        $hasOptix = $false
        try {
            $hasOptix = [bool](Test-Path -LiteralPath (Join-Path $optixCand "include\optix.h") -ErrorAction SilentlyContinue)
        } catch {
            $hasOptix = $false
        }

        $nvccCmd = Get-Command nvcc -ErrorAction SilentlyContinue
        $nvccExe = if ($nvccCmd) { $nvccCmd.Source } else { $null }
        if (-not $nvccExe -and $env:CUDA_PATH) {
            $candNvcc = Join-Path $env:CUDA_PATH "bin\nvcc.exe"
            if (Test-Path -LiteralPath $candNvcc -ErrorAction SilentlyContinue) { $nvccExe = $candNvcc }
        }
        if (-not $nvccExe) {
            $cudaToolkitRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
            if (Test-Path -LiteralPath $cudaToolkitRoot -ErrorAction SilentlyContinue) {
                $nvccHit = Get-ChildItem -Path (Join-Path $cudaToolkitRoot "v*\bin\nvcc.exe") -ErrorAction SilentlyContinue |
                    Sort-Object FullName -Descending |
                    Select-Object -First 1
                if ($nvccHit) { $nvccExe = $nvccHit.FullName }
            }
        }
        $hasNvcc = -not [string]::IsNullOrWhiteSpace($nvccExe)

        if ($gpuNames.Count -gt 0 -and -not $hasNvidiaGpu -and [string]::IsNullOrWhiteSpace($env:OPTIX_SDK_DIR)) {
            $OptixSwitch = "OFF"
            Write-Host "      Non-NVIDIA GPU detected ($gpuSummary); configuring OpenGL 4.5 Lookdev build (OptiX/CUDA not required)." -ForegroundColor Cyan
        } elseif ($hasOptix -and $hasNvcc) {
            $OptixSwitch = "ON"
            if (-not $nvccCmd -and $nvccExe) {
                $nvccBin = Split-Path -Parent $nvccExe
                if ($nvccBin -and (Test-Path -LiteralPath $nvccBin)) {
                    $env:PATH = "$nvccBin;$env:PATH"
                }
            }
            Write-Host "      [OK] NVIDIA GPU + CUDA + OptiX SDK found; enabling RTX backend ($gpuSummary | nvcc: $nvccExe | OptiX: $optixCand)." -ForegroundColor Green
        } else {
            $OptixSwitch = "OFF"
            $missing = @()
            if (-not $hasNvcc) { $missing += "CUDA Toolkit 12.6+ (nvcc)" }
            if (-not $hasOptix) { $missing += "OptiX SDK 9.1.0 ($optixCand)" }
            $missingText = $missing -join " and "
            Write-Warning "Detected GPU ($gpuSummary), missing $missingText -> configuring OpenGL 4.5 Lookdev build (-DUC_ENABLE_OPTIX=OFF). Install the missing component(s) and re-run .\bootstrap_deps.ps1 later to enable RTX Path Tracing."
        }
    }

    $BuildDir = Join-Path $RepoRoot "native\build"
    $genArgs = if ($CMakeGenerator) { @("-G", $CMakeGenerator) } else { @() }
    [void](Invoke-Native {
        cmake -S (Join-Path $RepoRoot "native") -B $BuildDir @genArgs -A x64 `
            "-DPython_EXECUTABLE=$PythonExe" `
            "-DPython3_EXECUTABLE=$PythonExe" `
            "-DTBB_DIR=$($OpenUsdDir.Replace('\', '/'))/lib/cmake/TBB" `
            "-DMaterialX_DIR=$($OpenUsdDir.Replace('\', '/'))/lib/cmake/MaterialX" `
            "-Dmdl_DIR=$($MdlSdkDir.Replace('\', '/'))/share/mdl" `
            "-DUC_ENABLE_OPTIX=$OptixSwitch"
    } -FailureMessage "CMake configure failed.")

    Write-Host "[7/8] Building usd_composer_native (Release)..." -ForegroundColor Yellow
    [void](Invoke-Native { cmake --build $BuildDir --config Release -- /m:4 /nr:false /v:minimal } -FailureMessage "CMake Release build failed.")

    # ------------------------------------------------------------------
    # 7. Isolated Smoke Verification
    # ------------------------------------------------------------------
    if (-not $SkipTests) {
        Write-Host "[8/8] Running isolated smoke verification..." -ForegroundColor Yellow
        $SmokeDllDirs = @(
            (Join-Path $OpenUsdDir "bin"),
            (Join-Path $OpenUsdDir "lib"),
            (Join-Path $UsdMdlDir "lib"),
            (Join-Path $UsdMdlDir "plugin\usd"),
            (Join-Path $MdlSdkDir "bin"),
            (Join-Path $MdlSdkDir "lib")
        ) | Where-Object { Test-Path -LiteralPath $_ }
        if ($SmokeDllDirs.Count -gt 0) {
            $env:PATH = (($SmokeDllDirs -join ';') + ';' + $env:PATH)
        }
        [void](Invoke-Native { & $PythonExe -s -B -X faulthandler -c "from pxr import Usd; import usd_composer.renderer.usd_composer_native as n; print('OpenUSD:', Usd.GetVersion(), Usd.__file__, 'OptiX:', n.has_optix_support(), 'MDL:', n.has_mdl_sdk(), 'MtlX:', n.mtlx_shadergen_available())" } -FailureMessage "Native import verification failed.")

        if ((Test-Path -LiteralPath (Join-Path $CoreMdlDir "Base")) -and (Test-Path -LiteralPath (Join-Path $MdlSdkDir "include\mi\mdl_sdk.h"))) {
            [void](Invoke-Native { & $PythonExe -s -B -X faulthandler -m unittest tests.test_standalone_isolation -v } -FailureMessage "test_standalone_isolation failed.")
        }
    } else {
        Write-Host "[8/8] Smoke tests skipped (-SkipTests)."
    }

    Write-Host "`nBootstrap complete. Start USD Composer with .\run_composer.bat" -ForegroundColor Green
}
finally {
    if ($TmpDlDir -and (Test-Path -LiteralPath $TmpDlDir)) {
        Remove-Item -LiteralPath $TmpDlDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
