# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Build pynari for the wheel of the extension, without CUDA: the module has to load on every
# machine. Nothing in the build directory of other pynari builds is touched.
param(
  [string]$Workspace = "F:/work/anari",
  [string]$Build = "F:/work/anari/build/pynari-blender",
  [string]$Python = "F:/work/anari/build/pynari-venv/Scripts/python.exe"
)
$ErrorActionPreference = "Stop"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$env:PATH = "$(Split-Path -Parent $vswhere);$env:PATH"
Import-Module (Join-Path $vsPath "Common7\Tools\Microsoft.VisualStudio.DevShell.dll")
Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null
$pybindDir = & $Python -c "import pybind11; print(pybind11.get_cmake_dir())"
cmake -S "$Workspace/pynari" -B $Build -G "Visual Studio 17 2022" -A x64 `
  "-Danari_DIR=$Workspace/install/lib/cmake/anari-0.17.0" `
  "-DPYNARI_USE_INSTALLED_PYBIND=ON" "-Dpybind11_DIR=$pybindDir" `
  "-DPython_EXECUTABLE=$Python" "-DPYBIND11_FINDPYTHON=ON" "-DPYNARI_ENABLE_CUDA=OFF"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $Build --config Release --parallel
exit $LASTEXITCODE
