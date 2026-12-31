param([Parameter(Mandatory)][ValidateSet('hip','cuda')] [string]$Vendor,
      [Parameter(Mandatory)] [string]$Source,
      [string]$ExistingBuild, [string]$GpuTargets, [int]$Jobs=4, [switch]$ConfigureOnly)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/..").Path
$build = "$root/target/llama-$Vendor"
if (!$ExistingBuild) { $build += '-source' }
$source = (Resolve-Path -LiteralPath $Source).Path
if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    $where = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs = & $where -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw 'Install Visual Studio x64 C++ build tools' }
    Push-Location "$vs/VC/Auxiliary/Build"
    try {
        $settings = & $env:ComSpec /d /c 'vcvars64.bat >nul && set'
        if ($LASTEXITCODE) { throw 'Unable to set x64 environment' }
        foreach ($line in $settings) {
            if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
        }
    } finally { Pop-Location }
}
$options = @("-DRAPTOR_VENDOR=$Vendor", "-DLLAMA_SOURCE=$source", '-DLLAMA_BUILD=', '-DCMAKE_BUILD_TYPE=Release')
if ($Vendor -eq 'hip') {
    if (!$env:HIP_PATH) { throw 'Set HIP_PATH to the AMD HIP SDK' }
    $sdk = (Resolve-Path -LiteralPath $env:HIP_PATH).Path
    $env:PATH = "$sdk/bin;$env:PATH"
    $options += @("-DCMAKE_C_COMPILER=$sdk/bin/clang.exe","-DCMAKE_CXX_COMPILER=$sdk/bin/clang++.exe","-DCMAKE_PREFIX_PATH=$sdk")
    $options += @('-DGGML_HIP_GRAPHS=ON', '-DGGML_HIP_NO_VMM=ON', '-DGGML_HIP_RCCL=OFF')
    if ($GpuTargets) { $options += "-DGPU_TARGETS=$GpuTargets" }
} elseif ($GpuTargets) { $options += "-DCMAKE_CUDA_ARCHITECTURES=$GpuTargets" }
if ($ExistingBuild) { $options += "-DLLAMA_BUILD=$((Resolve-Path -LiteralPath $ExistingBuild).Path)" }
cmake -G Ninja -S "$root/crates/raptor-engine/llama" -B $build @options
if ($LASTEXITCODE) { throw 'llama.cpp configuration failed' }
if ($ConfigureOnly) { return }
cmake --build $build --target raptor_llama --parallel $Jobs
if ($LASTEXITCODE) { throw 'llama.cpp bridge build failed' }
$bin = if ($ExistingBuild) { "$ExistingBuild/bin" } else { "$build/bin" }
$dest = "$root/target/release/backends/llama-$Vendor"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
foreach ($lib in @('ggml','ggml-base','ggml-cpu',"ggml-$Vendor",'llama','llama-common')) {
    Copy-Item -LiteralPath "$bin/$lib.dll" -Destination $dest -Force
}
Copy-Item -LiteralPath "$source/licenses/LICENSE-jsonhpp" -Destination $dest -Force
Copy-Item -LiteralPath "$source/LICENSE" -Destination "$dest/LICENSE.llama.cpp" -Force
Copy-Item -LiteralPath "$build/raptor_llama.dll" -Destination $dest -Force
Write-Output "Built $Vendor backend in $dest"
