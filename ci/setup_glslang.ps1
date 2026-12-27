# Match the Windows release shader compiler. Only glslang.exe is needed.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$zip = Join-Path $env:RUNNER_TEMP 'glslang-16.7.0.zip'
$dir = Join-Path $env:RUNNER_TEMP 'glslang-16.7.0'
Invoke-WebRequest -Uri 'https://github.com/KhronosGroup/glslang/releases/download/16.7.0/glslang-16.7.0-windows-x86_64-release.zip' -OutFile $zip -UseBasicParsing
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '33ac52645145fe2f31f4d7bd451d9b5b8843a38d43efb8945aab49cc9fe28ae1') {
    throw 'Unexpected glslang download digest.'
}
Expand-Archive -LiteralPath $zip -DestinationPath $dir
Copy-Item -LiteralPath "$dir/bin/glslang.exe" -Destination "$dir/bin/glslangValidator.exe"
& "$dir/bin/glslangValidator.exe" --version
if ($LASTEXITCODE) { throw 'Unable to run glslangValidator.' }
Add-Content -LiteralPath $env:GITHUB_PATH -Value "$dir/bin"
