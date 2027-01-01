# Development build. Resolve the DLL from this Cargo invocation even when
# target contains build scripts for several feature sets and toolchains.
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $out = $null
    $release = $null
    cargo build --locked --release --bins -p raptor-app -p raptor-package --features raptor-app/blood,raptor-package/blood --message-format=json-render-diagnostics |
        ForEach-Object {
            $message = $_ | ConvertFrom-Json
            if ($message.reason -eq 'build-script-executed' -and $message.linked_libs -contains 'dylib=raptor_blood') {
                $out = $message.out_dir
            }
            if ($message.reason -eq 'compiler-artifact' -and $message.target.name -eq 'raptor-cli' -and $message.executable) {
                $release = Split-Path -Parent $message.executable
            }
        }
    if ($LASTEXITCODE -ne 0 -or !$out -or !$release) {
        throw 'Expected the Windows Blood library and raptor-cli from the same release build.'
    }
    Copy-Item -LiteralPath (Join-Path $out 'raptor_blood.dll') -Destination $release -Force
    Write-Output "Blood build ready in $release"
} finally {
    Pop-Location
}
