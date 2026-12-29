# Prepare a local pack and benchmark report. Nothing is uploaded.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-z0-9][a-z0-9-]{0,79}$')][string]$Id,
    [Parameter(Mandatory)][ValidatePattern('^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$')][string]$Version,
    [Parameter(Mandatory)][string]$Name,
    [Parameter(Mandatory)][string]$Notes,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Gpu,
    [string]$Examples,
    [string]$Pack
)

$ErrorActionPreference = 'Stop'
if ($Examples -and $Pack) { throw 'Choose a pack file or training examples.' }
if ($Id -cne $Id.ToLowerInvariant()) { throw 'Use a lowercase model ID.' }
$Model = (Resolve-Path -LiteralPath $Model).Path
if ($Examples) { $Examples = (Resolve-Path -LiteralPath $Examples).Path }
if ($Pack) { $Pack = (Resolve-Path -LiteralPath $Pack).Path }
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $dest = "drive/models/$Id/$Version"
    if (Test-Path -LiteralPath $dest) { throw "Choose a new version. $dest already exists." }
    $device = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*$Gpu*" })
    if ($device.Count -ne 1) { throw 'Specify one installed GPU by name.' }
    $cli = (Resolve-Path target/release/raptor-cli.exe).Path
    $stage = New-Item -ItemType Directory -Path ("target/drafter-" + [guid]::NewGuid().ToString('N'))
    Write-Output "Working files in $($stage.FullName)"
    $file = Join-Path $stage.FullName 'pack.raptor'
    if ($Pack) {
        Copy-Item -LiteralPath $Pack -Destination $file
    } else {
        $extra = @()
        if ($Examples) { $extra = @($Examples) }
        cargo run --locked --release -p raptor-engine --example raptor_pack -- $Model $file @extra
        if ($LASTEXITCODE) { throw 'Pack build failed.' }
    }
    $hash = (Get-FileHash -LiteralPath $file).Hash
    $catalog = Get-Content -LiteralPath drive/catalog.json -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($catalog.packs.sha256 -contains $hash) { throw 'This identical pack has already been registered.' }
    $flags = @()
    if ((Get-Content -Raw -LiteralPath $file | ConvertFrom-Json).target.arch -eq 'qwen4exp') {
        $flags = @('--require-mtp')
    }
    $runs = Join-Path $stage.FullName 'runs.jsonl'
    python scripts/gpu_bench.py --cli $cli --candidate-cli $cli --drive-pack $file --model $Model --gpu $Gpu --driver $device[0].DriverVersion --ctx 16384 --tokens 96 --workloads audit code copy @flags --out $runs
    if ($LASTEXITCODE) { throw 'Review the benchmark before adding this version.' }
    $info = [ordered]@{
        name = $Name
        engine = (Get-Content drive/version.txt -Raw).Trim()
        min_engine = '1.1.0'
        tested = (Get-Date -Format 'yyyy-MM-dd')
        notes = $Notes
    }
    [IO.File]::WriteAllText((Join-Path $stage.FullName 'details.json'), ($info | ConvertTo-Json) + "`n", [Text.UTF8Encoding]::new($false))
    New-Item -ItemType Directory -Path $dest | Out-Null
    Copy-Item -LiteralPath $file, $runs, (Join-Path $stage.FullName 'details.json') -Destination $dest
    python scripts/drafters.py
    if ($LASTEXITCODE) { throw "Catalog validation failed. Review the new files in $dest." }
    Write-Output "Review $dest/README.md and git status before publishing."
} finally {
    Pop-Location
}
