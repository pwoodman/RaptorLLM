# Release assets must match GitHub's HTTPS API digest before extraction or execution.
[CmdletBinding()]
param([switch]$CheckOnly, [switch]$NoShortcuts)
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ProgressPreference = 'SilentlyContinue'
$installed = [version](Get-Content -LiteralPath (Join-Path $PSScriptRoot 'version.txt') -Raw).Trim()
$release = Invoke-RestMethod -Uri 'https://api.github.com/repos/pwoodman/RaptorLLM/releases/latest' -Headers @{ 'User-Agent'='RaptorLLM-Updater' } -TimeoutSec 30
if ($release.tag_name -notmatch '^v(\d+\.\d+\.\d+)$' -or $release.draft -or $release.prerelease) { throw 'Unrecognized stable release.' }
$next = [version]$release.tag_name.Substring(1)
if ($next -le $installed) { Write-Output "RaptorLLM $installed is up to date."; return }
$name = "RaptorLLM-v$next-x86_64-windows.zip"
$asset = @($release.assets | Where-Object { $_.name -ceq $name })
if ($asset.Count -ne 1 -or $asset[0].digest -notmatch '^sha256:[A-Fa-f0-9]{64}$') { throw 'Windows release or SHA-256 digest is missing.' }
Write-Output "RaptorLLM $next is available (installed $installed)."
if ($CheckOnly) { return }
$temp = Join-Path ([IO.Path]::GetTempPath()) ('RaptorUpdate-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $temp | Out-Null
try {
    $zip = Join-Path $temp $name
    $url = "https://github.com/pwoodman/RaptorLLM/releases/download/v$next/$name"
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip -TimeoutSec 300
    if ((Get-Item -LiteralPath $zip).Length -ne $asset[0].size -or
        ('sha256:' + (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash) -ne $asset[0].digest) {
        throw 'Windows release checksum mismatch. No changes were made.'
    }
    $stage = Join-Path $temp 'payload'
    Expand-Archive -LiteralPath $zip -DestinationPath $stage
    if ((Get-Content -LiteralPath (Join-Path $stage 'version.txt') -Raw).Trim() -cne $next.ToString()) { throw 'Release version mismatch.' }
    & (Join-Path $stage 'install.ps1') -Source $stage -Destination $PSScriptRoot -NoShortcuts:$NoShortcuts
    Write-Output "Updated RaptorLLM to $next."
} finally {
    if ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($temp)) -eq [IO.Path]::GetTempPath().TrimEnd('\') -and
        [IO.Path]::GetFileName($temp) -match '^RaptorUpdate-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $temp -Recurse -Force
    }
}
