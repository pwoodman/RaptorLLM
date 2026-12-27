# Copy a local RaptorLLM build or extracted Windows release without starting the server.
[CmdletBinding()]
param(
    [string]$Source,
    [string]$Destination = (Join-Path $env:LOCALAPPDATA 'Programs\RaptorLLM'),
    [switch]$NoShortcuts
)

$ErrorActionPreference = 'Stop'
if (-not $Source) {
    $Source = Join-Path $PSScriptRoot 'target\release'
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'RaptorLLM.exe')) {
        $Source = $PSScriptRoot
    }
}
$names = @('RaptorLLM.exe', 'raptor-cli.exe')
foreach ($name in $names) {
    if (-not (Test-Path -LiteralPath (Join-Path $Source $name) -PathType Leaf)) {
        throw "Missing $name. Build the release first or pass -Source with the extracted release folder."
    }
}
$Destination = [IO.Path]::GetFullPath($Destination)
$Source = (Resolve-Path -LiteralPath $Source).Path
if ($Source -eq $Destination -or $Destination -eq [IO.Path]::GetPathRoot($Destination)) { throw 'Choose a separate installation folder.' }
$packaged = Test-Path -LiteralPath (Join-Path $Source 'version.txt')
$files = $names + @('LICENSE', 'README.md', 'ASSET-LICENSES.txt', 'THIRD-PARTY.md', 'THIRD-PARTY-LICENSES.txt', 'RaptorLLM.html')
if ($packaged) {
    $files += @('install.ps1','update.ps1','Update RaptorLLM.cmd','START-HERE.txt','docs\KV-COMPARISON.md',
        'docs\RAPTOR-DRIVE.md','drive\Muse-Glimmer-1.5-30B.raptor','drive\Qwen4-35B-A3B.raptor',
        'RaptorLLM-q8.cmd','RaptorLLM-hk8v4.cmd','RaptorLLM-tq3.cmd','RaptorLLM-tq3v2.cmd','version.txt')
}
foreach ($name in $names) {
    $path = Join-Path $Destination $name
    if (Test-Path -LiteralPath $path) {
        try { [IO.File]::Open($path,'Open','ReadWrite','None').Dispose() }
        catch { throw "Close RaptorLLM and raptor-cli before updating ($path)." }
    }
}
[IO.Directory]::CreateDirectory($Destination) | Out-Null
$backup = Join-Path $Destination ('.rollback-' + [Guid]::NewGuid().ToString('N'))
$changed = @()
$keepBackup = $false
try {
    foreach ($name in $files) {
        $file = Join-Path $Source $name
        if (!$packaged -and !(Test-Path -LiteralPath $file -PathType Leaf)) { continue }
        $dst = Join-Path $Destination $name
        $old = Join-Path $backup $name
        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dst)) | Out-Null
        if (Test-Path -LiteralPath $dst -PathType Leaf) {
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($old)) | Out-Null
            [IO.File]::Copy($dst,$old)
        }
        $changed += $name
        [IO.File]::Copy($file,$dst,$true)
    }
} catch {
    $problem = $_
    foreach ($name in $changed) {
        $dst = Join-Path $Destination $name
        $old = Join-Path $backup $name
        try {
            if (Test-Path -LiteralPath $old -PathType Leaf) { [IO.File]::Copy($old,$dst,$true) }
            elseif (Test-Path -LiteralPath $dst -PathType Leaf) { Remove-Item -LiteralPath $dst -Force }
        } catch { $keepBackup = $true; Write-Warning "Restore $name from $backup." }
    }
    throw $problem
} finally {
    if (!$keepBackup -and (Test-Path -LiteralPath $backup) -and
        [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($backup)) -eq $Destination.TrimEnd('\') -and
        [IO.Path]::GetFileName($backup) -match '^\.rollback-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $backup -Recurse -Force
    }
}
if ($packaged -and !$NoShortcuts) {
    $shell = New-Object -ComObject WScript.Shell
    $menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'RaptorLLM Engine'
    [IO.Directory]::CreateDirectory($menu) | Out-Null
    foreach ($app in @('RaptorLLM.exe','Update RaptorLLM.cmd')) {
        $link = $shell.CreateShortcut((Join-Path $menu ([IO.Path]::ChangeExtension($app,'.lnk'))))
        $link.TargetPath = Join-Path $Destination $app
        $link.WorkingDirectory = $Destination
        $link.Save()
    }
}
Write-Output "Installed RaptorLLM in $Destination. Open RaptorLLM.exe when ready."
