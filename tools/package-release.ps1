<#
.SYNOPSIS
    Packages clean, zero-game-files MERLIN release artifacts for Windows x64:
      1. MERLIN-<Version>-Setup.exe                (standalone self-contained installer)
      2. MERLIN-<Version>-portable-windows-x64.zip (extract-and-run portable archive)
      3. MERLIN-<Version>-SHA256SUMS.txt           (SHA-256 checksums for GitHub Releases)

.DESCRIPTION
    Stages launch.exe, GameSetup.exe, uninstall.exe, runner\bin\* (merlin.exe, FSR, XeSS,
    DittoSR, D3D12 Agility SDK, shader-replace, SDL3, VC runtime DLLs), and runner\virage\*
    (unmodified VIrage headless bundle + GPL-3.0 notices) from the install folder, plus
    presets\*, runner\options.ini, runner\controls.ini, runner\bindings.ini, README.md,
    CHANGELOG.md, CREDITS.md and LICENSE from the repo, and runner\BUILD.txt with its
    release/build/date lines stamped with -Version. Strictly excludes game files, user saves,
    logs, and local shader caches.

    Layout: <RepoDir> (parent of tools\), <WorkspaceRoot>\installed (-InstallDir),
    <WorkspaceRoot>\dist (-OutDir). The installer stub (-StubExe) defaults to
    <RepoDir>\target\installer\MERLIN-Setup.exe, built from installer\main.rs.

.EXAMPLE
    .\tools\package-release.ps1 -Version v3.0.0
#>
param(
    [string]$Version = "",
    [string]$WorkspaceRoot = "",
    [string]$InstallDir = "",
    [string]$StubExe = "",
    [string]$OutDir = "",
    [switch]$AllowMissingVirage
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($WorkspaceRoot)) {
    $WorkspaceRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $WorkspaceRoot "dist"
}
$RepoDir = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = Join-Path $WorkspaceRoot "installed"
}
$RunnerDir = Join-Path $InstallDir "runner"
if ([string]::IsNullOrWhiteSpace($StubExe)) {
    $StubExe = Join-Path $RepoDir "target\installer\MERLIN-Setup.exe"
}

if ([string]::IsNullOrWhiteSpace($Version)) {
    Push-Location $RepoDir
    try {
        $Version = (git describe --tags --always --dirty).Trim()
    } finally {
        Pop-Location
    }
}

if ($Version -match '-dirty$') {
    throw "Version gate failed: refusing to package dirty version '$Version'. Commit and tag cleanly before packaging."
}

# Git source hygiene guardrail: refuse packaging if any VIrage binaries/tracks or golden saves are tracked in Git.
$trackedForbidden = @(git -C $RepoDir ls-files | Where-Object {
    $_ -match '(^|[\\/])virage[\\/]|(^|[\\/])VIrage\.(asi|dll|ini)$|(^|[\\/])VIrage-App\.exe$|\.flight$|(^|[\\/])presets[\\/]golden([\\/]|$)'
})
if ($trackedForbidden.Count -gt 0) {
    throw "Source hygiene violation: external VIrage or golden-save files are tracked in Git:`n  $($trackedForbidden -join "`n  ")"
}

$PortableName = "MERLIN-$Version-portable-windows-x64"
$StageDir = Join-Path $OutDir $PortableName
$PortableZip = Join-Path $OutDir "$PortableName.zip"
$StandaloneExe = Join-Path $OutDir "MERLIN-$Version-Setup.exe"
$ChecksumsPath = Join-Path $OutDir "MERLIN-$Version-SHA256SUMS.txt"

if (-not (Test-Path $StubExe)) {
    throw "Required installer stub missing: $StubExe (build installer\main.rs into it first, or pass -StubExe)"
}

# Pre-packaging binary & HUD version gate: verify merlin.exe was rebuilt on the clean tagged commit.
$MerlinExe = Join-Path $RunnerDir "bin\merlin.exe"
if (-not (Test-Path $MerlinExe)) {
    throw "Required runtime binary missing: $MerlinExe"
}
$cliVer = (& $MerlinExe --version).Trim()
if ($LASTEXITCODE -ne 0 -or $cliVer -ne "MERLIN $Version") {
    throw "Version gate failed: '$MerlinExe --version' returned '$cliVer' (exit=$LASTEXITCODE), expected 'MERLIN $Version'. Commit, tag '$Version', and rebuild merlin.exe before packaging."
}
$exeBytes = [System.IO.File]::ReadAllBytes($MerlinExe)
$exeText = [System.Text.Encoding]::ASCII.GetString($exeBytes)
$dirtyHits = @([regex]::Matches($exeText, "v\d+\.\d+\.\d+-dirty") | ForEach-Object { $_.Value } | Sort-Object -Unique)
if ($dirtyHits.Count -gt 0) {
    throw "Version gate failed: embedded -dirty version string(s) found in merlin.exe: $($dirtyHits -join ', ')"
}
if ($exeText -notmatch [regex]::Escape($Version)) {
    throw "Version gate failed: expected version '$Version' not found in merlin.exe binary strings."
}
$TargetReleaseExe = Join-Path $RepoDir "target\release\merlin.exe"
if (Test-Path $TargetReleaseExe) {
    $hTarget = (Get-FileHash -Algorithm SHA256 -Path $TargetReleaseExe).Hash
    $hInstalled = (Get-FileHash -Algorithm SHA256 -Path $MerlinExe).Hash
    if ($hTarget -ne $hInstalled) {
        throw "Version gate failed: SHA-256 mismatch between target\release\merlin.exe ($hTarget) and installed copy ($hInstalled)."
    }
}

if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
if (Test-Path $PortableZip) { Remove-Item $PortableZip -Force }
if (Test-Path $StandaloneExe) { Remove-Item $StandaloneExe -Force }
if (Test-Path $ChecksumsPath) { Remove-Item $ChecksumsPath -Force }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

# 1. Top-level portable files & docs (note: no stub MERLIN-Setup.exe inside the portable ZIP)
$topFiles = @(
    @{ Src = (Join-Path $InstallDir "launch.exe"); Dst = (Join-Path $StageDir "launch.exe") },
    @{ Src = (Join-Path $InstallDir "GameSetup.exe"); Dst = (Join-Path $StageDir "GameSetup.exe") },
    @{ Src = (Join-Path $InstallDir "uninstall.exe"); Dst = (Join-Path $StageDir "uninstall.exe") },
    @{ Src = (Join-Path $RepoDir "README.md"); Dst = (Join-Path $StageDir "README.md") },
    @{ Src = (Join-Path $RepoDir "CHANGELOG.md"); Dst = (Join-Path $StageDir "CHANGELOG.md") },
    @{ Src = (Join-Path $RepoDir "CREDITS.md"); Dst = (Join-Path $StageDir "CREDITS.md") },
    @{ Src = (Join-Path $RepoDir "LICENSE"); Dst = (Join-Path $StageDir "LICENSE") }
)
foreach ($f in $topFiles) {
    if (-not (Test-Path $f.Src)) {
        throw "Required release file missing: $($f.Src)"
    }
    Copy-Item $f.Src $f.Dst -Force
}

# 2. Runtime payload (runner\bin + config templates; NEVER cache/, data/, or logs/)
$StageRunner = Join-Path $StageDir "runner"
New-Item -ItemType Directory -Path $StageRunner -Force | Out-Null
Copy-Item (Join-Path $RunnerDir "bin") (Join-Path $StageRunner "bin") -Recurse -Force
$StageLegacyPm = Join-Path $StageRunner "bin\presentmon"
if (Test-Path $StageLegacyPm) { Remove-Item $StageLegacyPm -Recurse -Force }
Copy-Item (Join-Path $RepoDir "presets\options.ini") (Join-Path $StageRunner "options.ini") -Force
Copy-Item (Join-Path $RepoDir "presets\controls.ini") (Join-Path $StageRunner "controls.ini") -Force
Copy-Item (Join-Path $RepoDir "presets\bindings.ini") (Join-Path $StageRunner "bindings.ini") -Force
# BUILD.txt: stamp release/build/date with this version so a stale install copy never ships.
$buildLines = Get-Content (Join-Path $RunnerDir "BUILD.txt")
$today = (Get-Date).ToString("yyyy-MM-dd")
$buildLines = $buildLines | ForEach-Object {
    if ($_ -match '^release: ') { "release: $Version" }
    elseif ($_ -match '^build: MERLIN-\S+(.*)$') { "build: MERLIN-$Version$($Matches[1])" }
    elseif ($_ -match '^date: ') { "date: $today" }
    else { $_ }
}
[System.IO.File]::WriteAllLines((Join-Path $StageRunner "BUILD.txt"), [string[]]$buildLines, (New-Object System.Text.UTF8Encoding $false))

# 2b. Bundled VIrage headless benchmark package (staged from installed\runner\virage\, NEVER from Git)
$SrcVirage = Join-Path $RunnerDir "virage"
if (Test-Path $SrcVirage) {
    $StageVirage = Join-Path $StageRunner "virage"
    Copy-Item $SrcVirage $StageVirage -Recurse -Force
    $requiredVirageFiles = @(
        "VIrage-App.exe",
        "LICENSE",
        "THIRD_PARTY_LICENSES.txt",
        "SOURCE.txt",
        "mods\VIrage.ini",
        "mods\tracks\virage-reference.toml",
        "mods\tracks\portwatch-short.toml"
    )
    foreach ($relVf in $requiredVirageFiles) {
        $fullVf = Join-Path $StageVirage $relVf
        if (-not (Test-Path $fullVf)) {
            throw "VIrage bundle validation failed: missing required file '$relVf' in $SrcVirage"
        }
    }
    $srcAsi = @("mods\VIrage.asi", "mods\VIrage.dll") | ForEach-Object { Join-Path $SrcVirage $_ } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $srcAsi) {
        throw "VIrage bundle validation failed: missing mods\VIrage.asi (or VIrage.dll) in $SrcVirage"
    }
    $asiLeaf = Split-Path -Leaf $srcAsi
    $dstAsi = Join-Path $StageVirage "mods\$asiLeaf"
    if ((Get-FileHash -Algorithm SHA256 -Path $srcAsi).Hash -ne (Get-FileHash -Algorithm SHA256 -Path $dstAsi).Hash) {
        throw "VIrage bundle validation failed: SHA-256 mismatch on staged $asiLeaf"
    }
    $flightCount = @(Get-ChildItem -Path (Join-Path $StageVirage "mods\routes") -Filter "*.flight" -ErrorAction SilentlyContinue).Count
    if ($flightCount -eq 0) {
        throw "VIrage bundle validation failed: no .flight routes found in mods\routes"
    }
} elseif (-not $AllowMissingVirage) {
    throw "Required VIrage headless bundle missing at '$SrcVirage'. Extract official virage-v<version>-headless-win-x64.zip into '$SrcVirage' before packaging (or pass -AllowMissingVirage for a dry test)."
}

# 3. Verified hardware presets
Copy-Item (Join-Path $RepoDir "presets") (Join-Path $StageDir "presets") -Recurse -Force

# Safety check: guarantee every [WaveSize(64)] shader override declares min-wave-lanes 64
# in both the repo and staged runner\bin\shader-replace\ (prevents Wave32 GPU overexposure).
$RepoSrDir = Join-Path $RepoDir "shaders\replace"
$StageSrDir = Join-Path $StageRunner "bin\shader-replace"
foreach ($hlsl in Get-ChildItem -Path $RepoSrDir -Filter "*.hlsl") {
    $hasWave64 = Select-String -Path $hlsl.FullName -Pattern "^\s*\[WaveSize\(64\)\]" -Quiet
    if (-not $hasWave64) { continue }
    $viewsName = [System.IO.Path]::ChangeExtension($hlsl.Name, ".views")
    foreach ($vPath in @((Join-Path $RepoSrDir $viewsName), (Join-Path $StageSrDir $viewsName))) {
        if (-not (Test-Path $vPath)) {
            throw "Safety violation: $($hlsl.Name) uses [WaveSize(64)] but missing $vPath"
        }
        if (-not (Select-String -Path $vPath -Pattern "^\s*min-wave-lanes\s+64\s*$" -Quiet)) {
            throw "Safety violation: $($hlsl.Name) uses [WaveSize(64)] but $vPath is missing 'min-wave-lanes 64'"
        }
    }
}

# Strip any stray .pdb debug files and enforce zero-PDB policy
Get-ChildItem -Path $StageDir -Recurse -Filter "*.pdb" -ErrorAction SilentlyContinue | Remove-Item -Force
$leftoverPdbs = @(Get-ChildItem -Path $StageDir -Recurse -Filter "*.pdb" -ErrorAction SilentlyContinue)
if ($leftoverPdbs.Count -gt 0) {
    throw "Safety violation: .pdb files found in release staging folder!"
}

# Safety check: guarantee zero game files, saves, logs, or caches slipped into the release payload
$forbidden = @("game", "runner\cache", "runner\data", "runner\logs", "runner\benchmarks", "runner\bench", "presets\golden")
foreach ($rel in $forbidden) {
    if (Test-Path (Join-Path $StageDir $rel)) {
        throw "Safety violation: forbidden path '$rel' found in release staging folder!"
    }
}
$straySaves = @(Get-ChildItem -Path $StageDir -Recurse -Directory -Filter "saves" -ErrorAction SilentlyContinue)
if ($straySaves.Count -gt 0) {
    throw "Safety violation: 'saves' directory found in release staging folder!"
}

# 4. Build clean Portable ZIP archive
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $StageDir,
    $PortableZip,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $false
)

# 5. Build Standalone self-contained MERLIN-<Version>-Setup.exe (identical payload to Portable ZIP):
#    [MERLIN-Setup.exe stub] + [ZIP payload] + [8B magic "MRLNPKG1" | u64 offset | u64 length]
$stubBytes = [System.IO.File]::ReadAllBytes($StubExe)
$zipBytes = [System.IO.File]::ReadAllBytes($PortableZip)
$payloadOffset = [uint64]$stubBytes.LongLength
$payloadLen = [uint64]$zipBytes.LongLength

$fs = [System.IO.File]::Create($StandaloneExe)
try {
    $fs.Write($stubBytes, 0, $stubBytes.Length)
    $fs.Write($zipBytes, 0, $zipBytes.Length)
    $magic = [System.Text.Encoding]::ASCII.GetBytes("MRLNPKG1")
    $offBytes = [System.BitConverter]::GetBytes($payloadOffset)
    $lenBytes = [System.BitConverter]::GetBytes($payloadLen)
    $fs.Write($magic, 0, 8)
    $fs.Write($offBytes, 0, 8)
    $fs.Write($lenBytes, 0, 8)
} finally {
    $fs.Dispose()
}

# 6. Emit SHA-256 checksums for GitHub Releases
$exeHash = (Get-FileHash -Algorithm SHA256 -Path $StandaloneExe).Hash.ToLowerInvariant()
$zipHash = (Get-FileHash -Algorithm SHA256 -Path $PortableZip).Hash.ToLowerInvariant()
@(
    "$exeHash  $(Split-Path -Leaf $StandaloneExe)"
    "$zipHash  $(Split-Path -Leaf $PortableZip)"
) | Set-Content -Path $ChecksumsPath -Encoding ascii

$exeMb = [math]::Round((Get-Item $StandaloneExe).Length / 1MB, 2)
$zipMb = [math]::Round((Get-Item $PortableZip).Length / 1MB, 2)
Write-Host "Packaged standalone installer: $StandaloneExe ($exeMb MB)"
Write-Host "Packaged portable archive:     $PortableZip ($zipMb MB)"
Write-Host "Wrote SHA-256 checksums:       $ChecksumsPath"
