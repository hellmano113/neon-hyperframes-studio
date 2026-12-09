<#
.SYNOPSIS
    Full-automation PowerShell orchestrator for Neon HyperFrames Colab Studio.
.DESCRIPTION
    Supports three modes:
      - prepare          : Validates storyboard.json, commits & pushes to GitHub, prints/opens Colab URL.
      - render           : Extracts BundleZip cleanly (handling flat or nested bundle/ zips), syncs
                           assets into video/, runs hyperframes lint, and renders final.mp4.
      - watch-and-render : Runs prepare (unless -SkipGitPush), watches WatchDir for a newly
                           downloaded bundle*.zip from Colab, and executes render automatically.
#>
[CmdletBinding()]
param(
    [ValidateSet("prepare", "render", "watch-and-render")]
    [string]$Mode = "watch-and-render",

    [string]$JobId = "demo-01",

    [string]$BundleZip = "",

    [string]$WatchDir = "$env:USERPROFILE\Downloads",

    [int]$TimeoutMinutes = 30,

    [string]$BrowserPath = "",

    [switch]$SkipGitPush,

    [switch]$SkipRender,

    [switch]$StrictLint,

    [switch]$OpenColab,

    [switch]$OpenOutput
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VideoDir = Join-Path $RepoRoot "video"
$JobDir = Join-Path (Join-Path $RepoRoot "runs") $JobId
$StoryboardPath = Join-Path $JobDir "storyboard.json"
$BundleTargetDir = Join-Path $JobDir "bundle"
$ColabUrl = "https://colab.research.google.com/github/hellmano113/neon-hyperframes-studio/blob/main/notebooks/colab_audio_factory.ipynb"

function Write-Step {
    param([string]$Message)
    Write-Host "[auto-pipeline] $Message" -ForegroundColor Cyan
}

function Assert-ValidJobId {
    if ([string]::IsNullOrWhiteSpace($JobId) -or $JobId -match '[\\/\.]\.' -or $JobId -match '[\\/]') {
        throw "Invalid JobId: '$JobId'"
    }
}

function Resolve-BrowserPath {
    param([string]$PreferredPath)

    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($PreferredPath)) {
        $candidates += $PreferredPath
    }
    if (-not [string]::IsNullOrWhiteSpace($env:HYPERFRAMES_BROWSER_PATH)) {
        $candidates += $env:HYPERFRAMES_BROWSER_PATH
    }
    $candidates += @(
        "C:\Program Files\Google\Chrome\Application\chrome.exe",
        "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        (Join-Path $env:LOCALAPPDATA "Google\Chrome\Application\chrome.exe"),
        "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
    )

    foreach ($candidate in $candidates) {
        if (-not [string]::IsNullOrWhiteSpace($candidate) -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            $env:HYPERFRAMES_BROWSER_PATH = $candidate
            Write-Step "Browser detected: $candidate"
            return $candidate
        }
    }

    Write-Warning "No local Chrome/Edge binary auto-detected. HyperFrames will attempt its default browser."
    return $null
}

function Invoke-Prepare {
    if (-not (Test-Path -LiteralPath $StoryboardPath -PathType Leaf)) {
        throw "Missing storyboard.json at: $StoryboardPath"
    }

    # Validate JSON syntax
    $null = Get-Content -LiteralPath $StoryboardPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Step "Validated storyboard: $StoryboardPath"

    if (-not $SkipGitPush) {
        $relStoryboard = "runs/$JobId/storyboard.json"
        $statusOutput = & git -C $RepoRoot status --porcelain -- $relStoryboard
        if ($LASTEXITCODE -ne 0) {
            throw "git status failed for $relStoryboard"
        }

        if ($statusOutput) {
            Write-Step "Staging and committing $relStoryboard..."
            & git -C $RepoRoot add -- $relStoryboard
            if ($LASTEXITCODE -ne 0) { throw "git add failed" }
            & git -C $RepoRoot commit -m "chore($JobId): update storyboard for Colab audio job"
            if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
        } else {
            Write-Step "Storyboard has no uncommitted changes."
        }

        $aheadCount = (& git -C $RepoRoot rev-list --count "origin/main..HEAD" 2>$null)
        if ($LASTEXITCODE -eq 0 -and [int]$aheadCount -gt 0) {
            Write-Step "Pushing $aheadCount local commit(s) to origin/main..."
            & git -C $RepoRoot push origin main
            if ($LASTEXITCODE -ne 0) { throw "git push origin main failed" }
        } else {
            Write-Step "origin/main is already up to date with local storyboard."
        }
    } else {
        Write-Step "Skipped git commit/push (-SkipGitPush)."
    }

    Write-Step "Colab Notebook URL: $ColabUrl"
    if ($OpenColab) {
        Write-Step "Opening Colab notebook in default browser..."
        Start-Process $ColabUrl
    }
}

function Get-BundleZipSnapshot {
    param([string]$Directory)
    $snapshot = @{}
    if (Test-Path -LiteralPath $Directory -PathType Container) {
        $files = Get-ChildItem -LiteralPath $Directory -Filter "bundle*.zip" -File -ErrorAction SilentlyContinue
        foreach ($f in $files) {
            $snapshot[$f.FullName] = $f.LastWriteTimeUtc.Ticks
        }
    }
    return $snapshot
}

function Wait-ForBundleZip {
    param(
        [string]$Directory,
        [hashtable]$BaselineSnapshot,
        [int]$MaxMinutes
    )

    if (-not (Test-Path -LiteralPath $Directory -PathType Container)) {
        throw "Watch directory does not exist: $Directory"
    }

    $deadline = (Get-Date).AddMinutes($MaxMinutes)
    Write-Step "Watching '$Directory' for new bundle*.zip (timeout: $MaxMinutes min)..."

    while ((Get-Date) -lt $deadline) {
        $partialFiles = Get-ChildItem -LiteralPath $Directory -File -ErrorAction SilentlyContinue | Where-Object {
            $_.Name -like "bundle*" -and ($_.Extension -in @(".crdownload", ".part", ".tmp"))
        }

        $candidates = Get-ChildItem -LiteralPath $Directory -Filter "bundle*.zip" -File -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTimeUtc -Descending

        foreach ($cand in $candidates) {
            $isNew = -not $BaselineSnapshot.ContainsKey($cand.FullName)
            $isUpdated = $BaselineSnapshot.ContainsKey($cand.FullName) -and ($cand.LastWriteTimeUtc.Ticks -gt $BaselineSnapshot[$cand.FullName])

            if ($isNew -or $isUpdated) {
                if ($partialFiles -and $partialFiles.Count -gt 0) {
                    break
                }

                $size1 = $cand.Length
                Start-Sleep -Seconds 2
                if (-not (Test-Path -LiteralPath $cand.FullName -PathType Leaf)) {
                    continue
                }
                $refreshed = Get-Item -LiteralPath $cand.FullName
                $size2 = $refreshed.Length

                if ($size1 -gt 0 -and $size1 -eq $size2) {
                    Write-Step "Detected completed download: $($cand.FullName) ($size2 bytes)"
                    return $cand.FullName
                }
            }
        }

        Start-Sleep -Seconds 3
    }

    throw "Timed out after $MaxMinutes minute(s) waiting for bundle*.zip in $Directory"
}

function Expand-BundleCleanly {
    param(
        [string]$ZipPath,
        [string]$DestinationBundleDir
    )

    if (-not (Test-Path -LiteralPath $ZipPath -PathType Leaf)) {
        throw "Bundle zip file not found: $ZipPath"
    }

    $stagingDir = Join-Path ([System.IO.Path]::GetTempPath()) ("nhf-extract-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null

    try {
        Write-Step "Extracting '$ZipPath' to staging directory..."
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [System.IO.Compression.ZipFile]::ExtractToDirectory($ZipPath, $stagingDir)

        $sourceRoot = $null
        if ((Test-Path -LiteralPath (Join-Path $stagingDir "timeline.json") -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $stagingDir "master_voice.wav") -PathType Leaf)) {
            $sourceRoot = $stagingDir
        } elseif ((Test-Path -LiteralPath (Join-Path $stagingDir "bundle\timeline.json") -PathType Leaf) -and
                  (Test-Path -LiteralPath (Join-Path $stagingDir "bundle\master_voice.wav") -PathType Leaf)) {
            $sourceRoot = Join-Path $stagingDir "bundle"
        } else {
            $matchedTimeline = Get-ChildItem -LiteralPath $stagingDir -Filter "timeline.json" -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($matchedTimeline -and (Test-Path -LiteralPath (Join-Path $matchedTimeline.DirectoryName "master_voice.wav") -PathType Leaf)) {
                $sourceRoot = $matchedTimeline.DirectoryName
            }
        }

        if (-not $sourceRoot) {
            throw "Invalid bundle archive '$ZipPath': missing timeline.json and master_voice.wav."
        }

        New-Item -ItemType Directory -Path $DestinationBundleDir -Force | Out-Null
        $oldScenesDir = Join-Path $DestinationBundleDir "scenes"
        if (Test-Path -LiteralPath $oldScenesDir -PathType Container) {
            Remove-Item -LiteralPath $oldScenesDir -Recurse -Force
        }

        Copy-Item -Path (Join-Path $sourceRoot "*") -Destination $DestinationBundleDir -Recurse -Force
        Write-Step "Cleanly deployed bundle into: $DestinationBundleDir"
    } finally {
        if (Test-Path -LiteralPath $stagingDir) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Invoke-LocalRender {
    if (-not (Test-Path -LiteralPath (Join-Path $BundleTargetDir "timeline.json") -PathType Leaf)) {
        throw "Missing bundle timeline.json at: $BundleTargetDir"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $BundleTargetDir "master_voice.wav") -PathType Leaf)) {
        throw "Missing bundle master_voice.wav at: $BundleTargetDir"
    }

    Resolve-BrowserPath -PreferredPath $BrowserPath | Out-Null

    Push-Location $VideoDir
    try {
        if (-not (Test-Path -LiteralPath (Join-Path $VideoDir "node_modules") -PathType Container)) {
            Write-Step "Installing video/node_modules (npm install)..."
            & npm install
            if ($LASTEXITCODE -ne 0) {
                throw "npm install failed with exit code $LASTEXITCODE"
            }
        }

        Write-Step "Syncing bundle for job '$JobId'..."
        & node "scripts/sync-bundle.mjs" $JobId
        if ($LASTEXITCODE -ne 0) {
            throw "sync-bundle.mjs failed with exit code $LASTEXITCODE"
        }

        Write-Step "Running HyperFrames lint..."
        & npx --no-install hyperframes lint
        $lintExit = $LASTEXITCODE
        if ($lintExit -ne 0) {
            if ($StrictLint) {
                throw "HyperFrames lint failed under -StrictLint (exit code $lintExit)"
            }
            Write-Warning "HyperFrames lint returned exit code $lintExit (continuing because -StrictLint is off)."
        }

        if ($SkipRender) {
            Write-Step "Skipped MP4 render (-SkipRender)."
            return
        }

        $outputRelative = "../runs/$JobId/final.mp4"
        $outputAbs = Join-Path $JobDir "final.mp4"
        Write-Step "Rendering MP4 -> $outputAbs"
        & npx --no-install hyperframes render --output $outputRelative
        if ($LASTEXITCODE -ne 0) {
            throw "HyperFrames render failed with exit code $LASTEXITCODE"
        }

        if (-not (Test-Path -LiteralPath $outputAbs -PathType Leaf)) {
            throw "Render completed without producing $outputAbs"
        }

        $outSize = (Get-Item -LiteralPath $outputAbs).Length
        if ($outSize -le 0) {
            throw "Rendered MP4 is empty: $outputAbs"
        }

        Write-Step "Render complete: $outputAbs ($outSize bytes)"
        if ($OpenOutput) {
            Start-Process explorer.exe "/select,`"$outputAbs`""
        }
    } finally {
        Pop-Location
    }
}

Assert-ValidJobId

switch ($Mode) {
    "prepare" {
        Invoke-Prepare
    }
    "render" {
        if (-not [string]::IsNullOrWhiteSpace($BundleZip)) {
            Expand-BundleCleanly -ZipPath $BundleZip -DestinationBundleDir $BundleTargetDir
        }
        Invoke-LocalRender
    }
    "watch-and-render" {
        $baseline = Get-BundleZipSnapshot -Directory $WatchDir
        Invoke-Prepare
        $downloadedZip = Wait-ForBundleZip -Directory $WatchDir -BaselineSnapshot $baseline -MaxMinutes $TimeoutMinutes
        Expand-BundleCleanly -ZipPath $downloadedZip -DestinationBundleDir $BundleTargetDir
        Invoke-LocalRender
    }
}
