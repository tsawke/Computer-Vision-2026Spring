param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path,
    [string]$VideoPath = "",
    [string[]]$VideoPaths = @(),
    [int]$Fps = 2,
    [double]$BlurThreshold = 80.0,
    [int]$MinFrames = 150,
    [switch]$CloneUpstream,
    [switch]$PrepareUpstreamInputOnly
)

$ErrorActionPreference = "Stop"

function Resolve-ProjectPath([string]$PathValue) {
    if ([System.IO.Path]::IsPathRooted($PathValue)) {
        return $PathValue
    }
    return (Join-Path $ProjectRoot $PathValue)
}

function Require-Command([string]$Name, [string]$InstallHint) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if (-not $cmd) {
        throw "$Name was not found in PATH. $InstallHint"
    }
    return $cmd.Source
}

$CodeRoot = Join-Path $ProjectRoot "12_code"
$CaptureRoot = Join-Path $ProjectRoot "custom_capture"
$RawDir = Join-Path $CaptureRoot "raw"
$FramesAll = Join-Path $CaptureRoot "frames_all"
$FramesSharp = Join-Path $CaptureRoot "frames_sharp"
$FramesRejected = Join-Path $CaptureRoot "frames_rejected"
$ReportsDir = Join-Path $CaptureRoot "reports"
$LogsDir = Join-Path $CaptureRoot "logs"
$FiguresDir = Join-Path $CodeRoot "figures\stage6_custom"
$WorkRoot = Join-Path $ProjectRoot "work_local"
$UpstreamRoot = Join-Path $WorkRoot "gaussian-grouping"

New-Item -ItemType Directory -Force -Path $RawDir, $FramesAll, $FramesSharp, $FramesRejected, $ReportsDir, $LogsDir, $FiguresDir, $WorkRoot | Out-Null

$ResolvedVideos = @()
if ($VideoPaths.Count -gt 0) {
    foreach ($item in $VideoPaths) {
        $ResolvedVideos += (Resolve-ProjectPath $item)
    }
} elseif (-not [string]::IsNullOrWhiteSpace($VideoPath)) {
    $ResolvedVideos += (Resolve-ProjectPath $VideoPath)
} else {
    $ResolvedVideos = @(
        Get-ChildItem -LiteralPath $RawDir -File -Filter "custom_scene*.mp4" -ErrorAction SilentlyContinue |
            Sort-Object Name |
            ForEach-Object { $_.FullName }
    )
}

if ($ResolvedVideos.Count -eq 0) {
    throw @"
Custom capture videos not found under:
  $RawDir

Record the tabletop scene and place one or more files at:
  Project/custom_capture/raw/custom_scene.mp4
  Project/custom_capture/raw/custom_scene_1.mp4
  Project/custom_capture/raw/custom_scene_2.mp4

Then rerun:
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_custom_scene_local.ps1
"@
}

foreach ($path in $ResolvedVideos) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Custom capture video not found: $path"
    }
}

Write-Host "Extracting frames from $($ResolvedVideos.Count) video(s) at $Fps fps..."
Remove-Item -LiteralPath (Join-Path $FramesAll "*.jpg") -Force -ErrorAction SilentlyContinue
$ExtractReport = Join-Path $ReportsDir "custom_frame_extraction_report.json"
python (Join-Path $CodeRoot "scripts\extract_custom_videos_cv2.py") `
    @ResolvedVideos `
    $FramesAll `
    --fps $Fps `
    --report-json $ExtractReport `
    --clean
if ($LASTEXITCODE -ne 0) {
    throw "extract_custom_videos_cv2.py failed with exit code $LASTEXITCODE"
}

$RawCount = @(
    Get-ChildItem -LiteralPath $FramesAll -File |
        Where-Object { $_.Extension.ToLowerInvariant() -in @(".jpg", ".jpeg", ".png") }
).Count
if ($RawCount -eq 0) {
    throw "Frame extraction completed but no frames were produced under $FramesAll"
}

Write-Host "Filtering blurry frames..."
Remove-Item -LiteralPath (Join-Path $FramesSharp "*") -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path $FramesRejected "*") -Recurse -Force -ErrorAction SilentlyContinue
$FilterReport = Join-Path $ReportsDir "custom_capture_report.json"
python (Join-Path $CodeRoot "scripts\filter_blurry_frames.py") `
    $FramesAll `
    $FramesSharp `
    --threshold $BlurThreshold `
    --reject-dir $FramesRejected `
    --report-json $FilterReport
if ($LASTEXITCODE -ne 0) {
    throw "filter_blurry_frames.py failed with exit code $LASTEXITCODE"
}

Write-Host "Running capture readiness gate..."
$ReadinessReport = Join-Path $ReportsDir "custom_capture_readiness.json"
$ReadinessOutput = python (Join-Path $CodeRoot "scripts\check_custom_capture_readiness.py") `
    $FramesSharp `
    --report-json $FilterReport `
    --min-frames $MinFrames
$ReadinessOutput | Tee-Object -FilePath $ReadinessReport | Write-Host
if ($LASTEXITCODE -ne 0) {
    throw "Capture readiness gate failed. Inspect $ReadinessReport and re-capture if frame count/exposure is poor."
}

Write-Host "Building capture contact sheet..."
python (Join-Path $CodeRoot "scripts\make_custom_capture_contact_sheet.py") `
    $FramesSharp `
    (Join-Path $FiguresDir "custom_capture_contact_sheet.png") `
    --label "Self-captured custom scene"
if ($LASTEXITCODE -ne 0) {
    throw "make_custom_capture_contact_sheet.py failed with exit code $LASTEXITCODE"
}

if ($CloneUpstream -and -not (Test-Path -LiteralPath $UpstreamRoot)) {
    Require-Command "git" "Install Git for Windows first."
    Write-Host "Cloning Gaussian Grouping upstream into $UpstreamRoot..."
    git clone https://github.com/lkeab/gaussian-grouping.git $UpstreamRoot
    if ($LASTEXITCODE -ne 0) {
        throw "git clone failed with exit code $LASTEXITCODE"
    }
}

if (Test-Path -LiteralPath $UpstreamRoot) {
    $InputDir = Join-Path $UpstreamRoot "data\custom_scene\input"
    New-Item -ItemType Directory -Force -Path $InputDir | Out-Null
    Copy-Item -LiteralPath (Join-Path $FramesSharp "*") -Destination $InputDir -Force
    Write-Host "Prepared upstream input frames at $InputDir"
} else {
    Write-Host "Upstream repo not present at $UpstreamRoot. Use -CloneUpstream to clone it, or upload frames_sharp to the server fallback path."
}

if ($PrepareUpstreamInputOnly) {
    Write-Host "Stopping after capture preparation because -PrepareUpstreamInputOnly was set."
    exit 0
}

$colmap = Get-Command colmap -ErrorAction SilentlyContinue
if (-not $colmap) {
    Write-Host "COLMAP is not installed locally. Use the server fallback after upload, or install COLMAP before running convert.py locally."
    exit 0
}

if (-not (Test-Path -LiteralPath $UpstreamRoot)) {
    Write-Host "No upstream repo is available, so local COLMAP/Gaussian Grouping execution is skipped."
    exit 0
}

Push-Location $UpstreamRoot
try {
    Write-Host "Running upstream convert.py for local COLMAP conversion..."
    python convert.py -s data/custom_scene *>&1 | Tee-Object -FilePath (Join-Path $LogsDir "local_convert.log")
    if ($LASTEXITCODE -ne 0) {
        throw "convert.py failed with exit code $LASTEXITCODE. Use the server fallback with the same frames_sharp directory."
    }

    python (Join-Path $CodeRoot "scripts\check_colmap_registration.py") data/custom_scene *>&1 |
        Tee-Object -FilePath (Join-Path $ReportsDir "colmap_registration.json")
    if ($LASTEXITCODE -ne 0) {
        throw "COLMAP registration gate failed. Inspect reports/colmap_registration.json."
    }
}
finally {
    Pop-Location
}

Write-Host "Local custom-capture preparation is complete."
Write-Host "Next: install/validate Gaussian Grouping CUDA extensions, run a 1k custom smoke, then train/edit."
