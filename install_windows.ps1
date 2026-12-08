$ErrorActionPreference = "Stop"

$RepoUrl = "https://github.com/meucak/gta-autopilot.git"
$Branch = "drift-mode"
$InstallDir = Join-Path $env:USERPROFILE "gta-autopilot"

Write-Host "==> GTA San Andreas Autopilot (Windows) Kurulumu Basliyor..." -ForegroundColor Cyan

# 1. Check Python 3
$PyCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $PyCmd = @("py", "-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PyCmd = @("python")
} else {
    throw "Python 3 bulunamadi. Lutfen python.org veya Microsoft Store uzerinden Python 3.10+ kurun."
}

function Invoke-Py {
    param([string[]]$ArgsList)
    if ($PyCmd.Count -eq 2) {
        & $PyCmd[0] $PyCmd[1] @ArgsList
    } else {
        & $PyCmd[0] @ArgsList
    }
}

# 2. Clone or update repository
if (Get-Command git -ErrorAction SilentlyContinue) {
    if (Test-Path (Join-Path $InstallDir ".git")) {
        Write-Host "==> Mevcut klasor guncelleniyor: $InstallDir"
        git -C $InstallDir fetch origin $Branch
        git -C $InstallDir checkout $Branch
        git -C $InstallDir pull --ff-only origin $Branch
    } else {
        Write-Host "==> GitHub'dan indiriliyor ($Branch): $InstallDir"
        git clone -b $Branch $RepoUrl $InstallDir
    }
} else {
    Write-Host "==> Git bulunamadi; ZIP arsivi indiriliyor..."
    $ZipUrl = "https://github.com/meucak/gta-autopilot/archive/refs/heads/$Branch.zip"
    $TmpZip = Join-Path $env:TEMP "gta-autopilot.zip"
    $TmpExtract = Join-Path $env:TEMP "gta-autopilot-extract"
    Invoke-WebRequest -Uri $ZipUrl -OutFile $TmpZip -UseBasicParsing
    if (Test-Path $TmpExtract) { Remove-Item -Recurse -Force $TmpExtract }
    Expand-Archive -Path $TmpZip -DestinationPath $TmpExtract -Force
    $Extracted = Get-ChildItem $TmpExtract -Directory | Select-Object -First 1
    if (Test-Path $InstallDir) { Remove-Item -Recurse -Force $InstallDir }
    Move-Item -Path $Extracted.FullName -Destination $InstallDir
    Remove-Item -Force $TmpZip -ErrorAction SilentlyContinue
}

Set-Location $InstallDir

# 3. Create venv and install numpy
$VenvPy = Join-Path $InstallDir ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "==> Python sanal ortami (.venv) olusturuluyor..."
    Invoke-Py @("-m", "venv", ".venv")
}
Write-Host "==> Bagimliliklar kuruluyor (numpy)..."
& $VenvPy -m pip install --upgrade pip --quiet
& $VenvPy -m pip install numpy --quiet

# 4. Auto-detect GTA San Andreas data\Paths (NODES0.DAT)
$Candidates = @(
    "C:\Games\GTA San Andreas\data\Paths",
    "C:\Games\GTA_San_Andreas\data\Paths",
    "D:\Games\GTA San Andreas\data\Paths",
    "D:\Games\GTA_San_Andreas\data\Paths",
    "C:\Program Files (x86)\Rockstar Games\GTA San Andreas\data\Paths",
    "C:\Program Files\Rockstar Games\GTA San Andreas\data\Paths",
    "C:\Program Files (x86)\Steam\steamapps\common\Grand Theft Auto San Andreas\data\Paths",
    "D:\SteamLibrary\steamapps\common\Grand Theft Auto San Andreas\data\Paths",
    "C:\GTA San Andreas\data\Paths",
    "D:\GTA San Andreas\data\Paths",
    (Join-Path $env:USERPROFILE "Desktop\GTA San Andreas\data\Paths"),
    (Join-Path $env:USERPROFILE "Games\GTA San Andreas\data\Paths")
)

$FoundPaths = $null
foreach ($c in $Candidates) {
    if ((Test-Path (Join-Path $c "NODES0.DAT")) -or (Test-Path (Join-Path $c "nodes0.dat"))) {
        $FoundPaths = $c
        break
    }
}

if (-not $FoundPaths) {
    Write-Host "==> GTA San Andreas klasoru araniyor..."
    foreach ($driveRoot in @("C:\", "D:\", "E:\")) {
        if (-not (Test-Path $driveRoot)) { continue }
        $hit = Get-ChildItem -Path $driveRoot -Filter "gta_sa.exe" -Recurse -Depth 3 -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($hit) {
            $p = Join-Path $hit.DirectoryName "data\Paths"
            if (Test-Path (Join-Path $p "NODES0.DAT")) {
                $FoundPaths = $p
                break
            }
        }
    }
}

$ConfigPath = Join-Path $InstallDir "config.json"
if ($FoundPaths) {
    Write-Host "==> GTA San Andreas yol agi bulundu: $FoundPaths" -ForegroundColor Green
    $ConfigObj = @{ paths_dir = $FoundPaths }
    [System.IO.File]::WriteAllText($ConfigPath, ($ConfigObj | ConvertTo-Json), (New-Object System.Text.UTF8Encoding($false)))
} else {
    Write-Host "==> UYARI: GTA San Andreas klasoru otomatik bulunamadi." -ForegroundColor Yellow
    Write-Host "    Oyun acikken calistirirsan otomatik bulur veya config.json icine paths_dir yazabilirsin."
}

# 5. Smoke check Python imports
& $VenvPy -c "import gta_autopilot.main; print('Import OK')"

# 6. Create Desktop launcher
$DesktopBat = Join-Path ([Environment]::GetFolderPath("Desktop")) "GTA Autopilot.bat"
@"
@echo off
call "$InstallDir\run_windows.bat" %*
"@ | Set-Content -Path $DesktopBat -Encoding ASCII

Write-Host ""
Write-Host "KURULUM TAMAM!" -ForegroundColor Green
Write-Host "Masustundeki 'GTA Autopilot.bat' dosyasina tiklayip GTA SA icinde [F5] ile baslatabilirsin."
