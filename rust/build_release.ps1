$ErrorActionPreference = "Stop"

$RustRoot = "c:\EngineLab\rust"
$DistDir  = "c:\EngineLab\dist_rust"
$ExeName  = "RedFoxEngineLab.exe"

Write-Host "==> Building release binary ($ExeName) with LTO + strip..." -ForegroundColor Cyan
cargo build --manifest-path "$RustRoot\Cargo.toml" --release -p redfox-app
if ($LASTEXITCODE -ne 0) {
    throw "Cargo release build failed with exit code $LASTEXITCODE"
}

$BuiltExe = Join-Path $RustRoot "target\release\$ExeName"
if (-not (Test-Path $BuiltExe)) {
    throw "Expected release binary not found at $BuiltExe"
}

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
$DestExe = Join-Path $DistDir $ExeName
Copy-Item -Force $BuiltExe $DestExe

$SizeMB = [Math]::Round((Get-Item $DestExe).Length / 1MB, 2)
Write-Host "==> Packaged single-file executable: $DestExe ($SizeMB MB)" -ForegroundColor Green

# Create desktop-style shortcut in c:\EngineLab\
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut("c:\EngineLab\Red Fox Engine Lab (Rust).lnk")
$Shortcut.TargetPath = $DestExe
$Shortcut.WorkingDirectory = $DistDir
$Shortcut.Description = "Red Fox Engine Lab (Pure Rust)"
$Shortcut.Save()
Write-Host "==> Updated shortcut: c:\EngineLab\Red Fox Engine Lab (Rust).lnk" -ForegroundColor Green

# Run headless --smoke-test verification
Write-Host "==> Running --smoke-test on $DestExe..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $DestExe -ArgumentList "--smoke-test" -NoNewWindow -Wait -PassThru
Write-Host "==> Smoke-test ExitCode: $($proc.ExitCode)" -ForegroundColor Green
if ($proc.ExitCode -ne 0) {
    throw "Smoke-test failed with exit code $($proc.ExitCode)"
}
