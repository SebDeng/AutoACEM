# Desktop double-click launcher for the AutoACEM console on Windows.
#
# Creates an "AutoACEM" shortcut on the desktop targeting the checkout's own
# venv pythonw.exe (no console window flashes), running:
#     pythonw -m autoacem console --config <Config>
# Also registers the .acem association per user (HKCU\Software\Classes\.acem, no admin) so double-clicking a session file opens the console on it.
#
# Run once from the repository root, no admin needed:
#     powershell -ExecutionPolicy Bypass -File scripts\make_windows_shortcut.ps1 `
#         -Config configs\local\site.yaml
#
# The vendor SDK is untouched: the console imports it lazily from this
# machine's own AutoScript installation, exactly as when launched by hand.
param(
    [string]$Config = "configs\twin-half-grid.yaml"
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonw = Join-Path $repo ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pythonw)) {
    Write-Error "No venv at $pythonw - run 'uv sync' in the checkout first."
    exit 1
}
$configPath = Join-Path $repo $Config
if (-not (Test-Path $configPath)) {
    Write-Error "Config not found: $configPath"
    exit 1
}

$desktop = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktop "AutoACEM.lnk"
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $pythonw
$shortcut.Arguments = "-m autoacem console --config `"$configPath`""
$shortcut.WorkingDirectory = $repo
$shortcut.IconLocation = "$pythonw,0"
$shortcut.Description = "AutoACEM operator console"
$shortcut.Save()
Write-Output "shortcut written: $shortcutPath"

# Double-click association: a session's .acem file opens the console on it.
# Per-user (HKCU), so no admin is needed; re-running the script updates it.
$classes = "HKCU:\Software\Classes"
New-Item -Path "$classes\.acem" -Force | Out-Null
Set-ItemProperty -Path "$classes\.acem" -Name "(Default)" -Value "AutoACEM.Session"
New-Item -Path "$classes\AutoACEM.Session\shell\open\command" -Force | Out-Null
Set-ItemProperty -Path "$classes\AutoACEM.Session" -Name "(Default)" -Value "AutoACEM session"
Set-ItemProperty -Path "$classes\AutoACEM.Session\shell\open\command" -Name "(Default)" `
    -Value "`"$pythonw`" -m autoacem console --config `"$configPath`" --session `"%1`""
Write-Output "registered .acem -> AutoACEM.Session (double-click opens the console on that session)"
