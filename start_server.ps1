$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if ($nodeCmd) {
    $nodeExe = $nodeCmd.Source
} elseif (Test-Path "$env:LOCALAPPDATA\ms-playwright-go\1.57.0\node.exe") {
    $nodeExe = "$env:LOCALAPPDATA\ms-playwright-go\1.57.0\node.exe"
} else {
    throw "Node.js not found. Please install Node.js or run C:\node-v24.16.0-x64.msi."
}

Write-Host "Starting Topic Research Lab (CrewAI Agentic AI) using $nodeExe..."
& $nodeExe server.js
