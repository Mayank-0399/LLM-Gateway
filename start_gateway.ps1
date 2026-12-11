$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

if (-not (Test-Path -LiteralPath ".env")) {
    throw "Missing .env. Copy .env.example to .env and add your provider keys."
}

foreach ($rawLine in Get-Content -LiteralPath ".env") {
    $line = $rawLine.Trim()
    if (-not $line -or $line.StartsWith("#")) { continue }
    if ($line.StartsWith("export ")) { $line = $line.Substring(7).TrimStart() }
    $pair = $line -split "=", 2
    if ($pair.Count -ne 2 -or $pair[0] -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') {
        throw "Invalid .env line: $rawLine"
    }
    $name = $pair[0]
    $value = $pair[1].Trim()
    if ($value.Length -ge 2 -and $value[0] -eq $value[-1] -and ($value[0] -eq '"' -or $value[0] -eq "'")) {
        $value = $value.Substring(1, $value.Length - 2)
    }
    [Environment]::SetEnvironmentVariable($name, $value, "Process")
}

$env:UV_PROJECT_ENVIRONMENT = ".venv-clean"
$env:UV_CACHE_DIR = ".tmp/uv-cache"
$env:TEMP = Join-Path $projectRoot ".tmp"
$env:TMP = $env:TEMP

uv run uvicorn gateway.main:app --host 127.0.0.1 --port 8000
