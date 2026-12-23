<#
.SYNOPSIS
    PowerShell equivalent of the project Makefile.

.DESCRIPTION
    Usage: .\make.ps1 <target> [<target> ...]
    Run without arguments (or with "help") to list the targets.

    The Makefile's overridable variables can be set as parameters or as
    environment variables, in that order of precedence:
        -Compose / $env:COMPOSE       (default: "docker compose")
        -Service / $env:SERVICE       (default: darc-el-backend)
        -UiService / $env:UI_SERVICE  (default: darc-el-ui)
        -Python / $env:PYTHON         (default: python)
        -CompareWith / $env:COMPARE_WITH  (default: none) for migrate-ocr-renditions: a folder
            with earlier OCR texts to compare with, as the container sees it

.EXAMPLE
    .\make.ps1 up
.EXAMPLE
    .\make.ps1 lint -Service darc-el-backend
.EXAMPLE
    .\make.ps1 langfuse-env langfuse-up
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Target = @('help'),
    [string]$Compose,
    [string]$Service,
    [string]$UiService,
    [string]$Python,
    [string]$CompareWith
)

$ErrorActionPreference = 'Stop'

function Get-Setting([string]$Value, [string]$EnvName, [string]$Default) {
    if ($Value) { return $Value }
    $fromEnv = [Environment]::GetEnvironmentVariable($EnvName)
    if ($fromEnv) { return $fromEnv }
    return $Default
}

$Compose   = Get-Setting $Compose   'COMPOSE'    'docker compose'
$Service   = Get-Setting $Service   'SERVICE'    'darc-el-backend'
$UiService = Get-Setting $UiService 'UI_SERVICE' 'darc-el-ui'
$Python    = Get-Setting $Python    'PYTHON'     'python'
$CompareWith = Get-Setting $CompareWith 'COMPARE_WITH' ''

$LangfuseServices = @('langfuse-web', 'langfuse-worker', 'langfuse-postgres',
    'langfuse-clickhouse', 'langfuse-redis', 'langfuse-minio')
# The Analysis store is the compose Neo4j; Langfuse comes from the container's environment.
$MigrateTraces = @('exec', $Service, 'python', 'src/analyze_cli.py', 'migrate-traces',
    '--neo4j-uri', 'bolt://darc-el-neo4j-kg:7687')
# Splits the old files in the mounted ./extracted/ocr; Neo4j is only read.
$MigrateOcr = @('exec', $Service, 'python', 'src/analyze_cli.py', 'migrate-ocr-renditions',
    '--neo4j-uri', 'bolt://darc-el-neo4j-kg:7687', '--extracted-root', '/app/extracted',
    '--doi-overrides', '/app/config/doi_overrides.yaml')
if ($CompareWith) { $MigrateOcr += @('--compare-with', $CompareWith) }
$LintPaths = @('darc-el-backend/src', 'darc-el-backend/tests', 'darc-el-ui', 'scripts')

# Paths in the Makefile are relative to the repo root, so run from there.
$RepoRoot = $PSScriptRoot
Push-Location $RepoRoot

# Run a native command and stop on a non-zero exit code, like make does.
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    Write-Host "> $Exe $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Exe $($Arguments -join ' ')"
    }
}

# $Compose may be several words ("docker compose"), so split it into exe + args.
function Invoke-Compose([string[]]$Arguments) {
    $parts = @($Compose -split '\s+' | Where-Object { $_ })
    $rest = @()
    if ($parts.Count -gt 1) { $rest = $parts[1..($parts.Count - 1)] }
    Invoke-Native $parts[0] ($rest + $Arguments)
}

function Show-Help {
    Write-Host @"
Available targets:
  .\make.ps1 build         - Build backend Python package with Hatch
  .\make.ps1 compose-build - Build services defined in docker-compose.yml
  .\make.ps1 docker-build  - Alias for compose-build
  .\make.ps1 up            - Start the full Compose stack
  .\make.ps1 run           - Start only $Service via Compose
  .\make.ps1 ui-up         - Start only $UiService via Compose
  .\make.ps1 down          - Stop the Compose stack
  .\make.ps1 recreate      - Recreate $Service with build
  .\make.ps1 logs          - Follow $Service logs
  .\make.ps1 shell         - Open a shell in $Service
  .\make.ps1 ui-logs       - Follow $UiService logs
  .\make.ps1 ui-shell      - Open a shell in $UiService
  .\make.ps1 gpu-up        - Start the GPU profile (darc-el-llama-cpp-backend)
  .\make.ps1 gpu-logs      - Follow darc-el-llama-cpp-backend logs
  .\make.ps1 gpu-shell     - Open a shell in darc-el-llama-cpp-backend
  .\make.ps1 embed-up      - Start the CPU embeddings server (nomic-embed-text-v1.5)
  .\make.ps1 embed-logs    - Follow darc-el-embed-backend logs
  .\make.ps1 embed-shell   - Open a shell in darc-el-embed-backend
  .\make.ps1 ollama-up     - Start the legacy Ollama fallback profile
  .\make.ps1 ollama-logs   - Follow darc-el-ollama-backend logs
  .\make.ps1 ollama-shell  - Open a shell in darc-el-ollama-backend
  .\make.ps1 ocr-up        - Start the OCR profile (OvisOCR3 llama.cpp server)
  .\make.ps1 ocr-logs      - Follow darc-el-ocr-backend logs
  .\make.ps1 ocr-shell     - Open a shell in darc-el-ocr-backend
  .\make.ps1 strata-up     - Start the Strata profile (alternative to gpu; never run both)
  .\make.ps1 strata-logs   - Follow darc-el-strata-backend logs
  .\make.ps1 strata-shell  - Open a shell in darc-el-strata-backend
  .\make.ps1 langfuse-env  - Add missing Langfuse secrets and keys to .env (needed before any compose target)
  .\make.ps1 langfuse-up   - Start the Langfuse profile (http://localhost:3000)
  .\make.ps1 langfuse-logs - Follow langfuse-web and langfuse-worker logs
  .\make.ps1 langfuse-down - Stop and remove the Langfuse containers (data volumes are kept)
  .\make.ps1 migrate-traces - One-off, in the running ${Service}: mark old Analysis Runs traced or not, link their Findings to Langfuse Traces
  .\make.ps1 migrate-traces-recheck - migrate-traces, also checking the runs already marked untraced
  .\make.ps1 migrate-ocr-renditions - One-off, in the running ${Service}: report how the files in extracted/ocr would be split (-CompareWith /app/extracted/<backup> compares them)
  .\make.ps1 migrate-ocr-renditions-apply - migrate-ocr-renditions, writing the files
  .\make.ps1 lint          - Run static analysis with Ruff
  .\make.ps1 lint-fix      - Run Ruff with auto-fixes
  .\make.ps1 format-check  - Ruff format --check on the Python files changed since main
  .\make.ps1 test          - Run the backend, UI and scripts test suites
  .\make.ps1 check         - lint + format-check + test: run before pushing
  .\make.ps1 hooks         - Install the git hooks (Ruff on staged files, no Claude attribution)
  .\make.ps1 neo4j-test-up - Start a throwaway Neo4j (compose project darc-el-test) for tests
  .\make.ps1 test-neo4j    - Backend tests against a fresh throwaway Neo4j, deleted afterwards
  .\make.ps1 test-stack-up - Throwaway Neo4j + backend + UI (:18000, :18081) for checks by hand
  .\make.ps1 test-stack-down - Stop the throwaway stack and delete its data
  .\make.ps1 clean         - Remove build artifacts and caches (dist, egg-info, __pycache__, ruff/pytest/mypy caches)
"@
}

function Invoke-Clean {
    foreach ($dir in 'darc-el-backend/dist', 'darc-el-backend/build', 'darc-el-ui/dist', 'darc-el-ui/build') {
        if (Test-Path -LiteralPath $dir) {
            Write-Host "removing $dir" -ForegroundColor DarkGray
            Remove-Item -LiteralPath $dir -Recurse -Force
        }
    }

    $pruneDirs  = @('.git', '.venv', 'node_modules')
    $removeDirs = @('__pycache__', '.ruff_cache', '.pytest_cache', '.mypy_cache', 'htmlcov')

    # Walk the tree without descending into pruned or removed directories,
    # mirroring the find -prune expression in the Makefile.
    $stack = New-Object System.Collections.Stack
    $stack.Push((Get-Item -LiteralPath $RepoRoot))
    while ($stack.Count -gt 0) {
        $current = $stack.Pop()
        foreach ($item in Get-ChildItem -LiteralPath $current.FullName -Force) {
            if ($item.PSIsContainer) {
                if ($pruneDirs -contains $item.Name) { continue }
                if ($removeDirs -contains $item.Name -or $item.Name -like '*.egg-info') {
                    Write-Host "removing $($item.FullName)" -ForegroundColor DarkGray
                    Remove-Item -LiteralPath $item.FullName -Recurse -Force
                    continue
                }
                # Don't follow symlinks/junctions, as find doesn't by default.
                if (-not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    $stack.Push($item)
                }
            }
            elseif ($item.Name -like '*.pyc' -or $item.Name -like '*.pyo' -or $item.Name -eq '.coverage') {
                Remove-Item -LiteralPath $item.FullName -Force
            }
        }
    }
}

$targets = [ordered]@{
    'help'          = { Show-Help }
    'build'         = { Push-Location 'darc-el-backend'; try { Invoke-Native 'hatch' @('build') } finally { Pop-Location } }
    'compose-build' = { Invoke-Compose @('build') }
    'docker-build'  = { Invoke-Compose @('build') }
    'run'           = { Invoke-Compose @('up', '--build', $Service) }
    'shell'         = { Invoke-Compose @('run', '--rm', $Service, 'sh') }
    'up'            = { Invoke-Compose @('up', '--build') }
    'down'          = { Invoke-Compose @('down') }
    'recreate'      = { Invoke-Compose @('up', '-d', '--build', '--force-recreate', $Service) }
    'logs'          = { Invoke-Compose @('logs', '-f', $Service) }
    'ui-up'         = { Invoke-Compose @('up', '--build', $UiService) }
    'ui-logs'       = { Invoke-Compose @('logs', '-f', $UiService) }
    'ui-shell'      = { Invoke-Compose @('run', '--rm', $UiService, 'sh') }
    'gpu-up'        = { Invoke-Compose @('--profile', 'gpu', 'up', '--build', 'darc-el-llama-cpp-backend') }
    'gpu-logs'      = { Invoke-Compose @('logs', '-f', 'darc-el-llama-cpp-backend') }
    'gpu-shell'     = { Invoke-Compose @('--profile', 'gpu', 'run', '--rm', 'darc-el-llama-cpp-backend', 'sh') }
    'embed-up'      = { Invoke-Compose @('up', '--build', 'darc-el-embed-backend') }
    'embed-logs'    = { Invoke-Compose @('logs', '-f', 'darc-el-embed-backend') }
    'embed-shell'   = { Invoke-Compose @('run', '--rm', 'darc-el-embed-backend', 'sh') }
    'ollama-up'     = { Invoke-Compose @('--profile', 'ollama', 'up', '--build', 'darc-el-ollama-backend') }
    'ollama-logs'   = { Invoke-Compose @('logs', '-f', 'darc-el-ollama-backend') }
    'ollama-shell'  = { Invoke-Compose @('--profile', 'ollama', 'run', '--rm', 'darc-el-ollama-backend', 'sh') }
    'ocr-up'        = { Invoke-Compose @('--profile', 'ocr', 'up', '--build', 'darc-el-ocr-backend') }
    'ocr-logs'      = { Invoke-Compose @('logs', '-f', 'darc-el-ocr-backend') }
    'ocr-shell'     = { Invoke-Compose @('--profile', 'ocr', 'run', '--rm', 'darc-el-ocr-backend', 'sh') }
    'strata-up'     = { Invoke-Compose @('--profile', 'strata', 'up', 'darc-el-strata-backend') }
    'strata-logs'   = { Invoke-Compose @('logs', '-f', 'darc-el-strata-backend') }
    'strata-shell'  = { Invoke-Compose @('--profile', 'strata', 'exec', 'darc-el-strata-backend', 'sh') }
    'langfuse-env'  = { Invoke-Native $Python @('scripts/langfuse_env.py') }
    'langfuse-up'   = { Invoke-Compose @('--profile', 'langfuse', 'up', 'langfuse-web', 'langfuse-worker') }
    'langfuse-logs' = { Invoke-Compose @('logs', '-f', 'langfuse-web', 'langfuse-worker') }
    'langfuse-down' = { Invoke-Compose (@('--profile', 'langfuse', 'rm', '--stop', '--force') + $LangfuseServices) }
    'migrate-traces' = { Invoke-Compose $MigrateTraces }
    'migrate-traces-recheck' = { Invoke-Compose ($MigrateTraces + @('--recheck')) }
    'migrate-ocr-renditions' = { Invoke-Compose $MigrateOcr }
    'migrate-ocr-renditions-apply' = { Invoke-Compose ($MigrateOcr + @('--apply')) }
    'lint'          = { Invoke-Native $Python @('scripts/check.py', 'lint') }
    'lint-fix'      = { Invoke-Native 'uv' (@('run', '--project', 'darc-el-backend', 'ruff', 'check', '--fix') + $LintPaths) }
    'format-check'  = { Invoke-Native $Python @('scripts/check.py', 'format') }
    'test'          = { Invoke-Native $Python @('scripts/check.py', 'test-backend', 'test-ui', 'test-scripts') }
    'check'         = { Invoke-Native $Python @('scripts/check.py') }
    'hooks'         = { Invoke-Native 'git' @('config', 'core.hooksPath', 'scripts/hooks') }
    'neo4j-test-up' = { Invoke-Native $Python @('scripts/test_stack.py', 'neo4j-up') }
    'test-neo4j'    = { Invoke-Native $Python @('scripts/test_stack.py', 'pytest') }
    'test-stack-up' = { Invoke-Native $Python @('scripts/test_stack.py', 'up') }
    'test-stack-down' = { Invoke-Native $Python @('scripts/test_stack.py', 'down') }
    'clean'         = { Invoke-Clean }
}

try {
    # Check every target up front so a typo doesn't run half the list.
    foreach ($t in $Target) {
        if (-not $targets.Contains($t)) {
            Write-Host "Unknown target: $t" -ForegroundColor Red
            Show-Help
            exit 2
        }
    }
    foreach ($t in $Target) { & $targets[$t] }
}
catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
finally {
    Pop-Location
}
