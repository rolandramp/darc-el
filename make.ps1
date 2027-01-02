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
        -Version / $env:VERSION       (release version, e.g. -Version 0.8.5)
        -PromptsZip / $env:PROMPTS_ZIP (default: config/prompts/prompt-sets.zip; a relative
                                       path starts at the repository root)
        -GroundTruthFile / $env:GROUND_TRUTH_FILE (the file ground-truth-import reads; a
                                       relative path starts at the repository root)
        -GroundTruthReplace           (switch: ground-truth-import overwrites conflicting
                                       Documents)

.EXAMPLE
    .\make.ps1 up
.EXAMPLE
    .\make.ps1 lint -Service darc-el-backend
.EXAMPLE
    .\make.ps1 env langfuse-up
.EXAMPLE
    .\make.ps1 release -Version 0.8.5
.EXAMPLE
    .\make.ps1 prompts-export -PromptsZip "D:\my backups\prompts.zip"
.EXAMPLE
    .\make.ps1 ground-truth-import -GroundTruthFile data/ground_truth/ground_truth.xlsx
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Target = @('help'),
    [string]$Compose,
    [string]$Service,
    [string]$UiService,
    [string]$Version,
    [string]$PromptsZip,
    [string]$GroundTruthFile,
    [switch]$GroundTruthReplace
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
$Version   = Get-Setting $Version   'VERSION'    ''
$PromptsZip = Get-Setting $PromptsZip 'PROMPTS_ZIP' ''
$GroundTruthFile = Get-Setting $GroundTruthFile 'GROUND_TRUTH_FILE' ''

$LangfuseServices = @('langfuse-web', 'langfuse-worker', 'langfuse-postgres',
    'langfuse-clickhouse', 'langfuse-redis', 'langfuse-minio')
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

# scripts/ needs only the standard library: uv supplies the Python (.python-version), no project.
function Invoke-Script([string[]]$Arguments) {
    Invoke-Native 'uv' (@('run', '--no-project', 'python') + $Arguments)
}

# $Compose may be several words ("docker compose"), so split it into exe + args.
function Invoke-Compose([string[]]$Arguments) {
    $parts = @($Compose -split '\s+' | Where-Object { $_ })
    $rest = @()
    if ($parts.Count -gt 1) { $rest = $parts[1..($parts.Count - 1)] }
    Invoke-Native $parts[0] ($rest + $Arguments)
}

# Without -PromptsZip the CLI uses its own default, config/prompts/prompt-sets.zip.
function Invoke-PromptsCommand([string]$Command) {
    $arguments = @('run', '--project', 'darc-el-backend', 'python', 'darc-el-backend/src/analyze_cli.py', $Command)
    if ($PromptsZip) { $arguments += @('--file', $PromptsZip) }
    Invoke-Native 'uv' $arguments
}

function Invoke-GroundTruthImport {
    $arguments = @('run', '--project', 'darc-el-backend', 'python', 'darc-el-backend/src/analyze_cli.py', 'ground-truth-import')
    if ($GroundTruthFile) { $arguments += @('--file', $GroundTruthFile) }
    if ($GroundTruthReplace) { $arguments += '--replace' }
    Invoke-Native 'uv' $arguments
}

function Show-Help {
    Write-Host @"
Available targets:
  .\make.ps1 venv          - Create or update the .venv of the backend and the UI with uv
  .\make.ps1 build         - Build backend Python package with uv
  .\make.ps1 compose-build - Build services defined in compose.yml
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
  .\make.ps1 env           - Fill in the generated secrets missing from .env (needed once before any compose target)
  .\make.ps1 langfuse-env  - Alias for env
  .\make.ps1 langfuse-up   - Start the Langfuse profile (http://localhost:3000)
  .\make.ps1 langfuse-logs - Follow langfuse-web and langfuse-worker logs
  .\make.ps1 langfuse-upgrade - Pull the newest langfuse-web and langfuse-worker images and restart both on them (data volumes are kept)
  .\make.ps1 langfuse-down - Stop and remove the Langfuse containers (data volumes are kept)
  .\make.ps1 lint          - Run static analysis with Ruff
  .\make.ps1 lint-fix      - Run Ruff with auto-fixes
  .\make.ps1 format-check  - Ruff format --check on the Python files changed since main
  .\make.ps1 types         - Type check the backend, the UI and scripts/ with ty
  .\make.ps1 test          - Run the backend, UI and scripts test suites
  .\make.ps1 test-ui-browser - Analysis and document tables, loaded cards and the PDF beside the Ground Truth or a Rendition in headless Chrome (needs Node 22+ and Chrome; not in check)
  .\make.ps1 check         - lint + format-check + types + test: run before pushing
  .\make.ps1 hooks         - Install the git hooks (Ruff on staged files, ty, no Claude attribution)
  .\make.ps1 neo4j-test-up - Start a throwaway Neo4j (compose project darc-el-test) for tests
  .\make.ps1 test-neo4j    - Backend tests against a fresh throwaway Neo4j, deleted afterwards
  .\make.ps1 test-stack-up - Throwaway Neo4j + backend + UI (:18000, :18081) for checks by hand
  .\make.ps1 test-stack-down - Stop the throwaway stack and delete its data
  .\make.ps1 prompts-export - Write the prompt history to config/prompts/prompt-sets.zip (-PromptsZip path for another file)
  .\make.ps1 prompts-import - Add the prompt history in that file to Neo4j (-PromptsZip path for another file)
  .\make.ps1 ground-truth-import - Add the Documents of -GroundTruthFile path to the Ground Truth in Neo4j (-GroundTruthReplace overwrites conflicting ones)
  .\make.ps1 clean         - Remove build artifacts, caches and both .venv folders (dist, egg-info, __pycache__, ruff/pytest/mypy caches)
  .\make.ps1 release       - Set version (-version x.y.z), commit, tag and push the release
"@
}

function Get-BashPath {
    # On Windows a plain 'bash' is usually WSL's, whose git doesn't share the
    # Windows git config and credentials. Use the one shipped with Git for Windows.
    if ($env:OS -ne 'Windows_NT') { return 'bash' }
    $execPath = & git --exec-path   # <Git>/mingw64/libexec/git-core
    $bash = [IO.Path]::GetFullPath((Join-Path $execPath '../../../bin/bash.exe'))
    if (-not (Test-Path -LiteralPath $bash)) { throw "Git Bash not found at $bash" }
    return $bash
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

    # Last, so that a .venv in use (an editor, a running server) doesn't keep the rest from being cleaned.
    foreach ($dir in 'darc-el-backend/.venv', 'darc-el-ui/.venv') {
        if (Test-Path -LiteralPath $dir) {
            Write-Host "removing $dir" -ForegroundColor DarkGray
            Remove-Item -LiteralPath $dir -Recurse -Force
        }
    }
}

$targets = [ordered]@{
    'help'          = { Show-Help }
    'venv'          = {
        Invoke-Native 'uv' @('sync', '--project', 'darc-el-backend')
        Invoke-Native 'uv' @('sync', '--project', 'darc-el-ui')
    }
    'build'         = { Push-Location 'darc-el-backend'; try { Invoke-Native 'uv' @('build') } finally { Pop-Location } }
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
    'env'           = { Invoke-Script @('scripts/fill_env.py') }
    'langfuse-env'  = { Invoke-Script @('scripts/fill_env.py') }
    'langfuse-up'   = { Invoke-Compose @('--profile', 'langfuse', 'up', 'langfuse-web', 'langfuse-worker') }
    'langfuse-logs' = { Invoke-Compose @('logs', '-f', 'langfuse-web', 'langfuse-worker') }
    'langfuse-upgrade' = {
        Invoke-Compose @('--profile', 'langfuse', 'pull', 'langfuse-web', 'langfuse-worker')
        Invoke-Compose @('--profile', 'langfuse', 'up', '-d', 'langfuse-web', 'langfuse-worker')
    }
    'langfuse-down' = { Invoke-Compose (@('--profile', 'langfuse', 'rm', '--stop', '--force') + $LangfuseServices) }
    'lint'          = { Invoke-Script @('scripts/check.py', 'lint') }
    'lint-fix'      = { Invoke-Native 'uv' (@('run', '--project', 'darc-el-backend', 'ruff', 'check', '--fix') + $LintPaths) }
    'format-check'  = { Invoke-Script @('scripts/check.py', 'format') }
    'types'         = { Invoke-Script @('scripts/check.py', 'types') }
    'test'          = { Invoke-Script @('scripts/check.py', 'test-backend', 'test-ui', 'test-scripts') }
    'test-ui-browser' = { Invoke-Script @('scripts/check.py', 'test-ui-browser') }
    'check'         = { Invoke-Script @('scripts/check.py') }
    'hooks'         = { Invoke-Native 'git' @('config', 'core.hooksPath', 'scripts/hooks') }
    'neo4j-test-up' = { Invoke-Script @('scripts/test_stack.py', 'neo4j-up') }
    'test-neo4j'    = { Invoke-Script @('scripts/test_stack.py', 'pytest') }
    'test-stack-up' = { Invoke-Script @('scripts/test_stack.py', 'up') }
    'test-stack-down' = { Invoke-Script @('scripts/test_stack.py', 'down') }
    'prompts-export' = { Invoke-PromptsCommand 'prompts-export' }
    'prompts-import' = { Invoke-PromptsCommand 'prompts-import' }
    'ground-truth-import' = { Invoke-GroundTruthImport }
    'clean'         = { Invoke-Clean }
    'release'       = {
        if (-not $Version) { throw 'Missing version: .\make.ps1 release -Version x.y.z' }
        Invoke-Native (Get-BashPath) @('perform_release.sh', $Version)
    }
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
