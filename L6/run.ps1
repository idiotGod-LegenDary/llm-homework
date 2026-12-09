param(
    [Parameter(Mandatory = $true)][string]$PiRoot,
    [string]$OutputDir = (Join-Path $PSScriptRoot 'trace-replay'),
    [string]$NodePath
)

$ErrorActionPreference = 'Stop'
$rootItem = Get-Item -LiteralPath $PiRoot
$piRootPath = $rootItem.FullName
$agent = Get-Item -LiteralPath (Join-Path $piRootPath 'packages/agent')
$testRoot = Get-Item -LiteralPath (Join-Path $agent.FullName 'test')
foreach ($entry in @($rootItem, $agent, $testRoot)) {
    if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Source path points outside the snapshot: $($entry.FullName)" }
}
$package = Get-Content -Raw -LiteralPath (Join-Path $agent.FullName 'package.json') | ConvertFrom-Json
if ($package.name -ne '@earendil-works/pi-agent-core' -or $package.version -ne '1.6.0') {
    throw 'Expected Pi agent-core 1.6.0. Use the fixed revision listed in manifest.json.'
}
$vitest = Join-Path $piRootPath 'node_modules/vitest/dist/cli.js'
if (-not (Test-Path -LiteralPath $vitest -PathType Leaf)) { throw 'Install the pinned dependencies with npm ci --ignore-scripts.' }
if (-not $NodePath) {
    $bundledNode = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe'
    $NodePath = if (Test-Path -LiteralPath $bundledNode) { $bundledNode } else { (Get-Command node -ErrorAction Stop).Source }
}
$nodeVersion = & $NodePath -p 'process.versions.node'
if ($LASTEXITCODE -ne 0 -or [version]$nodeVersion -lt [version]'22.19.0') { throw 'Node 22.19.0 or newer is required.' }

$testDir = Join-Path $testRoot.FullName 'course-tool-audit'
[void][IO.Directory]::CreateDirectory($testDir)
if ((Get-Item -LiteralPath $testDir).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Test directory is a link.' }
foreach ($name in @('baseline.ts','audit.ts','audit.test.ts','scenarios.json')) {
    $destination = Join-Path $testDir $name
    if (Test-Path -LiteralPath $destination) {
        $existing = Get-Item -LiteralPath $destination -Force
        if ($existing.PSIsContainer -or ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Test file path is not a regular file: $destination"
        }
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "fixtures/$name") -Destination $destination -Force
}
[void][IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($OutputDir))
$traceDirectory = (Get-Item -LiteralPath $OutputDir).FullName
$oldTracePath = $env:PI_COURSE_TRACE_PATH
$oldPath = $env:PATH
try {
    $env:PI_COURSE_TRACE_PATH = Join-Path $traceDirectory 'tool-audit.json'
    $env:PATH = (Split-Path $NodePath) + ';' + $oldPath
    Push-Location -LiteralPath $agent.FullName
    try {
        & $NodePath $vitest --run test/agent-loop.test.ts test/course-tool-audit/audit.test.ts
        if ($LASTEXITCODE -ne 0) { throw "Vitest failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
} finally {
    $env:PI_COURSE_TRACE_PATH = $oldTracePath
    $env:PATH = $oldPath
}
