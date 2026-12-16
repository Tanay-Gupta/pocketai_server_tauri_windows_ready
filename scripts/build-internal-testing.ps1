<#
.SYNOPSIS
  Private CPU installer with automatic backend provisioning. The owner secret
  must be set in POCKETAI_TEST_ADMIN_SECRET in this PowerShell session.
  The output embeds that secret and must never be publicly distributed.
#>
[CmdletBinding()]
param([switch]$SkipTests)
$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($env:POCKETAI_TEST_ADMIN_SECRET)) {
    throw 'Set the owner-provided POCKETAI_TEST_ADMIN_SECRET in this local PowerShell session before building. The value is never printed.'
}
$env:POCKETAI_ALLOW_INTERNAL_TESTING_RELEASE = '1'
& (Join-Path $PSScriptRoot 'build-cpu.ps1') -InternalTesting -SkipTests:$SkipTests
