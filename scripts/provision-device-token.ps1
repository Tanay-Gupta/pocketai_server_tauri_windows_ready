<#
.SYNOPSIS
  Stores the controller device token in Windows Credential Manager exactly the way the PocketAI Server
  application (Rust `keyring` 3.6.3, `windows-native`) reads it. For the backend operator / device owner.
  This is NOT a pairing flow: the token is issued server-side, and this script only stores it.

  What the application expects (verified from the keyring 3.6.3 source, src/windows.rs):
    credential type : CRED_TYPE_GENERIC
    TargetName      : "<user>.<service>"  = "controller_device_token.PocketAI Server (Windows)"
    UserName        : "controller_device_token"
    CredentialBlob  : the token as UTF-16LE, no terminator (what keyring's set_password writes)
    Persist         : CRED_PERSIST_ENTERPRISE
  `cmdkey /generic:"PocketAI Server (Windows)"` creates a credential with a DIFFERENT target name, so the
  application would never find it. Use this script instead.

  The token is read with a masked prompt (or from a SecureString), is never placed on a command line, is never
  written to a file or the console, and the buffers holding it are zeroed afterwards.

.PARAMETER Name
  Which credential to write. Default: controller_device_token. Other names the app reads:
  local_api_access_key, huggingface_token, controller_api_key.
.PARAMETER Remove
  Delete the credential instead of writing it.
.PARAMETER Check
  Only report whether the credential exists (never prints the value).
#>
[CmdletBinding(DefaultParameterSetName = 'Set')]
param(
    [ValidateSet('controller_device_token', 'local_api_access_key', 'huggingface_token', 'controller_api_key')]
    [string]$Name = 'controller_device_token',
    [Parameter(ParameterSetName = 'Remove')][switch]$Remove,
    [Parameter(ParameterSetName = 'Check')][switch]$Check
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ($PSVersionTable.PSEdition -eq 'Core' -and -not $IsWindows) { throw 'Windows only (Credential Manager).' }

$service = 'PocketAI Server (Windows)'     # must equal CRED_SERVICE in src-tauri/src/platform.rs
$target  = "$Name.$service"                # keyring: format!("{user}.{service}")

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class PocketAiCred {
    const uint CRED_TYPE_GENERIC = 1;
    const uint CRED_PERSIST_ENTERPRISE = 3;
    const uint CRED_MAX_CREDENTIAL_BLOB_SIZE = 5 * 512;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct CREDENTIAL {
        public uint Flags;
        public uint Type;
        public string TargetName;
        public string Comment;
        public System.Runtime.InteropServices.ComTypes.FILETIME LastWritten;
        public uint CredentialBlobSize;
        public IntPtr CredentialBlob;
        public uint Persist;
        public uint AttributeCount;
        public IntPtr Attributes;
        public string TargetAlias;
        public string UserName;
    }

    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool CredWriteW(ref CREDENTIAL cred, uint flags);
    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool CredReadW(string target, uint type, uint flags, out IntPtr cred);
    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool CredDeleteW(string target, uint type, uint flags);
    [DllImport("advapi32.dll")]
    static extern void CredFree(IntPtr buffer);

    // `secret` is a SecureString; it is marshalled to unmanaged UTF-16 and zeroed straight after the write.
    public static void Write(string target, string user, System.Security.SecureString secret) {
        IntPtr bstr = IntPtr.Zero;
        try {
            bstr = Marshal.SecureStringToGlobalAllocUnicode(secret);
            int chars = secret.Length;
            uint bytes = (uint)(chars * 2);
            if (chars == 0) throw new ArgumentException("The token is empty.");
            if (bytes > CRED_MAX_CREDENTIAL_BLOB_SIZE) throw new ArgumentException("The token is too long for a Credential Manager entry (max " + (CRED_MAX_CREDENTIAL_BLOB_SIZE / 2) + " characters).");
            CREDENTIAL c = new CREDENTIAL();
            c.Type = CRED_TYPE_GENERIC;
            c.TargetName = target;
            c.UserName = user;
            c.Comment = "PocketAI Server";
            c.CredentialBlobSize = bytes;       // UTF-16LE, no terminator: identical to keyring set_password
            c.CredentialBlob = bstr;
            c.Persist = CRED_PERSIST_ENTERPRISE;
            if (!CredWriteW(ref c, 0)) throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
        } finally {
            if (bstr != IntPtr.Zero) Marshal.ZeroFreeGlobalAllocUnicode(bstr);
        }
    }

    // 0 = missing, otherwise the blob size in bytes. The secret itself is never returned.
    public static int Exists(string target, out string user, out uint persist) {
        user = null; persist = 0;
        IntPtr p;
        if (!CredReadW(target, CRED_TYPE_GENERIC, 0, out p)) {
            int e = Marshal.GetLastWin32Error();
            if (e == 1168) return 0;            // ERROR_NOT_FOUND
            throw new System.ComponentModel.Win32Exception(e);
        }
        try {
            CREDENTIAL c = (CREDENTIAL)Marshal.PtrToStructure(p, typeof(CREDENTIAL));
            user = c.UserName; persist = c.Persist;
            return (int)c.CredentialBlobSize;
        } finally { CredFree(p); }
    }

    public static bool Delete(string target) {
        if (CredDeleteW(target, CRED_TYPE_GENERIC, 0)) return true;
        int e = Marshal.GetLastWin32Error();
        if (e == 1168) return false;
        throw new System.ComponentModel.Win32Exception(e);
    }
}
'@

function Show-State {
    $u = $null; $p = [uint32]0
    $size = [PocketAiCred]::Exists($target, [ref]$u, [ref]$p)
    if ($size -eq 0) { Write-Host "No credential stored under target '$target'." -ForegroundColor Yellow; return $false }
    Write-Host "Credential present: target '$target', user '$u', $($size / 2) characters (UTF-16LE), persist=$p." -ForegroundColor Green
    return $true
}

if ($Check) { if (-not (Show-State)) { exit 1 }; exit 0 }

if ($Remove) {
    if ([PocketAiCred]::Delete($target)) { Write-Host "Removed '$target'." -ForegroundColor Green } else { Write-Host "Nothing to remove under '$target'." -ForegroundColor Yellow }
    exit 0
}

Write-Host "Target name : $target"
Write-Host 'Paste the token (input is hidden, nothing is echoed or logged):'
$secure = Read-Host -AsSecureString
try {
    [PocketAiCred]::Write($target, $Name, $secure)
} finally {
    $secure.Dispose()
}
if (-not (Show-State)) { throw 'The credential was written but could not be read back.' }
Write-Host 'Restart PocketAI Server so the controller worker picks the token up (it is read at start-up).'
