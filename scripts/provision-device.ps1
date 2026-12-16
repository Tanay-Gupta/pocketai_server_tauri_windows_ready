[CmdletBinding()]
param(
    [string]$BaseUrl = 'https://api.pocketaiserver.app',
    [string]$DeviceName = $env:COMPUTERNAME,
    [string]$ModelId = 'qwen3-0.6b',
    [string]$KeyLabel = 'PocketAI Server',
    [string]$KeyId,
    [switch]$ImportExisting,
    [switch]$RotateApiKey,
    [switch]$ValidateExisting
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$DebugPreference = 'SilentlyContinue'
$VerbosePreference = 'SilentlyContinue'

if ($PSVersionTable.PSEdition -eq 'Core' -and -not $IsWindows) {
    throw 'This utility requires Windows Credential Manager.'
}
if ([string]::IsNullOrWhiteSpace($DeviceName)) { throw 'Provide a non-empty device name.' }
if ($BaseUrl -notmatch '^https://') { throw 'The backend URL must use HTTPS.' }
if ($KeyId -and -not $RotateApiKey) { throw '-KeyId is only valid with -RotateApiKey.' }

$BaseUrl = $BaseUrl.TrimEnd('/')
$service = 'PocketAI Server (Windows)'
$deviceCredential = 'controller_device_token'
$apiCredential = 'controller_api_key'
$deviceTarget = "$deviceCredential.$service"
$apiTarget = "$apiCredential.$service"

if (-not ('PocketAiProvisioningCredential' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;

public static class PocketAiProvisioningCredential {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct CREDENTIAL {
        public uint Flags;
        public uint Type;
        public IntPtr TargetName;
        public IntPtr Comment;
        public System.Runtime.InteropServices.ComTypes.FILETIME LastWritten;
        public uint CredentialBlobSize;
        public IntPtr CredentialBlob;
        public uint Persist;
        public uint AttributeCount;
        public IntPtr Attributes;
        public IntPtr TargetAlias;
        public IntPtr UserName;
    }

    [DllImport("Advapi32.dll", EntryPoint="CredWriteW", CharSet=CharSet.Unicode, SetLastError=true)]
    private static extern bool CredWrite(ref CREDENTIAL credential, uint flags);
    [DllImport("Advapi32.dll", EntryPoint="CredReadW", CharSet=CharSet.Unicode, SetLastError=true)]
    private static extern bool CredRead(string target, uint type, uint flags, out IntPtr credential);
    [DllImport("Advapi32.dll", EntryPoint="CredDeleteW", CharSet=CharSet.Unicode, SetLastError=true)]
    private static extern bool CredDelete(string target, uint type, uint flags);
    [DllImport("Advapi32.dll", SetLastError=true)]
    private static extern void CredFree(IntPtr buffer);

    public static string Read(string target) {
        IntPtr p;
        if (!CredRead(target, 1, 0, out p)) {
            int code = Marshal.GetLastWin32Error();
            if (code == 1168) return null;
            throw new Win32Exception(code, "Could not read Windows Credential Manager.");
        }
        try {
            CREDENTIAL c = (CREDENTIAL)Marshal.PtrToStructure(p, typeof(CREDENTIAL));
            if (c.CredentialBlob == IntPtr.Zero || c.CredentialBlobSize == 0) return String.Empty;
            return Marshal.PtrToStringUni(c.CredentialBlob, checked((int)c.CredentialBlobSize / 2));
        } finally { CredFree(p); }
    }

    public static void Write(string target, string userName, string secret) {
        IntPtr targetPtr = IntPtr.Zero, userPtr = IntPtr.Zero, blobPtr = IntPtr.Zero;
        byte[] bytes = Encoding.Unicode.GetBytes(secret);
        int blobSize = bytes.Length;
        try {
            if (bytes.Length > 5120) throw new ArgumentException("Credential exceeds the Windows Credential Manager size limit.");
            targetPtr = Marshal.StringToCoTaskMemUni(target);
            userPtr = Marshal.StringToCoTaskMemUni(userName);
            blobPtr = Marshal.AllocCoTaskMem(bytes.Length);
            Marshal.Copy(bytes, 0, blobPtr, bytes.Length);
            CREDENTIAL c = new CREDENTIAL {
                Type = 1, TargetName = targetPtr, UserName = userPtr,
                CredentialBlob = blobPtr, CredentialBlobSize = (uint)bytes.Length,
                Persist = 3
            };
            if (!CredWrite(ref c, 0)) throw new Win32Exception(Marshal.GetLastWin32Error(), "Could not save the credential in Windows Credential Manager.");
        } finally {
            Array.Clear(bytes, 0, bytes.Length);
            if (targetPtr != IntPtr.Zero) Marshal.FreeCoTaskMem(targetPtr);
            if (userPtr != IntPtr.Zero) Marshal.FreeCoTaskMem(userPtr);
            if (blobPtr != IntPtr.Zero) {
                // Best effort cleanup of the temporary UTF-16 credential buffer.
                Marshal.Copy(new byte[blobSize], 0, blobPtr, blobSize);
                Marshal.FreeCoTaskMem(blobPtr);
            }
        }
    }

    public static void Delete(string target) {
        if (!CredDelete(target, 1, 0)) {
            int code = Marshal.GetLastWin32Error();
            if (code != 1168) throw new Win32Exception(code, "Could not delete the credential from Windows Credential Manager.");
        }
    }
}
'@
}

function Read-SecureValue([string]$Prompt) {
    $secure = Read-Host -Prompt $Prompt -AsSecureString
    if (-not $secure -or $secure.Length -eq 0) { throw 'A required credential was not entered.' }
    $ptr = [IntPtr]::Zero
    try {
        $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    } finally {
        if ($ptr -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
        $secure.Dispose()
    }
}

function Mask-Value([string]$Value) {
    if ([string]::IsNullOrEmpty($Value)) { return '(unavailable)' }
    if ($Value.Length -le 8) { return ('*' * $Value.Length) }
    return $Value.Substring(0, 4) + '…' + $Value.Substring($Value.Length - 4)
}

function Invoke-AdminRequest([string]$Method, [string]$Path, [string]$Secret, $Body = $null) {
    $headers = @{ 'X-Admin-Key' = $Secret }
    $uri = "$BaseUrl$Path"
    try {
        if ($null -eq $Body) {
            return Invoke-RestMethod -Method $Method -Uri $uri -Headers $headers -TimeoutSec 30 -ErrorAction Stop
        }
        $jsonBody = ConvertTo-Json -InputObject $Body -Depth 8 -Compress
        return Invoke-RestMethod -Method $Method -Uri $uri -Headers $headers -ContentType 'application/json' -Body $jsonBody -TimeoutSec 30 -ErrorAction Stop
    } catch {
        $status = 'network error'
        try { if ($_.Exception.Response.StatusCode) { $status = "HTTP $([int]$_.Exception.Response.StatusCode)" } } catch { }
        throw "Backend request failed ($status). Check network access, the backend URL, and the administrator credential. The response body was withheld to avoid exposing secrets."
    } finally {
        $headers = $null
        $jsonBody = $null
    }
}

function Save-Credential([string]$Target, [string]$Name, [string]$Value) {
    [PocketAiProvisioningCredential]::Write($Target, $Name, $Value)
    $stored = [PocketAiProvisioningCredential]::Read($Target)
    if ($stored -cne $Value) { throw "Windows Credential Manager did not verify the stored $Name credential." }
    $stored = $null
}

$adminSecret = $null
$deviceToken = $null
$developerKey = $null
$device = $null
$keyRecord = $null
try {
    $deviceToken = [PocketAiProvisioningCredential]::Read($deviceTarget)
    $developerKey = [PocketAiProvisioningCredential]::Read($apiTarget)

    if ($ImportExisting) {
        if (-not $deviceToken) {
            $deviceToken = Read-SecureValue 'Enter the existing pn_dev_ device token'
            if (-not $deviceToken.StartsWith('pn_dev_', [StringComparison]::Ordinal)) { throw 'The device credential must start with pn_dev_.' }
            Save-Credential $deviceTarget $deviceCredential $deviceToken
        }
        if (-not $developerKey) {
            $developerKey = Read-SecureValue 'Enter the associated pn_sk_ developer API key'
            if (-not $developerKey.StartsWith('pn_sk_', [StringComparison]::Ordinal)) { throw 'The developer API key must start with pn_sk_.' }
            Save-Credential $apiTarget $apiCredential $developerKey
        }
        Write-Host 'Existing device and developer credentials are stored in Windows Credential Manager.'
        exit 0
    }

    if ($deviceToken -and $developerKey -and -not $RotateApiKey -and -not $ValidateExisting) {
        Write-Host 'This device already has both credentials in Windows Credential Manager. No backend changes were made.'
        exit 0
    }

    $adminSecret = Read-SecureValue 'Enter ADMIN_SECRET'
    $devices = Invoke-AdminRequest 'Get' '/admin/devices' $adminSecret
    if ($deviceToken) {
        $namedDevices = @($devices | Where-Object { $_.name -ceq $DeviceName })
        $device = $namedDevices | Where-Object { -not $_.revoked } | Select-Object -First 1
        if (-not $device -and ($namedDevices | Where-Object { $_.revoked })) {
            throw 'The registered device is revoked. The backend has no self-service device-token rotation route; an administrator must revoke the old record and provision a new device.'
        }
        if (-not $device) { throw 'A device token is stored locally, but no active backend device with this exact name was found. Import the matching credentials or ask an administrator to inspect the device registry.' }
    } else {
        $existing = @($devices | Where-Object { $_.name -ceq $DeviceName -and -not $_.revoked }) | Select-Object -First 1
        if ($existing) {
            throw "An active device named '$DeviceName' already exists ($((Mask-Value $existing.device_id))). The backend only returns a device token once. No duplicate device was registered. Use -ImportExisting if you have its token, or have an administrator revoke the old record before provisioning a new device name."
        }
        $device = Invoke-AdminRequest 'Post' '/admin/devices' $adminSecret @{ name = $DeviceName; model_id = $ModelId }
        if (-not $device.device_id -or -not $device.device_token -or -not $device.device_token.StartsWith('pn_dev_', [StringComparison]::Ordinal)) {
            throw 'The backend did not return the expected device_id and one-time pn_dev_ device_token fields. No credential was stored.'
        }
        $deviceToken = [string]$device.device_token
        Save-Credential $deviceTarget $deviceCredential $deviceToken
    }

    if ($ValidateExisting -and $deviceToken -and $developerKey -and -not $RotateApiKey) {
        $keys = Invoke-AdminRequest 'Get' '/admin/keys' $adminSecret
        $activeKeys = @($keys | Where-Object { $_.device_id -ceq $device.device_id -and -not $_.revoked -and $_.label -ceq $KeyLabel })
        if ($activeKeys.Count -eq 0) { throw "No active backend API-key record with label '$KeyLabel' exists for this device. The stored one-time key may have been revoked; use -RotateApiKey to replace it." }
        Write-Host "Backend records are active for device $(Mask-Value $device.device_id) and key label '$KeyLabel'. Device-token validity is confirmed only when the app connects."
        exit 0
    }

    if (-not $developerKey -or $RotateApiKey) {
        $keys = Invoke-AdminRequest 'Get' '/admin/keys' $adminSecret
        $activeKeys = @($keys | Where-Object { $_.device_id -ceq $device.device_id -and -not $_.revoked -and $_.label -ceq $KeyLabel })
        if ($RotateApiKey) {
            if (-not $KeyId) {
                if ($activeKeys.Count -ne 1) { throw 'Rotation needs exactly one active key with this label. Pass -KeyId to select a specific key.' }
                $KeyId = [string]$activeKeys[0].key_id
            }
            if (-not ($keys | Where-Object { $_.key_id -ceq $KeyId -and $_.device_id -ceq $device.device_id -and -not $_.revoked })) {
                throw 'The selected active key does not belong to this device.'
            }
            $keyRecord = Invoke-AdminRequest 'Post' "/admin/keys/$([Uri]::EscapeDataString($KeyId))/rotate" $adminSecret
        } elseif ($activeKeys.Count -gt 0) {
            throw "An active API key with label '$KeyLabel' already exists, but its one-time secret is not stored locally. Rerun with -RotateApiKey to explicitly rotate it, or use -ImportExisting if you already have the key."
        } else {
            $keyRecord = Invoke-AdminRequest 'Post' '/admin/keys' $adminSecret @{ device_id = $device.device_id; label = $KeyLabel }
        }
        if (-not $keyRecord.api_key -or -not $keyRecord.api_key.StartsWith('pn_sk_', [StringComparison]::Ordinal)) {
            throw 'The backend did not return the expected one-time pn_sk_ api_key field. No developer key was stored.'
        }
        $developerKey = [string]$keyRecord.api_key
        Save-Credential $apiTarget $apiCredential $developerKey
    }

    Write-Host "Device provisioning complete. Device: $(Mask-Value $device.device_id). Device credential and developer API key are stored separately in Windows Credential Manager."
    Write-Host "Developer API base URL: https://api.pocketaiserver.app/v1"
} catch {
    Write-Error -Message $_.Exception.Message -ErrorAction Continue
    exit 1
} finally {
    $adminSecret = $null
    $deviceToken = $null
    $developerKey = $null
    $device = $null
    $keyRecord = $null
    [GC]::Collect()
}
