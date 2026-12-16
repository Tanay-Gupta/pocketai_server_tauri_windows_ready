# Private Internal Testing Build

The internal-testing build is only for private use. It compiles the value of `POCKETAI_TEST_ADMIN_SECRET` into the native app. Anyone who receives that binary may be able to extract the Admin Secret and perform administrative operations against the gateway. Never distribute this installer publicly.

The secret must be supplied in the local build environment. It is not stored in source, scripts, or documentation. In a local PowerShell session, set `POCKETAI_TEST_ADMIN_SECRET` to the owner-provided value, then run `scripts\build-internal-testing.ps1`. The installer name, app identifier, and in-app badge mark it as an internal testing build.

The normal CPU installer uses `scripts\build-cpu.ps1`; it does not enable the internal-testing feature and does not compile the secret. The Tauri build script rejects a release build that enables `internal-testing` unless it is explicitly invoked through the private testing build path.

For this private build, the returned device ID, device token, API key ID, and developer API key are saved in `internal-testing-device.json` under the app data directory. This file is intentionally plain local testing configuration and is not suitable for production. The Admin Secret is never written to that file or passed to the WebView or worker connection.

If device registration returns an ambiguous network result, setup checks the admin device list before retrying and refuses to create a duplicate when it finds a matching active registration. Because the backend only returns device tokens once, an uncertain registration must be revoked by an administrator before a new setup attempt. If API-key creation returns an ambiguous result, setup checks existing keys and rotates the matching key to obtain a fresh one-time value instead of creating a duplicate.

Before public launch, remove this feature and replace it with a proper user-authenticated provisioning flow.
