# Controller integration

URL: `https://api.pocketaiserver.app` · WS `wss://api.pocketaiserver.app/ws/worker` — unchanged.

## Wire protocol (unchanged; see `pocketai-controller/src/protocol.rs` tests)

In: `connected{device_id,protocol_version}`, `ready_ack`, `inference_request{request_id,model,messages[{role,content}],max_tokens?,temperature?,top_p?}`, `cancel_request{request_id}`, `pong`.

Out: `ready{model,capabilities{context_window,max_output_tokens,supports_auto_max_tokens:true}}`, `not_ready`, `ping`, `inference_result{request_id,status:"completed",output,finish_reason,usage}` | `{…status:"error",error}`.

Auth `Authorization: Bearer <device_token>`. Ping 25 s. Backoff `min(30, 2^min(n,5))` s + ≤500 ms. 401/403 → `repair_required`, no retry loop. `max_output_tokens` = exact port of `deriveMaxOutputTokens` (ctx − 16).

Only a loaded **text-generation** model is ever advertised. Embedding/audio/image models are never offered to the relay. `ready`/`not_ready` re-sent on model load/unload/switch.

## Server Address and authentication

The UI exposes exactly one connection control: **Server Address** (`https://api.pocketaiserver.app/v1`, read-only, with a copy button). There is no pairing, QR code, credential or token screen.

Authentication is internal. The worker reads a device token from Windows Credential Manager (generic credential, target `controller_device_token.PocketAI Server (Windows)`; see "Credential Manager naming" below) and sends it as `Authorization: Bearer <device_token>`. The UI never reads, shows or accepts credentials. The worker starts at launch only if a token is already stored.

If the server answers 401/403 the worker stops (no retry loop) and its internal status becomes `repair_required` with the message "Authentication failed. The saved device authorization was rejected by the server." The UI has no control for this state; the status name is kept only for protocol/API compatibility.

## Token provisioning — server-side dependency

**This app cannot provision its own device token.** Provisioning requires a backend admin operation. The app will not connect to the relay until a token is present in the credential store.

### How Flutter provisioned tokens (reference)

The Flutter app called two admin endpoints to enroll a device and obtain a token:

```
POST <base-url>/admin/devices
  X-Admin-Key: <admin-key>          ← server-side secret; NOT embedded in this app
  Body: { "name": "<device-name>", "model_id": "<model-id>" }

Response: { "device_id": "…", "device_token": "…" }

POST <base-url>/admin/keys
  X-Admin-Key: <admin-key>
  Body: { "device_id": "…", "label": "Mobile Key" }

Response: { "api_key": "…" }
```

### Manual provisioning (operations procedure)

Until the backend exposes a user-facing enrollment endpoint, a device token must be provisioned manually:

1. The backend operator calls `POST /admin/devices` with a valid `X-Admin-Key` and receives `device_token`.
2. On the target machine, run **`scripts\provision-device-token.ps1`** as the normal user (not elevated). It asks for the token with a masked prompt, writes it to Credential Manager in the exact form the app reads, and read-back-checks that the entry exists (it never prints the token):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\provision-device-token.ps1            # store
   powershell -ExecutionPolicy Bypass -File scripts\provision-device-token.ps1 -Check     # does it exist? (no value shown)
   powershell -ExecutionPolicy Bypass -File scripts\provision-device-token.ps1 -Remove    # delete
   ```
3. Restart PocketAI Server. The worker reads the token once at start-up.

This is a provisioning tool for the operator, not a pairing flow: the app has no Pair/Unpair/QR UI and none is added.

#### Credential Manager naming (why `cmdkey` and `PasswordVault` do not work)

Verified from the source of the pinned `keyring` 3.6.3 (`windows-native` backend, `src/windows.rs`):

| Property | What the app reads |
|---|---|
| Credential type | `CRED_TYPE_GENERIC` |
| **TargetName** | `<user>.<service>` = `controller_device_token.PocketAI Server (Windows)` |
| UserName | `controller_device_token` |
| CredentialBlob | the token as **UTF-16LE**, no terminator (`get_password` rejects odd lengths / invalid UTF-16) |
| Persist | `CRED_PERSIST_ENTERPRISE` |

* `cmdkey /generic:"PocketAI Server (Windows)" ...` creates a credential whose target is `PocketAI Server (Windows)`, **not** `controller_device_token.PocketAI Server (Windows)`. The app would never find it. (The earlier version of this document recommended it; that was wrong.)
* `Windows.Security.Credentials.PasswordVault` is a separate, app-container store that `CredReadW` does not see. It cannot be used.
* The same convention applies to the other secrets (`local_api_access_key`, `huggingface_token`, `controller_api_key`); the script accepts `-Name` for them.
* `src-tauri/src/platform.rs` has a test (`provisioning_script_matches_the_keyring_target_convention`) that fails if the script and the service name drift apart.
* **Not yet verified on Windows:** a round trip "script writes, application reads" has not been run on a real machine. It is listed in section I of `WINDOWS_VALIDATION_CHECKLIST.md`.

### Security requirements

- **The old Flutter admin key is compromised.** It was embedded in the Flutter source and must be treated as public; the backend operator has to rotate it server-side. Nothing in this repository can do that.
- The admin key (`X-Admin-Key`) must **never** appear in this app, its logs, or its UI.
- The device token must **never** be logged, displayed in the UI, or included in any URL.
- The `/admin/*` endpoints must remain server-side protected; this app has no `/admin` calls.
- If the server exposes a user-facing enrollment endpoint in the future, it should use a one-time code or QR channel that never shows the final token to the user, and must use HTTPS.

### Credential Manager key names

| Key (user) name | Credential Manager target | Used for |
|---|---|---|
| `controller_device_token` | `controller_device_token.PocketAI Server (Windows)` | Worker `Authorization: Bearer` header |
| `controller_api_key` | `controller_api_key.PocketAI Server (Windows)` | Reserved; not currently used by worker |
| `local_api_access_key` | `local_api_access_key.PocketAI Server (Windows)` | Local API server access key |
| `huggingface_token` | `huggingface_token.PocketAI Server (Windows)` | Hugging Face Hub downloads |
| `pocketai_desktop_access_key` | (Flutter legacy) | Flutter secure-storage secrets are encrypted per app and are **not** read or migrated automatically |

## State machine

```
startup
  ├─ no token in Credential Manager → worker not started (silent)
  └─ token present → WorkerClient::start()
       ├─ connecting → wss://.../ws/worker with Bearer <token>
       │    ├─ 401/403 → RepairRequired (stop, no retry)
       │    ├─ timeout / network error → reconnect with backoff
       │    └─ connected → send ready/not_ready based on loaded model
       │         ├─ inference_request → serve_request → inference_result
       │         ├─ cancel_request → cancel in-flight
       │         ├─ ping/pong every 25 s
       │         └─ server close / error → reconnect with backoff
       └─ stop (app quit or worker.stop()) → send not_ready, close
```
