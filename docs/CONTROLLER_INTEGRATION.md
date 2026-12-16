# Pocket AI Gateway integration

The Windows app connects to the existing gateway at `https://api.pocketaiserver.app`. External applications use the OpenAI-compatible base URL `https://api.pocketaiserver.app/v1`. The backend and its protocol remain unchanged.

## Device and API credentials

The app uses two distinct credentials:

| Credential | Prefix | Used for | Storage |
|---|---|---|---|
| Worker device token | `pn_dev_` | Native Rust WebSocket authentication | Windows Credential Manager entry `controller_device_token.PocketAI Server (Windows)` |
| Developer API key | `pn_sk_` | External HTTPS API requests | Windows Credential Manager entry `controller_api_key.PocketAI Server (Windows)` |

The ADMIN_SECRET is only used by the administrator utility. It is prompted with masked input, never packaged, and never sent over the worker connection. The React UI does not receive the worker token. The developer API key is returned to the UI only after the user explicitly asks to reveal or copy it.

## Administrator provisioning

The supplied backend requires `X-Admin-Key` for device and API-key administration. It returns both credentials once, at creation time. The PowerShell utility matches the existing schemas:

```text
GET  /admin/devices
POST /admin/devices  { "name": "<device-name>", "model_id": "<model-id>" }
GET  /admin/keys
POST /admin/keys     { "device_id": "<device-id>", "label": "<label>" }
POST /admin/keys/{key_id}/rotate
```

Run `scripts\provision-device.ps1` in the Windows account that will run PocketAI Server. It checks Credential Manager and the backend registry before creating records, stores tokens in separate Credential Manager entries, and prints only masked identifiers. Re-running with both credentials present makes no backend changes. Use `-ValidateExisting` to check that the named device and API-key records remain active; the actual device token is validated when the app connects. If a matching device already exists but its one-time token is unavailable, the utility stops rather than registering a duplicate.

For credentials issued earlier, use `scripts\provision-device.ps1 -ImportExisting`; it asks for each missing token through a masked prompt. To replace a developer key, use the explicit `-RotateApiKey` option. Device credentials do not expire in the supplied contract, but an administrator can revoke them; the backend has no device-token rotation route, so a revoked device needs administrator action. The script is an administrator/developer utility and is excluded from the normal Windows installer.

## App setup and hosting

The Hosting page checks Credential Manager without exposing values. If the device is not configured, **Start Pairing** opens a local administrator setup guide. It does not claim to create or cancel a backend pairing session because the backend has no public pairing endpoint. **Stop Pairing** closes that local guide.

After provisioning, **Check device setup** refreshes the native credential-store status. **Start Server** opens the authenticated outbound worker WebSocket. The app does not automatically start gateway hosting at launch; the user starts it explicitly. Reconnection reuses the stored device token. A 401/403 becomes `repair_required` and does not trigger automatic credential replacement.

The page separates device setup, model status, worker status, and Developer Access. It shows the external API base URL and, on explicit request, the developer key. It does not show the worker URL, admin routes, ADMIN_SECRET, or device token. Stopping the worker closes the connection and preserves credentials. Self-service unpair/revocation is not exposed; an administrator must revoke the device through the existing admin tools.

The optional **Advanced · Local API** section controls a separate local HTTP server. Its access key, CORS, LAN, and firewall options do not affect gateway authentication.

## Worker WebSocket protocol

The native Rust client connects to `wss://api.pocketaiserver.app/ws/worker` with `Authorization: Bearer <pn_dev_token>`. The credential is not placed in a URL or sent to frontend JavaScript. TLS certificate validation is enabled by the Rust TLS client.

Inbound messages: `connected{device_id,protocol_version}`, `ready_ack{device_id}`, `inference_request{request_id,model,messages,max_tokens?,temperature?,top_p?}`, `cancel_request{request_id}`, `pong`.

Outbound messages: `ready{model,capabilities{context_window,max_output_tokens,supports_auto_max_tokens}}`, `not_ready`, `ping`, and correlated `inference_result` success/error messages.

Only an actually loaded text-generation model is advertised. The UI reports readiness only after a matching `ready_ack`. An unloaded model sends `not_ready`; model mismatch, invalid parameters, failed generation, and cancellation do not return fabricated success. Token usage comes from the active runtime. The backend supports non-streaming chat completions only.

Heartbeat interval is 25 seconds. Reconnect delay is exponential with jitter, capped at 30 seconds. Invalid credentials stop retries and require administrator provisioning.

## Canonical catalogue

The app bundles `crates/pocketai-core/catalog.json`, which is byte-for-byte identical to the supplied `models.json` at integration time: 19 model IDs and 70 artifact choices. Each download uses its pinned Hugging Face revision, exact artifact path, expected byte size, and SHA-256. The backend `/v1/models` endpoint remains separate and describes the registered device’s active model.

## Validation status

No live production device or external inference request is claimed unless it has been run with administrator-provisioned credentials and a real local model. See `docs/WINDOWS_VALIDATION_CHECKLIST.md` for installed-app and Windows validation steps.
