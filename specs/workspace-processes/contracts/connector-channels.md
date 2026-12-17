# Contract — the channel kinds the workspace host declares

Seam between the SDK channel runtime and the workspace host. The connector registers one handler and one channel spec per kind. The SDK lists the registered specs in the handshake.

Provider: scion-sdk SCION-CONNECTOR-CONTROL-R945.1
Provider: scion-sdk SCION-CONNECTOR-CONTROL-R945.2
Consumer: repository-manager RM-WORKSPACE-PROCESSES-R006.1

## Wire shape

The connector calls `register_channel(kind, handler, spec)` once for each kind it can serve. A `ChannelSpec` holds `kind`, `direction`, `framing`, `max_message_bytes` (default 1048576, at most 8388608), `resumable`, `replay_bytes`, `idle_timeout_s`, `required_scope` and `secret_bearing`. `SCION-CONNECTOR-CONTROL-R945.1` lists no `secret_bearing` field today. The connector depends on the SDK adding it (orchestrator decision 7.2): a boolean, true for `terminal`, `lsp`, `dap` and `task`. When true, the door never stores, logs or traces frame payloads of that kind. Direction and framing use the SDK values: `client_to_host`, `host_to_client` or `both`, and `text`, `binary` or `json`. Tags inside a frame are content, not framing.

The values per kind are in `data-model.md` under Channel kinds and specs. The SDK server runtime adds a sequence number to each frame, keeps the replay ring of `replay_bytes`, bounds the queue at 256 frames and sends a heartbeat every 15 s. The door serves the route `GET /api/v1/workspaces/{id}/channel/{kind}`. Its WebSocket upgrade presents the one-use `channel_id` (30 s) that `workspace.channel.open` returned. The connector never sees the ticket. A handler receives the open request with the principal, the tenant and the workspace id from the SDK context, and then frames in order. A kind appears in the handshake only after its handler is registered.

## Refusal codes

- `CHANNEL_KIND_UNKNOWN`: an open names a kind that is not registered.
- `CHANNEL_MESSAGE_TOO_LARGE`: a frame is larger than `max_message_bytes`. The SDK raises it before the handler runs.
- `CHANNEL_BACKPRESSURE`: the queue of 256 frames is full. The SDK raises it.
- `CHANNEL_RESUME_EXPIRED`: a resume sequence number is outside the replay ring.

## Authoritative types

The `ChannelSpec` model and the server runtime `scion_sdk/channel/` of the SDK (planned in `SCION-CONNECTOR-CONTROL-R945.1` and `R945.2`). `packages/workspace-host/glebe_connector/processes/channels.py` (planned) holds the table.

## Test vectors

The SDK conformance vectors of `SCION-CONNECTOR-CONTROL-R945.4` and `packages/workspace-host/tests/test_channels.py::test_handshake_lists_registered_kinds_with_their_specs` in this repository.
