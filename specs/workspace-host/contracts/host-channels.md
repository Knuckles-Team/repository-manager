# Channel declaration seam

Provider: repository-manager RM-WORKSPACE-PROCESSES-R006.1
Consumer: repository-manager RM-WORKSPACE-HOST-R003.1
Consumer: repository-manager RM-WORKSPACE-HOST-R007.1
Consumer: repository-manager RM-WORKSPACE-HOST-R007.2

The processes specification declares the seven channel kinds through the SDK. The host serves the three kinds `watch`, `collab` and `presence` behind that declaration.

## Wire shape

The handshake lists each kind with its direction, framing, maximum message bytes, resume window and required scope. The host kinds: `watch` (server to client, scope `workspace:read`), `collab` (both ways, scope `workspace:write`) and `presence` (both ways, scope `workspace:read`). The SDK channel runtime adds sequence numbers, the replay ring and the heartbeat. The host supplies the messages only. The door serves the route `GET /api/v1/workspaces/{id}/channel/{kind}`. The WebSocket upgrade presents the one-use `channel_id` (30 s) that `workspace.channel.open` returned. The host never sees the ticket or a credential. The three host kinds set `secret_bearing` false.

## Refusal codes

`CHANNEL_KIND_UNKNOWN`, `CHANNEL_LIMIT`, `CHANNEL_RESUME_EXPIRED`, `CHANNEL_MESSAGE_TOO_LARGE`, `CHANNEL_BACKPRESSURE`. The runtime emits them. The host adds `CHANNEL_LIMIT` for more than 256 watched directories or 16 collab clients.

## Authoritative types

`packages/workspace-host/glebe_connector/processes/channels.py` in the processes family (planned) declares the kinds. `packages/workspace-host/glebe_connector/watch.py`, `collab.py` and `presence.py` (planned) serve them.

## Test vectors

`tests/vectors/channel_declaration.json` (planned) holds the seven declared kinds. Both specifications test against it.
