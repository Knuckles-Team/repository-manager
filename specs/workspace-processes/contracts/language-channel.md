# Contract — the language server relay on the lsp channel

Seam between the workspace host and the editor package. The connector relays the bytes of one language server over the `lsp` channel. The editor client builds protocol messages from the stream.

Provider: repository-manager RM-WORKSPACE-PROCESSES-R002.2
Consumer: arbora-ide IDE-EDITOR-R002.1

## Wire shape

The channel is opened with `language_id`. Each frame starts with a tag byte. Tag `0x00` carries raw bytes of the server, client to server and server to client, in chunks of at most 65536 bytes. The connector never reads these bytes. A message of the language server protocol may span several frames and several messages may share one. The client reassembles messages from the header and content length of the protocol.

Tag `0x01` is a state frame from server to client: one byte state (`0` Starting, `1` Running, `2` Backoff, `3` Failed, `4` Stopped), an unsigned 32-bit big-endian restart count, an unsigned 32-bit big-endian resident memory in MiB, and in Failed the last 65536 bytes of standard error. After a restart the client sends a new `initialize` request, because the new process holds no session. Input that arrives while the state is not Running is discarded and answered with a state frame. The channel is secret-bearing.

## Refusal codes

- `TOOL_NOT_ADMITTED`: the language id has no catalog entry, or an override names a missing entry.
- `CAPABILITY_ABSENT`: the entry exists and its executable is missing on this host.
- `PACK_NOT_ADMITTED`: the entry names a tool pack that the host digest store lacks, or whose file hashes to another digest.
- `CHANNEL_LIMIT`: a second channel asks for a language that already has a client.
- `WORKSPACE_TRUST_REQUIRED`: the workspace is untrusted.
- `WORKSPACE_STATE_ILLEGAL`: input frames while the server is not Running.

## Authoritative types

The frame tags in `data-model.md` (Language and debug frames). `packages/workspace-host/glebe_connector/processes/relay.py` and `language.py` (planned). The `Channel` of the editor package source contract (planned).

## Test vectors

`packages/workspace-host/tests/test_relay.py::relay_is_byte_transparent` and `packages/workspace-host/tests/test_hot_path_lsp.py::test_language_server_journey_through_channel_runtime` in this repository, and the editor client vectors of `IDE-EDITOR-R002.1`.
