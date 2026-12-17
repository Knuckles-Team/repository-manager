# Deployment

<!-- BEGIN GENERATED: deployment-options -->
## Deployment Options

`repository-manager` supports local stdio, a loopback-only development listener, a
least-privilege stdio container, and a remote authenticated HTTPS boundary.
Provider endpoint, credential, selector, identity, and trust material are supplied
at runtime through `AgentConfig`; none is stored in this repository.

### Installed stdio process

```json
{
  "mcpServers": {
    "repository-manager": {
      "command": "repository-manager-mcp",
      "args": [],
      "env": {"MCP_TOOL_MODE": "intent"}
    }
  }
}
```

### Loopback development listener

```bash
repository-manager-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

Do not expose this listener beyond loopback. Network deployments require direct TLS
or an explicitly trusted TLS-terminating ingress, configured authentication, exact
`MCP_ALLOWED_HOSTS`, and an exact trusted-proxy CIDR policy.

### Least-privilege local container

```bash
docker run -i --rm \
  --read-only \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --pids-limit=256 \
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
  -e TRANSPORT=stdio \
  registry.example.invalid/repository-manager@sha256:<digest> repository-manager-mcp
```

The operator projects the selected AgentConfig profile into the process at runtime;
the image remains immutable and contains no environment connection profile.

### Remote authenticated HTTPS endpoint

```json
{
  "mcpServers": {
    "repository-manager": {"url": "https://service.example.invalid/mcp"}
  }
}
```

Store the real remote URL, outbound identity reference, and TLS-profile reference in
`AgentConfig`, not in MCP client JSON or documentation.
<!-- END GENERATED: deployment-options -->

This page covers running `repository-manager` as a long-lived server: the
transports, a Docker Compose stack, putting it behind a
Caddy reverse proxy, and giving it a DNS name with Technitium.

> `repository-manager` is an MCP server only (console script
> `repository-manager-mcp`): a typed, deterministic tool surface that a policy
> router or an external agent calls. It uses no LLM endpoint.

## Run the MCP server

The transport is selected with `--transport` (or the `TRANSPORT` env var):

=== "stdio (default)"

    ```bash
    repository-manager-mcp
    ```
    For IDE / desktop MCP clients that launch the server as a subprocess.

=== "streamable-http"

    ```bash
    repository-manager-mcp --transport streamable-http --host 0.0.0.0 --port 8000
    ```
    A network server with a `/health` endpoint and `/mcp` route.

=== "sse"

    ```bash
    repository-manager-mcp --transport sse --host 0.0.0.0 --port 8000
    ```

Health check (HTTP transports):

```bash
curl -s http://localhost:8000/health        # {"status":"OK"}
```

## Configuration (environment)

`repository-manager` is configured entirely from the environment. The **required**
set:

| Var | Default | Meaning |
|---|---|---|
| `REPOSITORY_MANAGER_WORKSPACE` | deployment-provided | Root directory containing the managed Git repositories |
| `REPO_MANAGER_URL` | `http://localhost:8000` | Base URL of the running service |
| `REPO_MANAGER_USERNAME` | `admin` | Service identity |
| `REPO_MANAGER_PASSWORD` | _(unset)_ | Service credential / token |
| `HOST` | `0.0.0.0` | Bind address (HTTP transports) |
| `PORT` | `8000` | Bind port (HTTP transports) |
| `TRANSPORT` | `stdio` | `stdio`, `streamable-http`, or `sse` |
| `MISCTOOL` | `True` | Register the miscellaneous tool set |
| `GIT_OPERATIONSTOOL` | `True` | Register the bulk Git tool set |
| `WORKSPACE_MANAGEMENTTOOL` | `True` | Register the workspace-management tool set |
| `PROJECT_MANAGEMENT_TOOL` | `True` | Register the project-management tool set |

Telemetry (`ENABLE_OTEL`,
`OTEL_EXPORTER_OTLP_*`) and access governance (`EUNOMIA_TYPE`,
`EUNOMIA_POLICY_FILE`, `EUNOMIA_REMOTE_URL`) are optional. The full set, with
required-vs-optional separation, is documented in
[`.env.example`](https://github.com/Knuckles-Team/repository-manager/blob/main/.env.example).
Copy it to `.env` and populate only what the operator use.

### Optional settings

Workspace and git operations:

| Var | Default | Meaning |
|---|---|---|
| `REPOSITORY_MANAGER_WORKSPACE_ROOT` | _(unset)_ | Runtime-injected workspace root. Resolution order is `REPOSITORY_MANAGER_WORKSPACE`, then `WORKSPACE_PATH`, then this, then the current directory |
| `WORKSPACE_YML` | `workspace.yml` | Workspace manifest filename |
| `WORKSPACE_REPORTS` | _(unset)_ | Directory for generated reports, such as the VCS enumeration manifest |
| `REPOSITORY_MANAGER_WORKTREE_ROOT` | _(unset)_ | Root directory for managed worktrees |
| `REPOSITORY_MANAGER_DEFAULT_BRANCH` | `main` | Default branch name for git operations |
| `REPOSITORY_MANAGER_THREADS` | `12` | Parallel threads for bulk git operations |
| `REPOSITORY_MANAGER_CLONE_FILTER` | _(unset)_ | Partial-clone filter passed to `git clone`; only `blob:none` and `tree:0` are accepted, anything else is ignored |
| `RM_GATE_BEFORE_PUSH` | `true` | Run the pre-commit gates (without the full pytest suite) before pushing; set `false` to bypass |
| `RM_GATE_TIMEOUT_SECONDS` | per stage: `fast` 600, `heavy` 5400, `manual` 600 | Wall-clock ceiling in seconds for one pre-commit gate stage |

Hosting-service credentials. Each has a legacy alias that is read when the primary is unset:

| Var | Alias | Meaning |
|---|---|---|
| `GITLAB_URL` | `GITLAB_HOST` | GitLab base URL |
| `GITLAB_TOKEN` | `GITLAB_PRIVATE_TOKEN` | GitLab access token |
| `GITHUB_TOKEN` | `GH_TOKEN` | GitHub access token |

Validation concurrency. The number of validation workers is the smaller of a CPU budget and a RAM budget:

| Var | Default | Meaning |
|---|---|---|
| `RM_MAX_WORKERS` | _(auto)_ | Explicit worker count; skips the computation below |
| `RM_CPU_FRACTION` | `0.20` | Fraction of logical cores to use |
| `RM_RAM_FRACTION` | `0.20` | Fraction of host RAM to use |
| `RM_WORKER_MEM_GB` | `1.5` | Assumed RAM per worker |
| `RM_JOB_STALE_SECONDS` | `1800` | Seconds before an in-flight job is treated as stale and reaped |

Dependency readiness and task ledger:

| Var | Default | Meaning |
|---|---|---|
| `RM_DEPENDENCY_READINESS_OVERRIDE_REASON` | _(unset)_ | A non-empty reason bypasses a failing dependency-readiness check. The bypass is printed in a banner and appended to an audit log each time it fires |
| `UV_INDEX_URL`, `UV_EXTRA_INDEX_URL`, `PIP_INDEX_URL`, `PIP_EXTRA_INDEX_URL` | _(unset)_ | Package indexes consulted by the artifact-availability check (extra-index values are space-separated) |
| `RM_TASK_LEDGER_FLEET` | `unknown` | Caller identity recorded against a task-queue reservation |
| `RM_TASK_LEDGER_SESSION` | _(empty)_ | Caller lane or session id recorded against a task-queue reservation |

Lanes and identity:

| Var | Default | Meaning |
|---|---|---|
| `AU_LANE_TEMP_ROOT` | `$HOME/.al` | Absolute path that replaces the per-lane temp root (pytest basetemp, `TMPDIR`, pre-commit store, cargo target directory). A blank or relative value is refused |
| `MERISTEM_HOST_INVENTORY` | _(unset)_ | JSON document of host identities and capability roles for cross-host lane scoping; unset treats every host as unknown |
| `COMMIT_IDENTITY_ALLOWLIST` | _(unset)_ | Path to the commit-identity allowlist JSON (`{"version": ..., "identities": [{"name": ..., "email": ...}]}`), shared with the pipelines commit gate and read by `repository-manager-governance history-identity` |
| `CONNECTOR_CONFIG_DIR` | `~/.config/scion-sdk` | Directory searched for `inventory.yaml` when seeding remote-worker capacity |

## Docker Compose

The repo ships [`docker/mcp.compose.yml`](https://github.com/Knuckles-Team/repository-manager/blob/main/docker/mcp.compose.yml).
It reads a sibling `.env` and publishes the HTTP server on `:8000`:

```yaml
services:
  repository-manager-mcp:
    image: example/repository-manager@sha256:<digest>
    container_name: repository-manager-mcp
    hostname: repository-manager-mcp
    restart: always
    env_file:
      - ../.env
    environment:
      - PYTHONUNBUFFERED=1
      - HOST=0.0.0.0
      - PORT=8000
      - TRANSPORT=streamable-http
    ports:
      - "8000:8000"
    healthcheck:
      test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
      interval: 30s
      timeout: 10s
      retries: 3
```

```bash
cp .env.example .env          # then edit REPOSITORY_MANAGER_WORKSPACE etc.
docker compose -f docker/mcp.compose.yml up -d
docker compose -f docker/mcp.compose.yml logs -f
```

## Behind a Caddy reverse proxy

Expose the HTTP server on a hostname with automatic TLS. Add to the operator's `Caddyfile`:

```caddy
# Internal (self-signed) — homelab .example.invalid zone
repository-manager.example.invalid {
    tls internal
    reverse_proxy repository-manager-mcp:8000
}
```

```caddy
# Public — automatic Let's Encrypt
repository-manager.example.com {
    reverse_proxy repository-manager-mcp:8000
}
```

Reload Caddy:

```bash
docker compose -f services/caddy/compose.yml exec caddy caddy reload --config /etc/caddy/Caddyfile
```

## DNS with Technitium

Point the hostname at the host running Caddy. Via the Technitium API:

```bash
curl -s "http://technitium.example.invalid:5380/api/zones/records/add" \
  --data-urlencode "token=$TECHNITIUM_DNS_TOKEN" \
  --data-urlencode "domain=repository-manager.example.invalid" \
  --data-urlencode "zone=arpa" \
  --data-urlencode "type=A" \
  --data-urlencode "ipAddress=192.0.2.10" \
  --data-urlencode "ttl=3600"
```

…or add an **A record** `repository-manager.example.invalid → <caddy-host-ip>` in the Technitium
web console (`http://technitium.example.invalid:5380`). The ecosystem
[`technitium-dns-mcp`](https://knuckles-team.github.io/technitium-dns-mcp/) automates
this as a tool.

## Register with an MCP client

Add to the operator's client's `mcp_config.json` (multiplexer nickname `rep`):

```json
{
  "mcpServers": {
    "repository-manager": {
      "command": "uv",
      "args": ["run", "repository-manager-mcp"],
      "env": {
        "REPOSITORY_MANAGER_WORKSPACE": "<WORKSPACE_ROOT>"
      }
    }
  }
}
```

For a remote HTTP server, point the client at
`http://repository-manager.example.invalid/mcp` instead.
