"""The declared connector: one entry point, one tool per method, scopes, actor binding, no listener."""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import tomllib
from pathlib import Path

import glebe_connector
from fastmcp import Client
from glebe_connector import api_client, auth
from glebe_connector.api_client import WorkspaceApi
from glebe_connector.settings import Settings
from scion_sdk import connector as sdk_connector
from scion_sdk import identity
from scion_sdk.mcp import actor_binding
from support import hosts, scans, served

PACKAGE_ROOT = Path(__file__).resolve().parents[1]

#: The tools the specification lists; this lane serves the subset its rows build.
SPECIFIED = {
    "workspace_list",
    "workspace_facts",
    "workspace_get",
    "workspace_open",
    "workspace_close",
    "workspace_capabilities",
    "workspace_checkout_ref",
    "workspace_packs_load",
    "workspace_files_list",
    "workspace_files_stat",
    "workspace_files_read",
    "workspace_files_write",
    "workspace_files_create",
    "workspace_files_delete",
    "workspace_files_rename",
    "workspace_search_text",
    "workspace_trust_get",
    "workspace_trust_set",
    "workspace_audit_list",
}


# spec: RM-WORKSPACE-HOST-R009.1
def the_entry_point_and_one_tool_per_method_are_declared():
    pyproject = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["entry-points"]["scion_sdk.connector"] == {
        "glebe-connector": "glebe_connector:connector"
    }
    resolved = sdk_connector.resolve_connector("glebe_connector")
    assert (
        resolved.name == "glebe-connector"
        and resolved.connector.tool_prefix == "workspace"
    )
    methods = {
        name
        for name, member in inspect.getmembers(
            api_client.WorkspaceApi, inspect.isfunction
        )
        if not name.startswith("_")
    }
    _, tools = served.tools()
    assert set(tools) == {f"workspace_{m}" for m in methods}
    assert set(tools) <= SPECIFIED
    assert set(tools) == set(glebe_connector.TOOL_SCOPES)
    first_lane = SPECIFIED - {
        "workspace_packs_load",
        "workspace_search_text",
        "workspace_audit_list",
    }
    assert set(tools) == first_lane


# spec: RM-WORKSPACE-HOST-R009.1
def every_tool_declares_a_scope_and_requires_an_actor():
    server, tools = served.tools()
    expected_read = {
        n
        for n in tools
        if n.split("_", 1)[1].startswith(
            (
                "list",
                "facts",
                "get",
                "capabilities",
                "checkout_ref",
                "files_list",
                "files_stat",
                "files_read",
                "trust_get",
            )
        )
    }
    for name, tool in tools.items():
        assert tool.meta[actor_binding.ACTOR_REQUIRED_META] is (
            name != "workspace_facts"
        )
        scope = tool.meta["eg.operation"]["scope"]
        assert scope in {"workspace:read", "workspace:write", "workspace:exec"}
        assert (scope == "workspace:read") == (name in expected_read), name

    async def refused():
        async with Client(server) as client:
            try:
                await client.call_tool("workspace_list", {})
            except Exception as error:
                return str(error)
            return ""

    assert "requires an acting user" in asyncio.run(refused())

    async def declaration():
        async with Client(server) as client:
            return (await client.read_resource("connector://resources"))[0].text

    text = asyncio.run(declaration())
    for scope in ("workspace:read", "workspace:write", "workspace:exec"):
        assert scope in text


# spec: RM-WORKSPACE-HOST-R009.1
def served_calls_reach_the_api_and_redact_secret_fields(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    monkeypatch.setenv("WORKSPACE_TENANT", hosts.TENANT)
    monkeypatch.setenv("WORKSPACE_STATE_DIR", str(state))
    auth.get_client.cache_clear()
    monkeypatch.setattr(actor_binding, "request_actor", lambda **_kwargs: hosts.human())
    seeded, _ = hosts.make_services(tmp_path)
    seeded.settings = Settings(tenant=hosts.TENANT, location="local", state_dir=state)
    with identity.use_actor(hosts.human()):
        record = hosts.open_workspace(WorkspaceApi(seeded))
    root = Path(seeded.workspaces.get(record.id, hosts.TENANT).root)
    body = "password = " + hosts.canary("shape") + "\n"
    (root / "config.txt").write_text(body)
    server, tools = served.tools()

    async def call():
        async with Client(server) as client:
            capabilities = await client.call_tool("workspace_capabilities", {})
            listed = await client.call_tool("workspace_list", {})
            read = await client.call_tool(
                "workspace_files_read",
                {"workspace_id": record.id, "path": "config.txt"},
            )
            ref = await client.call_tool(
                "workspace_checkout_ref", {"workspace_id": record.id}
            )
            return (
                capabilities.structured_content,
                [json.loads(c.text) for c in listed.content],
                read.structured_content,
                ref.structured_content,
            )

    try:
        capabilities, listed, read, ref = asyncio.run(call())
    finally:
        auth.get_client.cache_clear()
    assert capabilities["channels"] == ["watch", "collab", "presence"]
    assert capabilities["tenant"] == hosts.TENANT
    assert [w["id"] for w in listed[0]] == [record.id]
    assert read["content"] == body  # a secret-bearing field is served whole
    stored = seeded.workspaces.get(record.id, hosts.TENANT)
    assert ref["fence_token"] == stored.fence_token and "root" not in listed[0][0]
    schemas = {
        "files_read": tools["workspace_files_read"].output_schema["properties"][
            "content"
        ],
        "checkout_ref": tools["workspace_checkout_ref"].output_schema["properties"][
            "fence_token"
        ],
        "write_in": tools["workspace_files_write"].parameters["properties"]["content"],
        "create_in": tools["workspace_files_create"].parameters["properties"][
            "content"
        ],
    }
    assert all(schema.get("x-secret-bearing") is True for schema in schemas.values()), (
        schemas
    )


# spec: RM-WORKSPACE-HOST-R009.1
def the_server_opens_no_listener():
    banned_modules = {
        "socket",
        "socketserver",
        "http",
        "uvicorn",
        "aiohttp",
        "starlette",
        "fastapi",
    }
    banned_calls = {"start_server", "create_server", "listen", "bind", "serve_forever"}
    offenders = []
    for name, node in scans.nodes(PACKAGE_ROOT / "glebe_connector"):
        hit = scans.banned_import(scans.import_names(node), banned_modules)
        if isinstance(node, ast.Attribute) and node.attr in banned_calls:
            hit = node.attr
        if hit:
            offenders.append(f"{scans.where(name, node)} {hit}")
    assert offenders == []
    before = served.listening_ports()
    served.tools()
    assert served.listening_ports() == before
