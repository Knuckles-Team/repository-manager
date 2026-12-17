"""Secrets by reference: the child sees the value, nothing else does."""

from __future__ import annotations

import logging
import pickle
import sys

from glebe_connector import secrets, spawn
from glebe_connector.errors import REFERENCE_UNRESOLVED, Refusal
from support import hosts

PRINT_ENV = "import os; print(os.environ.get('API_KEY', 'absent'))"


# spec: RM-WORKSPACE-HOST-R005.2
def reference_resolved_on_host_never_returned(tmp_path, host, api, monkeypatch, caplog):
    services, manager = host
    value = hosts.canary("canary")
    monkeypatch.setenv("SOURCE_OF_API_KEY", value)
    with caplog.at_level(logging.DEBUG):
        record = hosts.open_workspace(
            api, secret_refs={"API_KEY": "env://SOURCE_OF_API_KEY"}
        )
        api.trust_set(record.id, "Grant")
        stored = services.workspaces.get(record.id, hosts.TENANT)
        done = spawn.run_capture(
            services,
            stored,
            spawn.StartSpec(kind="test", argv=(sys.executable, "-c", PRINT_ENV)),
        )
    assert done.stdout.decode().strip() == value  # the child sees the value
    served = [
        api.get(record.id).model_dump_json(),
        "".join(w.model_dump_json() for w in api.list()),
        api.trust_get(record.id).model_dump_json(),
        api.checkout_ref(record.id).model_dump_json(),
        str(manager.calls),
        caplog.text,
    ]
    assert all(value not in text for text in served)
    assert value.encode() not in (tmp_path / "state" / "state.db").read_bytes()
    assert "SOURCE_OF_API_KEY" not in served[0]  # the path part is never served
    resolved = secrets.resolve_env(stored, services.provider)
    assert resolved["API_KEY"] == value
    texts = [repr(resolved), str(resolved), f"{resolved}", repr(pickle.dumps(resolved))]
    assert all(value not in text for text in texts)
    assert "API_KEY" in repr(resolved)
    assert pickle.loads(pickle.dumps(resolved))["API_KEY"] != value


# spec: RM-WORKSPACE-HOST-R005.2
def an_unresolvable_reference_refuses_the_start(tmp_path, host, api):
    services, _ = host
    marker = tmp_path / "ran"
    record = hosts.open_workspace(
        api, secret_refs={"TOKEN_X": "env://DEFINITELY_UNSET_FOR_TEST"}
    )
    api.trust_set(record.id, "Grant")
    stored = services.workspaces.get(record.id, hosts.TENANT)
    code = f"open({str(marker)!r}, 'w').write('x')"
    try:
        spawn.spawn(
            services,
            stored,
            spawn.StartSpec(kind="test", argv=(sys.executable, "-c", code)),
        )
    except Refusal as refusal:
        assert refusal.code == REFERENCE_UNRESOLVED
        assert "TOKEN_X" in str(refusal) and "DEFINITELY_UNSET" not in str(refusal)
    else:
        raise AssertionError("an unresolvable reference must refuse the start")
    assert not marker.exists() and spawn.running(record.id) == []
    assert (
        hosts.refusal_code(
            lambda: hosts.open_workspace(
                api, key="bad", secret_refs={"A": "not-a-reference"}
            )
        )
        == REFERENCE_UNRESOLVED
    )
    assert (
        hosts.refusal_code(
            lambda: hosts.open_workspace(
                api, key="bad2", secret_refs={"1bad name": "env://X"}
            )
        )
        == REFERENCE_UNRESOLVED
    )


# spec: RM-WORKSPACE-HOST-R005.2
def no_value_reaches_logs_traces_or_errors(host, api, monkeypatch, caplog):
    services, _ = host
    value = hosts.canary("trace")
    monkeypatch.setenv("SOURCE_TWO", value)
    seen: list[str] = []
    with caplog.at_level(logging.DEBUG):
        record = hosts.open_workspace(
            api,
            secret_refs={
                "GOOD": "env://SOURCE_TWO",
                "BAD": "env://NOT_SET_ANYWHERE_FOR_TEST",
            },
        )
        api.trust_set(record.id, "Grant")
        stored = services.workspaces.get(record.id, hosts.TENANT)
        try:
            spawn.spawn(
                services,
                stored,
                spawn.StartSpec(kind="test", argv=(sys.executable, "-c", "pass")),
            )
        except Exception as error:
            seen.append(str(error) + repr(error))
        only_good = spawn.StartSpec(
            kind="test",
            argv=(sys.executable, "-c", PRINT_ENV.replace("API_KEY", "GOOD")),
            secret_refs=("GOOD",),
        )
        done = spawn.run_capture(services, stored, only_good)
    assert done.stdout.decode().strip() == value
    assert seen and all(value not in text for text in seen)
    assert value not in caplog.text
    assert all(
        value not in w.model_dump_json() for w in services.workspaces.list(hosts.TENANT)
    )
