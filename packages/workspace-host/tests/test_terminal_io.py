"""PTY input, output and resize through the channel runtime."""

from __future__ import annotations

import fcntl
import struct
import termios

import pytest
from glebe_connector.errors import TERMINAL_FRAME_INVALID, Refusal
from scion_sdk.channel.session import ChannelRefusal
from support import terminals
from support.terminals import DATA, RESIZE


# spec: RM-WORKSPACE-PROCESSES-R001.2
def test_bytes_round_trip_unchanged_and_resize_applies(channels, trusted):
    session, terminal, wire = terminals.open_terminal(channels, trusted)
    payload = bytes(range(32, 127)) * 40 + b"\x00\xff\x80\x1b[31m"
    assert terminals.send(session, 1, DATA, payload)
    assert wire.wait_length(len(payload))
    assert wire.output() == payload  # in order and unchanged
    terminals.send(session, 2, RESIZE, terminals.resize_frame(132, 43))
    fd = terminal.process.master_fd
    rows, cols, _, _ = struct.unpack(
        "HHHH", fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8)
    )
    assert (cols, rows) == (132, 43)
    assert (terminal.cols, terminal.rows) == (132, 43)


# spec: RM-WORKSPACE-PROCESSES-R001.2
@pytest.mark.parametrize(
    "frame",
    [
        bytes([9]) + b"x",
        bytes([RESIZE]) + terminals.resize_frame(0, 24),
        bytes([RESIZE]) + terminals.resize_frame(80, 0),
        bytes([RESIZE]) + terminals.resize_frame(1001, 24),
        bytes([RESIZE]) + terminals.resize_frame(80, 501),
        bytes([RESIZE]) + b"\x00",
    ],
    ids=[
        "unknown_tag",
        "zero_cols",
        "zero_rows",
        "cols_over",
        "rows_over",
        "short_resize",
    ],
)
def test_an_invalid_frame_refuses_and_changes_nothing(channels, trusted, frame):
    session, terminal, _ = terminals.open_terminal(channels, trusted)
    with pytest.raises(Refusal) as refused:
        session.receive(1, frame)
    assert refused.value.code == TERMINAL_FRAME_INVALID
    assert (terminal.cols, terminal.rows) == (80, 24)


# spec: RM-WORKSPACE-PROCESSES-R001.2
def test_a_frame_over_the_limit_is_refused_before_the_handler(channels, trusted):
    session, _, wire = terminals.open_terminal(channels, trusted)
    with pytest.raises(ChannelRefusal) as refused:
        session.receive(1, bytes([DATA]) + b"x" * 65536)
    assert refused.value.reason == "CHANNEL_MESSAGE_TOO_LARGE"
    assert wire.output() == b""


# spec: RM-WORKSPACE-PROCESSES-R001.2
def test_output_is_delivered_in_chunks_of_at_most_16384_bytes(channels, trusted):
    session, _, wire = terminals.open_terminal(channels, trusted)
    blob = b"a" * 60000
    terminals.send(session, 1, DATA, blob)
    assert wire.wait_length(len(blob))
    assert wire.output() == blob
    assert max(len(p) - 1 for p in wire.payloads()) <= 16384


# spec: RM-WORKSPACE-PROCESSES-R001.2
def test_the_window_opens_at_the_size_asked_for(channels, trusted):
    _, terminal, _ = terminals.open_terminal(channels, trusted, cols=100, rows=30)
    fd = terminal.process.master_fd
    rows, cols, _, _ = struct.unpack(
        "HHHH", fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8)
    )
    assert (cols, rows) == (100, 30)
