"""ImapConnection tests — the polling layer the adapter tests never reach.

`tests/channels/test_imap.py` drives the adapter in mock mode, and mock mode
short-circuits `fetch_unseen()` before a single IMAP command is issued. That
left this file's three real bugs invisible to a green suite:

  1. A long-lived session serves a stale mailbox view. Servers only flush
     pending untagged EXISTS when the client issues a command, so a bridge
     that connected before a message arrived never saw it. NOOP is that
     command.
  2. Fetching with (RFC822) implicitly sets \\Seen, so merely *reading* a
     message marked it read — including messages the adapter went on to drop.
  3. search/fetch/store were sequence-number commands whose results were
     stored as "uid". Sequence numbers shift on expunge, so the persistent
     dedup in UidTracker was keying on unstable values.

The fake server below is written to fail loudly on each of those: new mail is
withheld until NOOP, an RFC822 fetch sets \\Seen the way a real server does,
and the non-UID command methods raise.

Lives in tests/ rather than tests/channels/ on purpose: the conftest there
treats every `test_<name>.py` as a channel and tries to import
`glc.channels.catalogue.<name>.adapter`. This file tests a connection, not a
channel, so it has no such adapter to import.
"""

from __future__ import annotations

import pytest

from glc.channels.catalogue.imap.connection import ImapConnection


class FakeIMAP4:
    """Stands in for imaplib.IMAP4_SSL, modelling the behaviour that bit us.

    *delivered* messages are visible immediately; *pending* ones are withheld
    until NOOP, mimicking a server holding untagged EXISTS for a session that
    was SELECTed before they arrived.
    """

    def __init__(self, delivered: list[int], unseen: list[int], pending: list[int] | None = None):
        self.uids = list(delivered)
        self.unseen = set(unseen)
        self.pending = list(pending or [])
        self.calls: list[tuple[str, tuple]] = []
        self.noops = 0

    # -- the command the bridge must issue before it can trust a search ----
    def noop(self):
        self.noops += 1
        for uid in self.pending:                 # server flushes EXISTS
            self.uids.append(uid)
            self.unseen.add(uid)
        self.pending.clear()
        return "OK", [b"NOOP completed"]

    # -- sequence-number commands: using these at all is the bug ----------
    def search(self, *a):
        raise AssertionError("used sequence-number SEARCH; must be UID SEARCH")

    def fetch(self, *a):
        raise AssertionError("used sequence-number FETCH; must be UID FETCH")

    def store(self, *a):
        raise AssertionError("used sequence-number STORE; must be UID STORE")

    # -- UID commands ------------------------------------------------------
    def uid(self, command, *args):
        self.calls.append((command, args))
        if command == "SEARCH":
            return "OK", [self._search(args[1:])]
        if command == "FETCH":
            uid, item = int(args[0]), args[1]
            if "PEEK" not in item:
                self.unseen.discard(uid)          # a real server sets \Seen here
            return "OK", [(b"1 (BODY[] {3}", f"body-of-{uid}".encode()), b")"]
        if command == "STORE":
            uid, flags = int(args[0]), args[2]
            if flags == "\\Seen":
                self.unseen.discard(uid)
            return "OK", [b""]
        raise AssertionError(f"unexpected UID command {command}")

    def _search(self, criteria: tuple) -> bytes:
        if criteria == ("ALL",):
            hits = sorted(self.uids)
        elif criteria and criteria[0] == "UID":
            floor = int(criteria[1].split(":")[0])
            top = max(self.uids) if self.uids else 0
            # "n:*" degenerates to include the highest UID when n exceeds it,
            # so a floor above the mailbox still yields the last message. The
            # other criteria (UNSEEN) still apply on top of the range.
            hits = sorted(u for u in self.unseen if u >= min(floor, top))
        else:
            hits = sorted(self.unseen)
        return b" ".join(str(u).encode() for u in hits)


def make_conn(server: FakeIMAP4) -> ImapConnection:
    conn = ImapConnection(host="imap.example.test", port=993, user="bot@example.test", password="x")
    conn._conn = server
    return conn


# ----------------------------------------------------------------------
# 1. staleness — the bug that made the bridge silently never see new mail
# ----------------------------------------------------------------------

def test_new_mail_arriving_after_select_is_still_found():
    """Mail that lands after SELECT must be picked up, not ignored forever."""
    server = FakeIMAP4(delivered=[100, 101], unseen=[], pending=[102])
    conn = make_conn(server)

    found = conn.fetch_unseen(min_uid=100)

    assert [m["uid"] for m in found] == [102], "message that arrived post-SELECT was missed"
    assert server.noops >= 1, "no NOOP issued; the search ran against a stale mailbox view"


def test_noop_precedes_every_search():
    server = FakeIMAP4(delivered=[1, 2, 3], unseen=[3])
    conn = make_conn(server)

    conn.fetch_unseen()
    conn.fetch_unseen()

    assert server.noops == 2, "NOOP must be issued once per poll, not once per session"


# ----------------------------------------------------------------------
# 2. PEEK — reading a message must not mark it read
# ----------------------------------------------------------------------

def test_fetching_does_not_mark_messages_read():
    """Only mark_seen() may set \\Seen. A plain RFC822 fetch sets it implicitly."""
    server = FakeIMAP4(delivered=[10, 11], unseen=[10, 11])
    conn = make_conn(server)

    conn.fetch_unseen()

    assert server.unseen == {10, 11}, "fetch flagged messages read; use BODY.PEEK[], not RFC822"


def test_fetch_uses_body_peek():
    server = FakeIMAP4(delivered=[10], unseen=[10])
    conn = make_conn(server)

    conn.fetch_unseen()

    items = [args[1] for cmd, args in server.calls if cmd == "FETCH"]
    assert items and all("BODY.PEEK[" in i for i in items), f"expected BODY.PEEK[], got {items}"
    assert not any("RFC822" in i for i in items)


def test_mark_seen_is_what_sets_the_flag():
    server = FakeIMAP4(delivered=[10], unseen=[10])
    conn = make_conn(server)

    conn.mark_seen(10)

    assert server.unseen == set()
    assert ("STORE", ("10", "+FLAGS", "\\Seen")) in server.calls


# ----------------------------------------------------------------------
# 3. UIDs, not sequence numbers
# ----------------------------------------------------------------------

def test_only_uid_commands_are_issued():
    """FakeIMAP4.search/fetch/store raise, so any non-UID call fails here."""
    server = FakeIMAP4(delivered=[1, 2, 3], unseen=[2, 3])
    conn = make_conn(server)

    conn.fetch_unseen()
    conn.mark_seen(2)
    conn.current_max_uid()

    assert {cmd for cmd, _ in server.calls} <= {"SEARCH", "FETCH", "STORE"}


def test_current_max_uid_reports_the_high_water_mark():
    assert make_conn(FakeIMAP4(delivered=[7, 42, 3884], unseen=[])).current_max_uid() == 3884
    assert make_conn(FakeIMAP4(delivered=[], unseen=[])).current_max_uid() == 0


# ----------------------------------------------------------------------
# 4. backlog bounding
# ----------------------------------------------------------------------

def test_high_water_mark_ignores_an_existing_backlog():
    """A personal mailbox full of unread mail is not a work queue."""
    server = FakeIMAP4(delivered=list(range(1, 2308)), unseen=list(range(1, 2308)))
    conn = make_conn(server)

    assert conn.fetch_unseen(min_uid=conn.current_max_uid() + 1) == []
    assert len(server.unseen) == 2307, "backlog was touched despite the floor"


def test_range_search_quirk_does_not_leak_a_stale_message():
    """"n:*" yields the highest UID even when it is below n, so the caller
    has to re-apply its own floor or it re-delivers one old message forever."""
    server = FakeIMAP4(delivered=[1, 2, 3], unseen=[3])
    conn = make_conn(server)

    assert server._search(("UID", "99:*", "UNSEEN")) == b"3", "fake server must reproduce the quirk"
    assert conn.fetch_unseen(min_uid=99) == [], "floor not re-applied; stale message leaked through"


def test_limit_caps_a_poll_oldest_first():
    server = FakeIMAP4(delivered=list(range(1, 51)), unseen=list(range(1, 51)))
    conn = make_conn(server)

    got = [m["uid"] for m in conn.fetch_unseen(limit=20)]

    assert got == list(range(1, 21)), "limit must take the oldest first so nothing starves"


# ----------------------------------------------------------------------
# 5. mock mode still bypasses the network entirely
# ----------------------------------------------------------------------

def test_mock_mode_short_circuits_before_any_command():
    class Mock:
        inbound_events = [{"uid": 1, "raw": b"raw"}]

    conn = ImapConnection(host="unused", port=0, user="u", password="p", mock=Mock())

    assert conn.fetch_unseen() == [{"uid": 1, "raw": b"raw"}]
    assert conn.current_max_uid() == 0
    conn.mark_seen(1)  # must be a no-op, not an AttributeError on a missing socket


@pytest.mark.parametrize("uids,unseen,floor,expected", [
    ([1, 2, 3], [1, 2, 3], None, [1, 2, 3]),
    ([1, 2, 3], [2], None, [2]),
    ([1, 2, 3], [1, 2, 3], 2, [2, 3]),
    ([1, 2, 3], [], 2, []),
])
def test_search_floor_matrix(uids, unseen, floor, expected):
    conn = make_conn(FakeIMAP4(delivered=uids, unseen=unseen))
    assert [m["uid"] for m in conn.fetch_unseen(min_uid=floor)] == expected
