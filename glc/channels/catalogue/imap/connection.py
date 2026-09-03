"""IMAP connection manager — LOGIN, SELECT, IDLE, and reconnect with backoff.

IMAP connections are long-lived TCP sessions. Unlike REST APIs they can
drop silently (NAT timeout, server restart, flaky network) without raising
an error until the next command is sent. This module handles:

  - SSL/TLS connection to IMAP port 993 (imaplib.IMAP4_SSL)
  - UID SEARCH UNSEEN → UID FETCH BODY.PEEK[] for polling (PEEK so that
    reading a message does not itself set \\Seen)
  - STORE +FLAGS \\Seen after successful processing
  - IDLE command for push-like behaviour (server notifies on new mail)
  - Exponential reconnect backoff: 1 → 2 → 4 → 8 → 16 → 32 → 60 seconds

Mock mode
---------
When a mock object is injected (tests), no real TCP socket is opened.
  - connect() / close() / mark_seen() / idle_*() are no-ops.
  - fetch_unseen() returns mock.inbound_events (list of raw-bytes dicts).
  - reconnect() delegates to mock.pop_disconnect() for the signal.
"""

from __future__ import annotations

import imaplib
import logging
import ssl
import time
from typing import Any

try:
    import certifi
except ImportError:
    certifi = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

# Exponential backoff delays in seconds, capped at 60.
_BACKOFF = [1, 2, 4, 8, 16, 32, 60]


class ImapConnection:
    """Manages a single IMAP SSL session with automatic reconnection.

    Usage (production):
        conn = ImapConnection(host="imap.zoho.in", port=993,
                              user="bot@your-domain.com", password="<app-password>")
        conn.connect()
        for ev in conn.fetch_unseen(limit=20, min_uid=conn.current_max_uid() + 1):
            process(ev)
            conn.mark_seen(ev["uid"])
        conn.close()

    Usage (tests — mock injected):
        conn = ImapConnection(..., mock=imap_mock)
        # No TCP; fetch_unseen() returns mock.inbound_events directly.
    """

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        mailbox: str = "INBOX",
        mock: Any = None,
    ) -> None:
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.mailbox = mailbox
        self.mock = mock
        self._conn: imaplib.IMAP4_SSL | None = None
        self._idle_active = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Open SSL connection, LOGIN, SELECT mailbox."""
        if self.mock is not None:
            return  # mock mode — no real TCP
        if certifi is not None:
            ctx = ssl.create_default_context(cafile=certifi.where())
        else:
            ctx = ssl.create_default_context()
        self._conn = imaplib.IMAP4_SSL(self.host, self.port, ssl_context=ctx)
        self._conn.login(self.user, self.password)
        self._conn.select(self.mailbox)
        log.info("[IMAP ] Connected to %s:%s", self.host, self.port)
        log.info("[IMAP ] Watching %s", self.mailbox)

    def current_max_uid(self) -> int:
        """Highest UID currently in the mailbox (0 if empty).

        Used by callers that want a high-water mark at startup so they can
        ignore a pre-existing backlog instead of treating every unread
        message in the mailbox as work to do.
        """
        if self.mock is not None or self._conn is None:
            return 0
        _, data = self._conn.uid("SEARCH", None, "ALL")
        uids = data[0].split() if data and data[0] else []
        return int(uids[-1]) if uids else 0

    def fetch_unseen(
        self,
        *,
        limit: int | None = None,
        min_uid: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return unseen messages as a list of {"uid": int, "raw": bytes}.

        In mock mode: returns mock.inbound_events as-is.
        In live mode: UID SEARCH UNSEEN -> UID FETCH BODY.PEEK[] for each UID.

        The fetch uses BODY.PEEK[] rather than RFC822 deliberately: a plain
        RFC822 fetch implicitly sets \\Seen on the server, which means merely
        looking at a message marks it read even if we go on to drop it.
        mark_seen() is the only thing that should set that flag.

        *min_uid* restricts the search to UIDs >= min_uid, so a caller holding
        a startup high-water mark never walks an existing backlog. *limit*
        caps how many messages one call will fetch (oldest first); the rest
        are picked up by later polls.
        """
        if self.mock is not None:
            return list(self.mock.inbound_events)

        assert self._conn is not None, "call connect() first"

        # A long-lived IMAP session keeps serving a stale view of the mailbox:
        # the server only flushes pending untagged EXISTS responses when the
        # client issues a command, so a session that was SELECTed before a
        # message arrived can SEARCH forever without ever seeing it. NOOP is
        # that command. Without this a polling bridge looks alive but silently
        # never notices new mail — it only "works" right after a reconnect.
        self._conn.noop()

        if min_uid is not None:
            _, data = self._conn.uid("SEARCH", None, "UID", f"{min_uid}:*", "UNSEEN")
        else:
            _, data = self._conn.uid("SEARCH", None, "UNSEEN")

        uids = sorted(int(u) for u in (data[0].split() if data and data[0] else []))
        # IMAP's "n:*" range always returns the final message even when its UID
        # is below n, so the floor has to be re-applied here.
        if min_uid is not None:
            uids = [u for u in uids if u >= min_uid]
        if limit is not None:
            uids = uids[:limit]

        messages: list[dict[str, Any]] = []
        for uid in uids:
            _, msg_data = self._conn.uid("FETCH", str(uid), "(BODY.PEEK[])")
            for part in msg_data:
                if isinstance(part, tuple):
                    messages.append({"uid": uid, "raw": part[1]})
        return messages

    def mark_seen(self, uid: int) -> None:
        """Set \\Seen flag on the server for *uid*."""
        if self.mock is not None or self._conn is None:
            return
        self._conn.uid("STORE", str(uid), "+FLAGS", "\\Seen")

    def idle_start(self) -> None:
        """Send IDLE command — server will push EXISTS/RECENT notifications."""
        if self.mock is not None or self._conn is None:
            return
        try:
            self._conn.send(b"A001 IDLE\r\n")
            self._idle_active = True
            log.debug("[IMAP ] IDLE started")
        except Exception as exc:
            log.warning("[IMAP ] IDLE start failed: %s", exc)

    def idle_stop(self) -> None:
        """Send DONE to exit IDLE mode before issuing the next command."""
        if self.mock is not None or self._conn is None:
            return
        if self._idle_active:
            try:
                self._conn.send(b"DONE\r\n")
                log.debug("[IMAP ] IDLE stopped")
            except Exception:
                pass
            self._idle_active = False

    def reconnect(self) -> None:
        """Close the current session and reconnect with exponential backoff.

        Attempts the *_BACKOFF* sequence (1 → 2 → 4 → … → 60 s).
        Logs a final error if all attempts fail.
        """
        self.close()
        for delay in _BACKOFF:
            log.warning("[IMAP ] Reconnecting in %ds…", delay)
            time.sleep(delay)
            try:
                self.connect()
                log.info("[IMAP ] Reconnected successfully")
                return
            except Exception as exc:
                log.warning("[IMAP ] Reconnect attempt failed: %s", exc)
        log.error("[IMAP ] All reconnect attempts exhausted — giving up")

    def close(self) -> None:
        """Gracefully LOGOUT and close the TCP connection."""
        if self.mock is not None or self._conn is None:
            return
        try:
            self._idle_active = False
            self._conn.logout()
        except Exception:
            pass
        self._conn = None
        log.info("[IMAP ] Connection closed")
