"""SQLite persistence for caller details and test-drive requests.

Plain SQL on purpose: the two tables map one-to-one onto Postgres, so moving to Supabase later
means swapping this class, not the tools that call it.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
from typing import Any
import uuid

from backend.database.models import CustomerRecord, TestDriveRequest

_SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    session_id        TEXT PRIMARY KEY,
    customer_name     TEXT,
    customer_phone    TEXT,
    phone_confirmed   INTEGER NOT NULL DEFAULT 0,
    customer_location TEXT,
    interested_model  TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS test_drive_requests (
    request_id     TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL,
    customer_name  TEXT NOT NULL,
    customer_phone TEXT NOT NULL,
    model_name     TEXT NOT NULL,
    variant_name   TEXT,
    preferred_date TEXT NOT NULL,
    preferred_time TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'pending_callback',
    created_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    speaker     TEXT NOT NULL,              -- 'customer' or 'agent'
    text        TEXT NOT NULL,
    interrupted INTEGER NOT NULL DEFAULT 0, -- agent line cut short by the customer
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversation_session ON conversation_messages (session_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteCustomerStore:
    """Thread-safe SQLite store; pass ':memory:' for tests."""

    def __init__(self, db_path: Path | str) -> None:
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def upsert_customer(
        self,
        session_id: str,
        customer_name: str | None = None,
        customer_phone: str | None = None,
        phone_confirmed: bool | None = None,
        customer_location: str | None = None,
        interested_model: str | None = None,
    ) -> CustomerRecord:
        """Create or update the caller's record; fields passed as None keep their stored value."""
        now = _now()
        with self._lock, self._conn:
            old = self._conn.execute(
                "SELECT customer_phone, phone_confirmed FROM customers WHERE session_id = ?", (session_id,)
            ).fetchone()
            if phone_confirmed is None:
                # A changed number is unconfirmed until the customer confirms the new one.
                changed = customer_phone is not None and (old is None or old["customer_phone"] != customer_phone)
                confirmed = 0 if (changed or old is None) else old["phone_confirmed"]
            else:
                confirmed = int(phone_confirmed)
            self._conn.execute(
                """
                INSERT INTO customers (session_id, customer_name, customer_phone, phone_confirmed,
                                       customer_location, interested_model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    customer_name     = COALESCE(excluded.customer_name, customers.customer_name),
                    customer_phone    = COALESCE(excluded.customer_phone, customers.customer_phone),
                    phone_confirmed   = excluded.phone_confirmed,
                    customer_location = COALESCE(excluded.customer_location, customers.customer_location),
                    interested_model  = COALESCE(excluded.interested_model, customers.interested_model),
                    updated_at        = excluded.updated_at
                """,
                (session_id, customer_name, customer_phone, confirmed, customer_location, interested_model, now, now),
            )
        record = self.get_customer(session_id)
        assert record is not None
        return record

    def get_customer(self, session_id: str) -> CustomerRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM customers WHERE session_id = ?", (session_id,)).fetchone()
        return CustomerRecord(**dict(row)) if row else None

    def list_customers(self) -> list[CustomerRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM customers ORDER BY created_at").fetchall()
        return [CustomerRecord(**dict(r)) for r in rows]

    def add_test_drive_request(
        self,
        session_id: str,
        customer_name: str,
        customer_phone: str,
        model_name: str,
        preferred_date: str,
        preferred_time: str,
        variant_name: str | None = None,
    ) -> TestDriveRequest:
        request = TestDriveRequest(
            request_id=f"TD-{uuid.uuid4().hex[:8].upper()}",
            session_id=session_id,
            customer_name=customer_name,
            customer_phone=customer_phone,
            model_name=model_name,
            variant_name=variant_name,
            preferred_date=preferred_date,
            preferred_time=preferred_time,
            created_at=datetime.now(timezone.utc),
        )
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO test_drive_requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (request.request_id, session_id, customer_name, customer_phone, model_name, variant_name,
                 preferred_date, preferred_time, request.status, request.created_at.isoformat()),
            )
        return request

    def change_test_drive_request(
        self, request: TestDriveRequest, model_name: str, preferred_date: str, preferred_time: str, variant_name: str | None
    ) -> TestDriveRequest:
        """The customer changed their mind: the same request, with the new car, date or time."""
        changed = request.model_copy(update={
            "model_name": model_name, "variant_name": variant_name, "preferred_date": preferred_date,
            "preferred_time": preferred_time,
        })
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE test_drive_requests SET model_name = ?, variant_name = ?, preferred_date = ?, preferred_time = ? "
                "WHERE request_id = ?",
                (model_name, variant_name, preferred_date, preferred_time, request.request_id),
            )
        return changed

    def list_test_drive_requests(self) -> list[TestDriveRequest]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM test_drive_requests ORDER BY created_at").fetchall()
        return [TestDriveRequest(**dict(r)) for r in rows]

    def add_message(self, session_id: str, speaker: str, text: str, interrupted: bool = False) -> int | None:
        """Append one spoken line ('customer' or 'agent') to the call transcript; returns its row id."""
        clean = text.strip()
        if not clean:
            return None
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO conversation_messages (session_id, speaker, text, interrupted, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, speaker, clean, int(interrupted), _now()),
            )
        return cursor.lastrowid

    def record_turn(
        self, session_id: str, customer_text: str, agent_text: str, interrupted: bool = False
    ) -> tuple[int | None, int | None]:
        """Save one exchange: what the customer said and what the agent actually said back."""
        customer_row = self.add_message(session_id, "customer", customer_text)
        return customer_row, self.add_message(session_id, "agent", agent_text, interrupted=interrupted)

    def amend_turn(self, rows: tuple[int | None, int | None], heard: str | None) -> None:
        """Correct a saved exchange the customer interrupted: keep what they heard, or remove it if nothing.

        A removed exchange is saved again with the rest of what the customer was saying.
        """
        customer_row, agent_row = rows
        with self._lock, self._conn:
            if heard:
                self._conn.execute(
                    "UPDATE conversation_messages SET text = ?, interrupted = 1 WHERE id = ?", (heard, agent_row)
                )
            else:
                self._conn.execute(
                    "DELETE FROM conversation_messages WHERE id IN (?, ?)", (customer_row, agent_row)
                )

    def list_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT speaker, text, interrupted, created_at FROM conversation_messages "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [dict(r) | {"interrupted": bool(r["interrupted"])} for r in rows]

    def list_conversation_sessions(self) -> list[str]:
        """Session ids that have a transcript, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id FROM conversation_messages GROUP BY session_id ORDER BY MIN(id)"
            ).fetchall()
        return [r["session_id"] for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
