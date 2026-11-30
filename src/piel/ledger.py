import os
import time
import sqlite3
import hashlib
import base64
import threading
import jcs
from nacl.signing import SigningKey, VerifyKey
from nacl.exceptions import BadSignatureError


class AuditLedger:
    def __init__(self, db_path: str = "piel_ledger.db", key_path: str = "piel_ed25519.key"):
        self._write_lock = threading.Lock()
        self.db = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
        self.db.execute("PRAGMA journal_mode=WAL;")
        self.db.execute("PRAGMA synchronous=NORMAL;")
        self._init_db()
        self.signing_key = self._load_or_create_key(key_path)

    def _init_db(self):
        with self._write_lock:
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp REAL NOT NULL,
                source_model TEXT NOT NULL,
                prev_hash TEXT,
                state_json TEXT NOT NULL,
                state_hash TEXT NOT NULL,
                signature TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_checkpoints_session ON checkpoints(session_id, id);
            CREATE TABLE IF NOT EXISTS session_telemetry (
                session_id TEXT PRIMARY KEY,
                last_model TEXT,
                last_prompt_tokens INTEGER,
                last_completion_tokens INTEGER
            );
            """)
            self.db.commit()

    def _load_or_create_key(self, key_path: str) -> SigningKey:
        if os.path.exists(key_path):
            with open(key_path, "rb") as f:
                return SigningKey(f.read())
        key = SigningKey.generate()
        with open(key_path, "wb") as f:
            f.write(bytes(key))
        try:
            os.chmod(key_path, 0o600)
        except OSError:
            pass
        return key

    @property
    def public_key_b64(self) -> str:
        return base64.urlsafe_b64encode(bytes(self.signing_key.verify_key)).decode()

    def record_usage(self, session_id: str, model: str, prompt_tokens: int, completion_tokens: int):
        with self._write_lock:
            self.db.execute("""
                INSERT INTO session_telemetry (session_id, last_model, last_prompt_tokens, last_completion_tokens)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    last_model=excluded.last_model,
                    last_prompt_tokens=excluded.last_prompt_tokens,
                    last_completion_tokens=excluded.last_completion_tokens
            """, (session_id, model, prompt_tokens, completion_tokens))
            self.db.commit()

    def get_last_usage(self, session_id: str) -> tuple[int, int] | None:
        row = self.db.execute(
            "SELECT last_prompt_tokens, last_completion_tokens FROM session_telemetry WHERE session_id = ?",
            (session_id,)
        ).fetchone()
        return (row[0], row[1] or 0) if row and row[0] else None

    def sign_and_store(self, session_id: str, model: str, pinned: list[dict], compacted_state: str) -> dict:
        with self._write_lock:
            row = self.db.execute(
                "SELECT state_hash FROM checkpoints WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,)
            ).fetchone()
            prev_hash = row[0] if row else None

            payload = {
                "session_id": session_id,
                "timestamp": round(time.time(), 3),
                "source_model": model,
                "prev_hash": prev_hash,
                "pinned_constraints": pinned,
                "compacted_state": compacted_state,
            }
            canonical_bytes = jcs.canonicalize(payload)
            state_hash = hashlib.sha256(canonical_bytes).hexdigest()
            signature = base64.urlsafe_b64encode(self.signing_key.sign(canonical_bytes).signature).decode()

            self.db.execute(
                """INSERT INTO checkpoints
                   (session_id, timestamp, source_model, prev_hash, state_json, state_hash, signature)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (session_id, payload["timestamp"], model, prev_hash, canonical_bytes.decode(), state_hash, signature)
            )
            self.db.commit()
            return {"hash": state_hash, "sig": signature, "prev_hash": prev_hash}

    def export_session(self, session_id: str) -> dict:
        rows = self.db.execute(
            "SELECT id, timestamp, source_model, prev_hash, state_json, state_hash, signature FROM checkpoints WHERE session_id = ? ORDER BY id ASC",
            (session_id,)
        ).fetchall()
        return {
            "session_id": session_id,
            "public_key": self.public_key_b64,
            "checkpoints": [
                {
                    "id": r[0],
                    "timestamp": r[1],
                    "source_model": r[2],
                    "prev_hash": r[3],
                    "state_json": r[4],
                    "state_hash": r[5],
                    "signature": r[6],
                }
                for r in rows
            ],
        }

    @staticmethod
    def verify_receipt(receipt: dict) -> dict:
        verify_key = VerifyKey(base64.urlsafe_b64decode(receipt["public_key"]))
        expected_prev = None
        checkpoints = receipt.get("checkpoints", [])

        for cp in checkpoints:
            if cp["prev_hash"] != expected_prev:
                return {"valid": False, "broken_at_id": cp["id"], "reason": "Hash chain broken"}
            raw = cp["state_json"].encode("utf-8")
            if hashlib.sha256(raw).hexdigest() != cp["state_hash"]:
                return {"valid": False, "broken_at_id": cp["id"], "reason": "State payload tampered"}
            try:
                verify_key.verify(raw, base64.urlsafe_b64decode(cp["signature"]))
            except BadSignatureError:
                return {"valid": False, "broken_at_id": cp["id"], "reason": "Invalid Ed25519 signature"}
            expected_prev = cp["state_hash"]

        return {"valid": True, "verified_checkpoints": len(checkpoints)}