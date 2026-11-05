"""DSPy text LM with a durable request ledger, cache and pre-dispatch dollar limits."""

import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import dspy
from openai import OpenAI
from dspy.clients.lm import _convert_chat_request_to_responses_request

# Standard-tier USD per million tokens: input, cached input, output.
# Source: installed LiteLLM model_prices_and_context_window_backup.json.
RATES = {"gpt-5.6-luna": (0.2, 0.02, 1.2), "gpt-5.6-sol": (4, 0.4, 20)}
LIMIT = 18.5  # Leave an additional $1.50 below the user's $20 ceiling.


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS calls (
                    id INTEGER PRIMARY KEY, stage TEXT, model TEXT, key TEXT,
                    state TEXT, usd REAL, input INTEGER, cached INTEGER, output INTEGER,
                    reply TEXT, request_id TEXT);
                CREATE INDEX IF NOT EXISTS response_key ON calls(key,state);
            """)
        self.local = threading.local()

    def connect(self):
        return sqlite3.connect(self.path, timeout=60, isolation_level=None)

    @property
    def db(self):
        if not hasattr(self.local, "db"):
            self.local.db = self.connect()
        return self.local.db

    def reserve(self, stage, model, key, maximum, cap):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            hit = self.db.execute(
                "SELECT reply FROM calls WHERE key=? AND state='ok' LIMIT 1", (key,)
            ).fetchone()
            if hit:
                self.db.commit()
                return None, hit[0]
            spent, failed = self.db.execute(
                "SELECT COALESCE(SUM(usd),0),COUNT(CASE WHEN state='unknown' THEN 1 END) FROM calls"
            ).fetchone()
            if spent + maximum > min(LIMIT, cap) or failed >= 8:
                raise RuntimeError(
                    f"Dispatch stopped at ${spent:.4f} charged/reserved, {failed} unknown requests"
                )
            cursor = self.db.execute(
                "INSERT INTO calls(stage,model,key,state,usd) VALUES(?,?,?,'pending',?)",
                (stage, model, key, maximum),
            )
            self.db.commit()
            return cursor.lastrowid, None
        except BaseException:
            self.db.rollback()
            raise


class MeteredLM(dspy.LM):
    """Use DSPy's normal message conversion, with the SDK as the single dispatch point."""

    def __init__(self, model, effort, stage, ledger, cap):
        super().__init__(
            "openai/" + model, model_type="responses", cache=False, num_retries=0
        )
        self.engine, self.effort, self.stage = model, effort, stage
        self.ledger, self.cap = ledger, cap
        self.client = OpenAI(
            base_url="https://api.openai.com/v1", max_retries=0, timeout=90
        )

    def __call__(self, prompt=None, messages=None, **kwargs):
        limit = (
            3072
            if self.engine.endswith("sol")
            else (768 if self.effort == "low" else 128)
        )
        request = _convert_chat_request_to_responses_request(
            dict(
                model=self.engine,
                messages=messages or [{"role": "user", "content": prompt}],
                **kwargs,
            )
        )
        request.update(
            model=self.engine,
            max_output_tokens=limit,
            reasoning={"effort": self.effort},
            store=False,
            service_tier="default",
        )
        if self.effort == "none":
            request["temperature"] = 0
        wire = json.dumps(request, ensure_ascii=False, sort_keys=True).encode()
        if len(wire) > 200000 or request.get("tools"):
            raise ValueError("Request beyond the metered text-only configuration")
        i, c, o = RATES[self.engine]
        # UTF-8 byte length bounds text tokens. Include framing slack and a price margin.
        maximum = 1.2 * ((len(wire) + 1024) * i + limit * o) / 1e6
        key = hashlib.sha256(wire).hexdigest()
        rid, hit = self.ledger.reserve(self.stage, self.engine, key, maximum, self.cap)
        if rid is None:
            return [hit]
        try:
            resp = self.client.responses.create(**request)
            usage = resp.usage
            cached = getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
            cost = (
                (usage.input_tokens - cached) * i + cached * c + usage.output_tokens * o
            ) / 1e6
            reply = resp.output_text.strip()
            state = "ok" if reply and resp.status == "completed" else "incomplete"
            self.ledger.db.execute(
                "UPDATE calls SET state=?,usd=?,input=?,cached=?,output=?,reply=?,request_id=? WHERE id=?",
                (
                    state,
                    cost,
                    usage.input_tokens,
                    cached,
                    usage.output_tokens,
                    reply,
                    resp.id,
                    rid,
                ),
            )
        except BaseException:
            self.ledger.db.execute(
                "UPDATE calls SET state='unknown' WHERE id=? AND state='pending'",
                (rid,),
            )
            raise
        if state != "ok":
            raise RuntimeError("Provider returned incomplete text")
        return [reply]
