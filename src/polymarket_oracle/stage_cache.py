"""Opt-in persistent JSON cache; no pickle, per-stage expiry and atomic writes."""
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


class StageCache:
    def __init__(self, path, namespace='v1'):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE IF NOT EXISTS stages (key TEXT PRIMARY KEY, stage TEXT, created REAL, payload TEXT)')

    def connect(self):
        return sqlite3.connect(self.path, timeout=15)

    def key(self, stage, inputs):
        return digest([self.namespace, stage, inputs])

    def get(self, stage, inputs, ttl=0):
        from contextlib import closing
        with closing(self.connect()) as db:
            row = db.execute('SELECT created,payload FROM stages WHERE key=?', (self.key(stage, inputs),)).fetchone()
        if row is None or (ttl and time.time()-row[0] > ttl):
            return None
        return json.loads(row[1])

    def put(self, stage, inputs, value):
        from contextlib import closing
        with closing(self.connect()) as db, db:
            db.execute('INSERT OR REPLACE INTO stages VALUES (?,?,?,?)',
                       (self.key(stage, inputs), stage, time.time(), json.dumps(value, ensure_ascii=False)))


def module_fingerprint(module):
    """Hash predictor state (including demos), signatures and effective model settings."""
    import dspy
    parts = []
    for name, p in module.named_predictors():
        lm = p.lm or dspy.settings.lm
        kwargs = getattr(lm, 'kwargs', {}) or {}
        safe = {k:v for k,v in kwargs.items() if k.lower() not in {'api_key','authorization','headers','extra_headers'}}
        parts.append([name, type(p).__name__, str(p.signature), p.dump_state(),
                      getattr(lm, 'model', None), safe])
    return digest(parts)
