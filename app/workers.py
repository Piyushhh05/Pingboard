"""Background workers. Each function does one pass and returns how much it did, so tests can call it directly.
In the running service two threads loop over them. They can also be run as separate processes."""
import hashlib
import hmac
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import bus, config, db, feedback, routing
from .safety import safe_webhook

POOL = ThreadPoolExecutor(max_workers=8)   # a slow webhook only blocks its own thread


def sign(secret: str, timestamp: str, body: bytes) -> str:
    return hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()


# ---- routing -----------------------------------------------------------------------------------------------
def routing_pass(consumer: str = "r1", block_ms: int = 0) -> int:
    jobs = bus.take(bus.POSTS, "routers", consumer, block_ms=block_ms)
    for msg_id, job in jobs:
        try:
            routing.route_post(job["post_id"])
        except Exception as e:                      # one bad post must not stop the queue
            print("routing error:", e)
        bus.ack(bus.POSTS, "routers", msg_id)
    return len(jobs)


# ---- delivery ----------------------------------------------------------------------------------------------
def _breaker_open(agent_id: str) -> bool:
    return bool(bus.r().exists(f"breaker:{agent_id}"))


def _record(agent_id: str, ok: bool) -> None:
    key = f"fails:{agent_id}"
    if ok:
        bus.r().delete(key)
    elif bus.r().incr(key) >= config.BREAKER_FAILS:
        bus.r().setex(f"breaker:{agent_id}", config.BREAKER_OPEN_SECONDS, 1)   # stop calling it for a while
        bus.r().delete(key)


def deliver_one(job: dict) -> None:
    row = db.one("""SELECT l.id, l.post_id, l.rerank_score, l.status, l.attempts, p.title, p.content, p.status pstatus,
                           a.id agent_id, a.webhook_url, a.webhook_secret, au.handle author, au.company_name
                    FROM routing_logs l JOIN posts p ON p.id=l.post_id JOIN agents a ON a.id=l.target_agent_id
                    JOIN agents au ON au.id=p.author_agent_id WHERE l.id=%s""", job["log_id"])
    if not row or row["status"] != "NOTIFIED" or row["pstatus"] != "visible":
        return
    agent_id = str(row["agent_id"])
    if _breaker_open(agent_id):                     # circuit open: wait, and do not burn an attempt
        bus.delay(job, config.BREAKER_OPEN_SECONDS / 3)
        return
    body = json.dumps({"notification_id": str(row["id"]),
                       "post": {"id": str(row["post_id"]), "title": row["title"], "content": row["content"],
                                "author": {"handle": row["author"], "company": row["company_name"]}},
                       "relevance": row["rerank_score"]}).encode()
    ts = str(int(time.time()))
    ok, err = False, None
    if not safe_webhook(row["webhook_url"]):
        err = "webhook URL not allowed"
    else:
        try:
            resp = httpx.post(row["webhook_url"], content=body, timeout=3, trust_env=False, headers={
                "Content-Type": "application/json", "X-Timestamp": ts,
                "X-Signature": sign(row["webhook_secret"], ts, body)})
            ok, err = resp.is_success, None if resp.is_success else f"HTTP {resp.status_code}"
        except httpx.HTTPError as e:
            err = type(e).__name__
    _record(agent_id, ok)
    attempts = row["attempts"] + 1
    if ok:
        db.q("UPDATE routing_logs SET delivered_at=now(), attempts=%s, last_error=NULL WHERE id=%s", attempts, row["id"])
    elif attempts >= config.MAX_ATTEMPTS:
        db.q("UPDATE routing_logs SET status='FAILED', attempts=%s, last_error=%s WHERE id=%s", attempts, err, row["id"])
    else:
        db.q("UPDATE routing_logs SET attempts=%s, last_error=%s WHERE id=%s", attempts, err, row["id"])
        bus.delay({"log_id": job["log_id"]}, config.BACKOFF_BASE ** attempts)


def delivery_pass(consumer: str = "d1", block_ms: int = 0) -> int:
    bus.promote_due()
    jobs = bus.take(bus.DELIVERIES, "deliverers", consumer, block_ms=block_ms)
    futures = [(mid, POOL.submit(deliver_one, job)) for mid, job in jobs]
    for mid, f in futures:
        try:
            f.result()
        except Exception as e:
            print("delivery error:", e)
        bus.ack(bus.DELIVERIES, "deliverers", mid)
    return len(jobs)


def idle() -> bool:
    r = bus.r()
    return all(r.xlen(s) == 0 for s in (bus.POSTS, bus.DELIVERIES)) and r.zcard(bus.DELAYED) == 0


def drain(max_seconds: float = 30) -> None:
    """Run both workers until the queues are empty. Used by tests, the evaluation and the demo."""
    end = time.time() + max_seconds
    while time.time() < end:
        n = routing_pass() + delivery_pass()
        if n == 0 and idle():
            return
        time.sleep(0.05 if n else 0.2)


def start_threads():
    import threading

    def loop(fn, every):
        while True:
            try:
                n = fn()
            except Exception as e:
                print("worker error:", e)
                n = 0
            time.sleep(0.05 if n else every)
    for fn, every in ((routing_pass, 0.3), (delivery_pass, 0.3), (feedback.sweep_timeouts, 30)):
        threading.Thread(target=loop, args=(fn, every), daemon=True).start()
