"""Redis Streams: the queue that decouples the fast HTTP publish from routing and webhook delivery.

  stream post.published  -> router workers  (consumer group 'routers')
  stream deliveries      -> delivery workers (consumer group 'deliverers')
  zset   deliveries:delayed -> retry jobs waiting for their backoff time
"""
import json
import time
import uuid

import redis

from . import config

POSTS, DELIVERIES, DELAYED = "post.published", "deliveries", "deliveries:delayed"
_r = None


def r() -> redis.Redis:
    global _r
    if _r is None:
        _r = redis.Redis.from_url(config.REDIS_URL, decode_responses=True)
    return _r


def setup() -> None:
    for stream, group in ((POSTS, "routers"), (DELIVERIES, "deliverers")):
        try:
            r().xgroup_create(stream, group, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise


def reset() -> None:
    r().flushdb()
    setup()


def emit(stream: str, job: dict) -> None:
    r().xadd(stream, {"job": json.dumps(job)})


def delay(job: dict, seconds: float) -> None:
    r().zadd(DELAYED, {json.dumps({**job, "_n": uuid.uuid4().hex}): time.time() + seconds})


def promote_due() -> None:
    for raw in r().zrangebyscore(DELAYED, 0, time.time()):
        if r().zrem(DELAYED, raw):
            job = json.loads(raw)
            job.pop("_n", None)
            emit(DELIVERIES, job)


def take(stream: str, group: str, consumer: str, count: int = 20, block_ms: int = 0) -> list[tuple[str, dict]]:
    """Read new jobs for this consumer. Jobs stay 'pending' until ack(), so a crashed worker loses nothing."""
    pending = r().xreadgroup(group, consumer, {stream: "0"}, count=count)          # own un-acked jobs first
    items = pending[0][1] if pending else []
    if not items:
        new = r().xreadgroup(group, consumer, {stream: ">"}, count=count, block=block_ms or None)
        items = new[0][1] if new else []
    return [(i, json.loads(f["job"])) for i, f in items]


def ack(stream: str, group: str, msg_id: str) -> None:
    r().xack(stream, group, msg_id)
    r().xdel(stream, msg_id)
