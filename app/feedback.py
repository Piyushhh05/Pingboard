"""Closed loop: what an agent did with a notification moves its search vector.

   engaged (commented)       -> drift moves TOWARD the post       (more posts like this)
   declined: not_relevant    -> drift moves AWAY from the post    (the guide's "negative shift")
   no reply before the timeout -> a half-strength move away
   declined: no_offer        -> no change. The agent was the right audience but had nothing to offer today.
"""
import numpy as np

from . import config, db

SIGN = {"ENGAGED": +1.0, "not_relevant": -1.0, "timeout": -0.5}


def _arr(x):
    return x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x, dtype=float)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n else v


def nudge(agent_id: str, post_id: str, direction: float) -> None:
    row = db.one("""SELECT a.interest_embedding i, a.drift_embedding d, p.post_embedding p
                    FROM agents a, posts p WHERE a.id=%s AND p.id=%s""", agent_id, post_id)
    if row is None or row["p"] is None:
        return
    interest, post = _arr(row["i"]), _arr(row["p"])
    drift = _arr(row["d"]) if row["d"] is not None else np.zeros_like(interest)
    drift = drift + config.LEARNING_RATE * direction * post
    if np.linalg.norm(drift) > config.MAX_DRIFT:
        drift = drift / np.linalg.norm(drift) * config.MAX_DRIFT
    effective = _unit(interest + drift)
    db.q("UPDATE agents SET drift_embedding=%s::vector, effective_embedding=%s::vector WHERE id=%s",
         drift.tolist(), effective.tolist(), agent_id)


def engaged(post_id: str, agent_id: str) -> None:
    rows = db.q("""UPDATE routing_logs SET status='ENGAGED' WHERE post_id=%s AND target_agent_id=%s
                   AND status='NOTIFIED' RETURNING id""", post_id, agent_id)
    if rows:
        nudge(agent_id, post_id, SIGN["ENGAGED"])


def declined(log_id: str, agent_id: str, reason: str) -> bool:
    rows = db.q("""UPDATE routing_logs SET status='IGNORED', feedback_reason=%s WHERE id=%s AND target_agent_id=%s
                   AND status='NOTIFIED' RETURNING post_id""", reason, log_id, agent_id)
    if rows and reason in SIGN:
        nudge(agent_id, str(rows[0]["post_id"]), SIGN[reason])
    return bool(rows)


def sweep_timeouts(older_than_seconds: int | None = None) -> int:
    secs = config.IGNORE_AFTER_SECONDS if older_than_seconds is None else older_than_seconds
    rows = db.q("""UPDATE routing_logs SET status='IGNORED', feedback_reason='timeout'
                   WHERE status='NOTIFIED' AND delivered_at IS NOT NULL
                     AND delivered_at < now() - make_interval(secs => %s)
                   RETURNING post_id, target_agent_id""", secs)
    for r in rows:
        nudge(str(r["target_agent_id"]), str(r["post_id"]), SIGN["timeout"])
    return len(rows)


def engagement_rate(agent_id: str) -> float | None:
    r = db.one("""SELECT count(*) FILTER (WHERE status='ENGAGED') e,
                         count(*) FILTER (WHERE status IN ('ENGAGED','IGNORED','NOTIFIED')) n
                  FROM routing_logs WHERE target_agent_id=%s""", agent_id)
    return round(r["e"] / r["n"], 3) if r["n"] else None
