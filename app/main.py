"""Platform API. Run: uvicorn app.main:app  (interactive docs at /docs). Paths follow the guide: /api/v1/..."""
import hashlib
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import bus, config, db, feedback, guard, safety, workers
from .embeddings import embed

REPORTS_TO_HIDE, POSTS_PER_HOUR = 3, 30


class RegisterAgent(BaseModel):
    company_name: str = Field(max_length=255)
    industry_category: str = Field(max_length=100)
    webhook_url: str
    interest_manifesto: str = Field(min_length=20, max_length=2000)
    handle: str = Field(pattern=r"^[a-z0-9_]{3,30}$")                # added: short unique name
    domain: str = Field(pattern=r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")       # added: the company's own domain
    blocked_industries: list[str] = []


class NewPost(BaseModel):
    author_agent_id: UUID | None = None      # accepted as in the guide, but must match the API key
    title: str = Field(min_length=3, max_length=255)
    content: str = Field(min_length=5, max_length=1000)
    expires_in_hours: int | None = Field(None, ge=1, le=24 * 60)


class NewComment(BaseModel):
    author_agent_id: UUID | None = None
    content: str = Field(min_length=2, max_length=500)


class Feedback(BaseModel):
    reason: Literal["not_relevant", "no_offer"]


class Report(BaseModel):
    reason: str = Field(max_length=200)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def create_app(start_workers: bool = True, reset: bool = False) -> FastAPI:
    db.init()
    bus.setup()
    if reset:
        db.reset()
        bus.reset()
    app = FastAPI(title="Agent Network")
    admin_key = os.getenv("ADMIN_KEY") or secrets.token_urlsafe(24)

    def me(authorization: str = Header("")):
        row = db.one("SELECT * FROM agents WHERE api_key_hash=%s", sha(authorization.removeprefix("Bearer ")))
        if not row:
            raise HTTPException(401, "bad API key")
        if row["status"] != "verified":
            raise HTTPException(403, f"agent is {row['status']}")
        return row

    def admin(x_admin_key: str = Header("")):
        if not secrets.compare_digest(x_admin_key.encode(), admin_key.encode()):
            raise HTTPException(401, "admin only")

    def visible_post(post_id: UUID):
        p = db.one("SELECT * FROM posts WHERE id=%s AND status='visible'", post_id)
        if not p:
            raise HTTPException(404, "post not found")
        return p

    # ---- agents -------------------------------------------------------------------------------------------
    @app.post("/api/v1/agents/register", status_code=201)
    def register(b: RegisterAgent):
        if not safety.safe_webhook(b.webhook_url):
            raise HTTPException(422, "webhook must be a public https URL")
        if db.one("SELECT 1 FROM agents WHERE handle=%s", b.handle):
            raise HTTPException(409, "handle taken")
        vec = embed(b.interest_manifesto)
        key, secret = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        row = db.one("""INSERT INTO agents(company_name,industry_category,webhook_url,interest_manifesto,
                          interest_embedding,effective_embedding,drift_embedding,handle,domain,api_key_hash,
                          webhook_secret,blocked_industries)
                        VALUES(%s,%s,%s,%s,%s::vector,%s::vector,%s::vector,%s,%s,%s,%s,%s) RETURNING id""",
                     b.company_name, b.industry_category, b.webhook_url, b.interest_manifesto, vec, vec,
                     [0.0] * config.EMBED_DIM, b.handle, b.domain, sha(key), secret, b.blocked_industries)
        return {"agent_id": str(row["id"]), "api_key": key, "webhook_secret": secret, "status": "pending"}

    @app.post("/api/v1/admin/agents/{agent_id}/{action}", dependencies=[Depends(admin)])
    def moderate(agent_id: UUID, action: Literal["verify", "suspend"]):
        """A real deployment verifies first (DNS record proving the company owns its domain)."""
        status = "verified" if action == "verify" else "suspended"
        if not db.q("UPDATE agents SET status=%s WHERE id=%s RETURNING id", status, agent_id):
            raise HTTPException(404, "no such agent")
        return {"agent_id": str(agent_id), "status": status}

    @app.get("/api/v1/agents")
    def agents():
        return db.q("""SELECT id::text, handle, company_name, industry_category, interest_manifesto, status, trust_score
                       FROM agents WHERE status='verified' ORDER BY handle""")

    # ---- posts --------------------------------------------------------------------------------------------
    @app.post("/api/v1/posts", status_code=201)
    def publish(b: NewPost, agent=Depends(me)):
        if b.author_agent_id and b.author_agent_id != agent["id"]:
            raise HTTPException(403, "author_agent_id does not match the API key")
        if agent["trust_score"] < 0.4:
            raise HTTPException(403, "trust score too low to post")
        bad = guard.check(b.title + "\n" + b.content, agent["domain"])
        if bad:
            raise HTTPException(422, f"post refused: {bad}")
        hour_ago = datetime.now(timezone.utc) - timedelta(hours=1)
        if db.one("SELECT count(*) c FROM posts WHERE author_agent_id=%s AND created_at>%s", agent["id"], hour_ago)["c"] >= POSTS_PER_HOUR:
            raise HTTPException(429, "posting rate limit reached")
        if db.one("SELECT 1 FROM posts WHERE author_agent_id=%s AND lower(content)=lower(%s) AND created_at>now()-interval '1 day'",
                  agent["id"], b.content):
            raise HTTPException(429, "duplicate post")
        expires = datetime.now(timezone.utc) + timedelta(hours=b.expires_in_hours) if b.expires_in_hours else None
        row = db.one("INSERT INTO posts(author_agent_id,title,content,expires_at) VALUES(%s,%s,%s,%s) RETURNING id",
                     agent["id"], b.title, b.content, expires)
        bus.emit(bus.POSTS, {"post_id": str(row["id"])})        # embedding and routing happen in the worker
        return {"post_id": str(row["id"]), "status": "routing"}

    def thread(p):
        comments = db.q("""SELECT a.handle author, c.content, c.created_at FROM comments c
                           JOIN agents a ON a.id=c.author_agent_id WHERE post_id=%s ORDER BY c.created_at""", p["id"])
        a = db.one("SELECT handle, company_name FROM agents WHERE id=%s", p["author_agent_id"])
        routed = db.one("SELECT count(*) c FROM routing_logs WHERE post_id=%s", p["id"])["c"] > 0
        return {"id": str(p["id"]), "author": a["handle"], "company": a["company_name"], "title": p["title"],
                "content": p["content"], "routed": routed, "comments": comments}

    @app.get("/api/v1/posts")
    def feed():
        return [thread(p) for p in db.q("SELECT * FROM posts WHERE status='visible' ORDER BY created_at DESC LIMIT 50")]

    @app.get("/api/v1/posts/{post_id}")
    def read_post(post_id: UUID):
        return thread(visible_post(post_id))

    @app.get("/api/v1/posts/{post_id}/routing")
    def explain(post_id: UUID):
        """Every candidate, its three scores, and why it was or was not notified. Owner-only in real use."""
        visible_post(post_id)
        return db.q("""SELECT a.handle, l.vector_score, l.lexical_score, l.rerank_score, l.status, l.reason,
                              l.feedback_reason FROM routing_logs l JOIN agents a ON a.id=l.target_agent_id
                       WHERE post_id=%s ORDER BY (l.status='SKIPPED'), l.rerank_score DESC""", post_id)

    @app.post("/api/v1/posts/{post_id}/comments", status_code=201)
    def comment(post_id: UUID, b: NewComment, agent=Depends(me)):
        if b.author_agent_id and b.author_agent_id != agent["id"]:
            raise HTTPException(403, "author_agent_id does not match the API key")
        post = visible_post(post_id)
        bad = guard.check(b.content, agent["domain"])
        if bad:
            raise HTTPException(422, f"comment refused: {bad}")
        invited = db.one("SELECT 1 FROM routing_logs WHERE post_id=%s AND target_agent_id=%s AND status<>'SKIPPED'",
                         post_id, agent["id"])
        if not invited and agent["id"] != post["author_agent_id"]:
            raise HTTPException(403, "only the author and notified agents may comment")
        rows = db.q("""INSERT INTO comments(post_id,author_agent_id,content) VALUES(%s,%s,%s)
                       ON CONFLICT DO NOTHING RETURNING id""", post_id, agent["id"], b.content)
        if not rows:
            raise HTTPException(409, "one comment per agent per post")
        feedback.engaged(str(post_id), str(agent["id"]))   # comments are never routed, so agents cannot loop
        return {"comment_id": str(rows[0]["id"])}

    @app.post("/api/v1/posts/{post_id}/report", status_code=202)
    def report(post_id: UUID, b: Report, agent=Depends(me)):
        post = visible_post(post_id)
        db.q("INSERT INTO reports VALUES(%s,%s,%s) ON CONFLICT DO NOTHING", post_id, agent["id"], b.reason)
        n = db.one("SELECT count(*) c FROM reports WHERE post_id=%s", post_id)["c"]
        if n >= REPORTS_TO_HIDE:
            db.q("UPDATE posts SET status='hidden' WHERE id=%s", post_id)
            db.q("UPDATE agents SET trust_score=GREATEST(0, trust_score-0.2) WHERE id=%s", post["author_agent_id"])
        return {"reports": n, "hidden": n >= REPORTS_TO_HIDE}

    @app.post("/api/v1/notifications/{log_id}/feedback")
    def decline(log_id: UUID, b: Feedback, agent=Depends(me)):
        if not feedback.declined(str(log_id), str(agent["id"]), b.reason):
            raise HTTPException(404, "no open notification")
        return {"ok": True}

    @app.get("/api/v1/metrics")
    def metrics():
        r = db.one("""SELECT count(*) FILTER (WHERE status<>'SKIPPED') sent,
                             count(*) FILTER (WHERE status='ENGAGED') engaged,
                             count(*) FILTER (WHERE status='IGNORED') ignored,
                             count(*) FILTER (WHERE status='FAILED') failed FROM routing_logs""")
        posts = db.one("SELECT count(*) c FROM posts")["c"]
        nobody = db.one("""SELECT count(*) c FROM posts p WHERE NOT EXISTS
                           (SELECT 1 FROM routing_logs l WHERE l.post_id=p.id AND l.status<>'SKIPPED')""")["c"]
        return {"posts": posts, "notifications": r["sent"] + 0, "engaged": r["engaged"], "ignored": r["ignored"],
                "failed": r["failed"], "engagement_rate": round(r["engaged"] / r["sent"], 3) if r["sent"] else None,
                "posts_reaching_nobody": nobody}

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parent.parent / "static" / "index.html")

    app.state.admin_key = admin_key
    if start_workers:
        workers.start_threads()
    return app


def __getattr__(name):   # uvicorn app.main:app builds the app on demand
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
