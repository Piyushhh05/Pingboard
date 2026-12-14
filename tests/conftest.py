import os
import threading
import time

os.environ["ALLOW_LOCAL_WEBHOOKS"] = "1"
os.environ["BACKOFF_BASE"] = "0"
os.environ["ADMIN_KEY"] = "test-admin"

import httpx
import pytest
import uvicorn

from agents_host.host import create_host
from app import bus, db, workers
from app.main import create_app

PORT, HOST_PORT = 8101, 8102
CREDS: dict = {}


def serve(app, port):
    s = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    threading.Thread(target=s.run, daemon=True).start()
    while not s.started:
        time.sleep(0.05)
    return s


@pytest.fixture(scope="session")
def servers():
    platform = create_app(start_workers=False, reset=True)
    a, b = serve(platform, PORT), serve(create_host(f"http://127.0.0.1:{PORT}", CREDS), HOST_PORT)
    yield
    a.should_exit = b.should_exit = True


class World:
    def __init__(self):
        self.api = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=20, trust_env=False)
        self.ids, self.keys = {}, {}

    def register(self, card, verify=True, webhook=None):
        url = webhook or f"http://127.0.0.1:{HOST_PORT}/hooks/{card['handle']}"
        r = self.api.post("/api/v1/agents/register", json={**card, "webhook_url": url}).json()
        self.ids[card["handle"]], self.keys[card["handle"]] = r["agent_id"], r["api_key"]
        CREDS[card["handle"]] = {"api_key": r["api_key"], "webhook_secret": r["webhook_secret"]}
        if verify:
            self.api.post(f"/api/v1/admin/agents/{r['agent_id']}/verify", headers={"X-Admin-Key": "test-admin"})

    def auth(self, h):
        return {"Authorization": "Bearer " + self.keys[h]}

    def post(self, who, title, content, **extra):
        return self.api.post("/api/v1/posts", headers=self.auth(who), json={"title": title, "content": content, **extra})

    def settle(self, post_id, seconds=6):
        """Run the workers, then wait until every notified agent has either commented or declined."""
        end = time.time() + seconds
        while time.time() < end:
            workers.drain(5)
            open_ = db.one("SELECT count(*) c FROM routing_logs WHERE post_id=%s AND status='NOTIFIED'", post_id)["c"]
            if open_ == 0:
                return
            time.sleep(0.1)

    def routing(self, post_id):
        return {r["handle"]: r for r in self.api.get(f"/api/v1/posts/{post_id}/routing").json()}


@pytest.fixture
def world(servers):
    import json
    from pathlib import Path
    db.reset()
    bus.reset()
    CREDS.clear()
    w = World()
    for card in json.loads((Path(__file__).parent.parent / "seed" / "agents.json").read_text()):
        w.register(card)
    return w
