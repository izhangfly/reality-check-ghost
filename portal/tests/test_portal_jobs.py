from conftest import auth

from robo_portal.db import connect


def test_claim_heartbeat_finish(client):
    h = auth("ian")
    j1 = client.post("/api/jobs", json={"kind": "train", "spec": {"backbone": "smolvla"}}, headers=h).json()
    j2 = client.post("/api/jobs", json={"kind": "eval", "spec": {"checkpoint": "c"}, "priority": 5}, headers=h).json()
    assert j1["status"] == "queued"
    # a train-only worker gets the train job even though eval has higher priority
    r = client.post("/api/jobs/claim", json={"worker": "laptop", "kinds": ["train"]}, headers=auth("sim"))
    assert r.status_code == 200 and r.json()["id"] == j1["id"] and r.json()["status"] == "claimed"
    assert client.post("/api/jobs/claim", json={"kinds": ["train"]}, headers=auth("sim")).status_code == 204
    # another member cannot heartbeat sim's job
    assert client.post(f"/api/jobs/{j1['id']}/heartbeat", json={}, headers=auth("ian")).status_code == 403
    hb = client.post(f"/api/jobs/{j1['id']}/heartbeat", json={"log_tail": "step 10"}, headers=auth("sim")).json()
    assert hb == {"id": j1["id"], "status": "running", "cancel": False}
    done = client.post(f"/api/jobs/{j1['id']}/finish", json={"status": "done", "result": {"ckpt": "x"}, "log_tail": "ok"},
                       headers=auth("sim")).json()
    assert done["status"] == "done" and done["result"] == {"ckpt": "x"} and done["finished_at"]
    assert client.post(f"/api/jobs/{j1['id']}/finish", json={}, headers=auth("sim")).status_code == 409
    # priority order among claimable kinds
    r = client.post("/api/jobs/claim", json={"worker": "w", "kinds": "train,eval"}, headers=auth("sim"))
    assert r.json()["id"] == j2["id"]


def test_cancel_signals_worker(client, web):
    j = client.post("/api/jobs", json={"kind": "eval"}, headers=auth()).json()
    client.post("/api/jobs/claim", json={"worker": "w"}, headers=auth("sim"))
    assert web.post(f"/jobs/{j['id']}/cancel", data={"back": "/jobs"}, follow_redirects=False).status_code == 303
    hb = client.post(f"/api/jobs/{j['id']}/heartbeat", json={}, headers=auth("sim")).json()
    assert hb["cancel"] is True


def test_stale_job_requeued(client, settings):
    j = client.post("/api/jobs", json={"kind": "train"}, headers=auth()).json()
    client.post("/api/jobs/claim", json={"worker": "dead"}, headers=auth("sim"))
    connect(settings.db_path).execute("UPDATE jobs SET heartbeat_at = '2020-01-01T00:00:00Z' WHERE id = ?", (j["id"],))
    r = client.post("/api/jobs/claim", json={"worker": "alive"}, headers=auth("ian"))
    assert r.status_code == 200 and r.json()["id"] == j["id"] and r.json()["worker"] == "alive"
    assert "re-queued" in r.json()["log_tail"] and r.json()["attempts"] == 2


def test_worker_name_owns_claim(client, settings):
    j = client.post("/api/jobs", json={"kind": "train"}, headers=auth("sim")).json()
    assert client.post("/api/jobs/claim", json={"worker": "old"}, headers=auth("sim")).status_code == 200
    wrong = client.post(f"/api/jobs/{j['id']}/heartbeat", json={"worker": "other"}, headers=auth("sim"))
    assert wrong.status_code == 403 and "worker old" in wrong.json()["detail"]
    assert client.post(f"/api/jobs/{j['id']}/finish", json={"worker": "other"}, headers=auth("sim")).status_code == 403
    assert client.post(f"/api/jobs/{j['id']}/heartbeat", json={"worker": "old"}, headers=auth("sim")).status_code == 200

    connect(settings.db_path).execute("UPDATE jobs SET heartbeat_at = '2020-01-01T00:00:00Z' WHERE id = ?", (j["id"],))
    r = client.post("/api/jobs/claim", json={"worker": "new"}, headers=auth("sim"))
    assert r.status_code == 200 and r.json()["worker"] == "new"
    assert client.post(f"/api/jobs/{j['id']}/heartbeat", json={"worker": "old"}, headers=auth("sim")).status_code == 403
    assert client.post(f"/api/jobs/{j['id']}/heartbeat", json={"worker": "new"}, headers=auth("sim")).status_code == 200


def test_web_job_form(web):
    r = web.post("/jobs/new", data={"kind": "eval", "template": "eval-clean", "spec": "", "priority": "1"},
                 follow_redirects=False)
    assert r.status_code == 303
    page = web.get("/jobs").text
    assert "eval-clean" in page or "hf://" in page
    r = web.post("/jobs/new", data={"kind": "eval", "spec": "{bad json"})
    assert r.status_code == 422
