from conftest import auth


def test_dataset_crud(client):
    h = auth()
    r = client.post("/api/datasets", json={"name": "oracle-r0", "uri": "hf://team/oracle-r0", "source": "oracle",
                                           "round": 0, "episodes": 2000, "frames": 600000,
                                           "tasks": ["cup_lift_v0", "cup_place_v0"], "view_mode": "painted-sam3"}, headers=h)
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["id"] and d["tasks"] == ["cup_lift_v0", "cup_place_v0"] and d["created_by"] == "ian"
    assert client.get("/api/datasets", headers=h).json()[0]["name"] == "oracle-r0"
    assert client.get("/api/datasets?source=teleop", headers=h).json() == []
    r = client.patch(f"/api/datasets/{d['id']}", json={"notes": "gate passed"}, headers=h)
    assert r.json()["notes"] == "gate passed"
    assert client.delete(f"/api/datasets/{d['id']}", headers=h).status_code == 200
    assert client.get(f"/api/datasets/{d['id']}", headers=h).status_code == 404


def test_validation(client):
    h = auth()
    r = client.post("/api/datasets", json={"name": "x", "bogus": 1}, headers=h)
    assert r.status_code == 422 and "bogus" in r.json()["detail"]
    r = client.post("/api/runs", json={"backbone": "gpt"}, headers=h)
    assert r.status_code == 422
    r = client.post("/api/evals", json={"checkpoint": "c", "suite": "clean", "task_id": "t", "success": 1.5}, headers=h)
    assert r.status_code == 422 and "between 0 and 1" in r.json()["detail"]
    r = client.post("/api/evals", json={"suite": "clean", "task_id": "t", "success": 0.5}, headers=h)
    assert r.status_code == 422 and "checkpoint or run_id" in r.json()["detail"]


def test_runs_status_timestamps(client):
    h = auth()
    run = client.post("/api/runs", json={"backbone": "smolvla", "params": {"steps": 100}, "status": "running"},
                      headers=h).json()
    assert run["started_at"] and not run["finished_at"]
    run = client.patch(f"/api/runs/{run['id']}", json={"status": "done", "checkpoint_uri": "hf://t/c",
                                                       "metrics": {"loss": 0.1}}, headers=h).json()
    assert run["finished_at"] and run["metrics"] == {"loss": 0.1}


def test_evals_bulk_and_heatmap(client, web):
    h = auth()
    run = client.post("/api/runs", json={"backbone": "smolvla", "checkpoint_uri": "hf://t/ckpt-a"}, headers=h).json()
    recs = [{"run_id": run["id"], "suite": "clean", "task_id": f"cup_{t}_v0", "success": s, "n": 20, "seeds": "0-19"}
            for t, s in (("lift", 0.9), ("place", 0.6))]
    recs.append({"checkpoint": "hf://t/ckpt-b", "suite": "clean", "task_id": "cup_lift_v0", "success": 0.4})
    r = client.post("/api/evals", json={"evals": recs}, headers=h)
    assert r.status_code == 201 and r.json()["count"] == 3
    assert client.get("/api/evals?checkpoint=hf://t/ckpt-a", headers=h).json()[0]["checkpoint"] == "hf://t/ckpt-a"
    page = web.get("/evals?suite=clean").text
    assert "hf://t/ckpt-a" in page and "75%" in page          # mean of 0.9 and 0.6
    s = client.get("/api/summary", headers=h).json()
    assert s["best"]["clean"]["checkpoint"] == "hf://t/ckpt-a"
    assert "hf://t/ckpt-a" in web.get(f"/runs/{run['id']}").text


def test_rounds_forecasts_gates(client, web):
    h = auth()
    client.post("/api/rounds", json={"n": 1, "success_before": {"a": 0.2, "b": 0.4}, "success_after": {"a": 0.5, "b": 0.7}},
                headers=h)
    client.post("/api/rounds", json={"n": 2, "success_after": {"a": 0.7, "b": 0.8}, "human_labels": 0}, headers=h)
    fw = web.get("/flywheel").text
    assert "R2" in fw and "<svg" in fw
    f = client.post("/api/forecasts", json={"checkpoint": "ck", "predicted_mean": 0.6, "lo80": 0.45, "hi80": 0.72,
                                            "sim_clean": 0.9, "sim_perturbed": 0.7, "per_axis": {"latency": 0.8},
                                            "registered": True}, headers=h).json()
    assert f["registered"] is True and f["registered_at"]
    client.patch(f"/api/forecasts/{f['id']}", json={"actual_real": 0.55}, headers=h)
    page = web.get("/forecast").text
    assert "+5 pt" in page and "<svg" in page
    g = client.patch("/api/gates/G1", json={"status": "passed", "evidence": "/datasets"}, headers=h).json()
    assert g["status"] == "passed" and g["updated_by"] == "ian"
    assert client.patch("/api/gates/G1", json={"status": "great"}, headers=h).status_code == 422
    gates = client.get("/api/gates", headers=h).json()
    assert [x["id"] for x in gates] == ["G0", "G1", "G2", "G3", "G4", "G5"]
    assert gates[0]["due_at"] == "2026-11-28T14:00:00+00:00" and gates[5]["due_at"] == "2026-11-29T11:30:00+00:00"
    dash = web.get("/").text
    assert "G5" in dash and "60" in dash


def test_files(client, web, settings):
    h = auth()
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 100
    r = client.post("/api/files", files={"file": ("curve.png", png, "image/png")}, data={"caption": "c", "link": "run:1"},
                    headers=h)
    assert r.status_code == 201, r.text
    f = r.json()
    assert f["size"] == len(png) and f["mime"] == "image/png"
    got = web.get(f["url"])
    assert got.status_code == 200 and got.content == png and "sandbox" in got.headers["content-security-policy"]
    assert client.post("/api/files", files={"file": ("x.exe", b"MZ", "application/octet-stream")},
                       headers=h).status_code == 415
    settings.file_max_bytes = 50
    assert client.post("/api/files", files={"file": ("big.json", b"{}" * 40, "application/json")},
                       headers=h).status_code == 413
    assert len(list(settings.files_dir.iterdir())) == 1          # no partial file left behind
    assert client.delete(f"/api/files/{f['id']}", headers=h).status_code == 200
    assert list(settings.files_dir.iterdir()) == []
