import json

import pytest

from rc.train.policy_spec import validate_policy_spec


def valid_hf_spec(**overrides):
    spec = {"trainer": "policy", "backbone": "smolvla", "dataset_hf": "team/ghost-fastener-v1",
            "views": "auto", "name": "fastener-smolvla-v1", "steps": 10, "batch_size": 2,
            "chunk_size": 4, "n_action_steps": 2}
    spec.update(overrides)
    return spec


def test_hf_smolvla_spec_is_normalised_and_profile_expanded():
    spec = validate_policy_spec(valid_hf_spec(profile="cloud-smolvla"))

    assert spec["backbone"] == "smolvla"
    assert spec["steps"] == 10                       # explicit values win over the profile
    assert spec["batch_size"] == 2
    assert spec["chunk_size"] == 4
    assert spec["num_workers"] == 8                  # filled from cloud-smolvla
    assert spec["dataset_repo_id"] == "team/ghost-fastener-v1"
    assert spec["output_dir"] == "/store/runs/fastener-smolvla-v1"
    assert spec["gpu"] == "H100"
    assert spec["device"] == "cuda"


def test_pi05_volume_spec_normalises_modal_paths_and_image_keys():
    spec = validate_policy_spec({
        "trainer": "policy", "profile": "cloud-pi05", "backbone": "pi05",
        "dataset_volume_path": "datasets/fastener_v1", "image_keys":
        "observation.images.left,observation.images.right,observation.images.wrist",
        "output_dir": "runs/pi05-test", "name": "pi05-test", "gpu": "L40S",
        "chunk_size": 30, "n_action_steps": 16})

    assert spec["dataset_volume_path"] == "/store/datasets/fastener_v1"
    assert spec["dataset_repo_id"] == "local/fastener_v1"
    assert spec["output_dir"] == "/store/runs/pi05-test"
    assert spec["gpu"] == "L40S"
    assert spec["image_keys"] == ["observation.images.left", "observation.images.right",
                                  "observation.images.wrist"]
    assert spec["use_peft"] is False
    assert spec["steps"] == 6000


def test_run_key_makes_default_output_unique_and_cache_root_is_constrained():
    spec = validate_policy_spec(valid_hf_spec(_run_key="job12-abc", cache_root="/tmp/cache-job12"))
    assert spec["output_dir"] == "/store/runs/fastener-smolvla-v1__job12-abc"
    assert spec["cache_root"] == "/tmp/cache-job12"

    with pytest.raises(ValueError, match="cache_root"):
        validate_policy_spec(valid_hf_spec(cache_root="relative-cache"))
    with pytest.raises(ValueError, match="_run_key"):
        validate_policy_spec(valid_hf_spec(_run_key="bad/key"))


def test_validated_spec_is_idempotent_and_accepts_portal_template_metadata():
    spec = validate_policy_spec(valid_hf_spec(profile="cloud-smolvla", template="train-smolvla"))

    assert spec["lr"] is None
    assert spec["template"] == "train-smolvla"
    assert validate_policy_spec(dict(spec)) == spec


@pytest.mark.parametrize(("patch", "needle"), [
    ({"unknown": 1}, "unknown keys"),
    ({"dataset_hf": None}, "exactly one dataset source"),
    ({"dataset_volume_path": "datasets/x"}, "exactly one dataset source"),
    ({"backbone": "act"}, "backbone must be"),
    ({"dataset_hf": "not-a-repo"}, "dataset_hf"),
    ({"gpu": "T4"}, "gpu must be"),
    ({"dataset_root": "/tmp/local"}, "dataset_root"),
    ({"device": "cpu"}, "device"),
    ({"steps": "10"}, "steps must be an integer"),
    ({"chunk_size": 1}, "n_action_steps"),
    ({"view_dropout": 1.5}, "view_dropout"),
])
def test_invalid_policy_specs_fail_before_modal(patch, needle):
    with pytest.raises(ValueError, match=needle):
        validate_policy_spec(valid_hf_spec(**patch))


@pytest.mark.parametrize("path", ["/tmp/fastener", "../fastener", "fastener/../x", "/etc/passwd"])
def test_volume_paths_must_stay_on_the_modal_volume(path):
    with pytest.raises(ValueError, match="dataset_volume_path"):
        validate_policy_spec(valid_hf_spec(dataset_hf=None, dataset_volume_path=path))


def test_modal_job_rejects_bad_policy_spec_without_running_modal(tmp_path, monkeypatch):
    from tools import modal_job

    def forbidden_call(*args, **kwargs):
        raise AssertionError("modal CLI must not run for an invalid spec")

    monkeypatch.setattr(modal_job.subprocess, "call", forbidden_call)
    result = tmp_path / "result.json"
    with pytest.raises(SystemExit) as exc:
        modal_job.policy(valid_hf_spec(backbone="act"), tmp_path / "job.json", result, "job9-test", 9)
    assert exc.value.code == 2
    assert "backbone" in json.loads(result.read_text())["error"]
    assert not (tmp_path / "policy_spec.json").exists()


def test_volume_only_modal_invocation_references_no_secret(monkeypatch):
    from rc.train import modal_app

    calls = []
    def fake_secret(name, **kwargs):
        calls.append((name, kwargs))
        return (name, kwargs)

    monkeypatch.setattr(modal_app.modal.Secret, "from_name", fake_secret)
    spec = validate_policy_spec(valid_hf_spec(dataset_hf=None, dataset_volume_path="datasets/fastener_v1"))

    assert modal_app.invocation_options(spec, available_secrets=set()) == {}
    assert calls == []


def test_hf_modal_invocation_uses_optional_secret_and_push_requires_token(monkeypatch):
    from rc.train import modal_app

    calls = []
    def fake_secret(name, **kwargs):
        calls.append((name, kwargs))
        return (name, kwargs)

    monkeypatch.setattr(modal_app.modal.Secret, "from_name", fake_secret)
    hf_spec = validate_policy_spec(valid_hf_spec())
    public_without_secret = modal_app.invocation_options(hf_spec, available_secrets=set())
    assert "secrets" not in public_without_secret

    with_secret = modal_app.invocation_options(hf_spec, available_secrets={"rc-hf", "rc-portal"})
    assert [name for name, _ in with_secret["secrets"]] == ["rc-portal", "rc-hf"]
    assert calls[-1] == ("rc-hf", {})

    calls.clear()
    push_spec = validate_policy_spec(valid_hf_spec(push_to="team/fastener-policy"))
    with_push = modal_app.invocation_options(push_spec, available_secrets=set())
    assert calls == [("rc-hf", {"required_keys": ["HF_TOKEN"]})]
    assert len(with_push["secrets"]) == 1


def test_hf_init_from_uses_available_rc_hf_even_for_a_volume_dataset(monkeypatch):
    from rc.train import modal_app

    calls = []
    def fake_secret(name, **kwargs):
        calls.append((name, kwargs))
        return (name, kwargs)

    monkeypatch.setattr(modal_app.modal.Secret, "from_name", fake_secret)
    spec = validate_policy_spec(valid_hf_spec(dataset_hf=None, dataset_volume_path="datasets/fastener_v1",
                                              init_from="team/private-fastener-policy"))

    options = modal_app.invocation_options(spec, available_secrets={"rc-hf"})
    assert [name for name, _ in options["secrets"]] == ["rc-hf"]
    assert calls == [("rc-hf", {})]


def test_modal_job_writes_only_the_validated_spec_before_running_modal(tmp_path, monkeypatch):
    from tools import modal_job

    calls = []
    def fake_call(cmd, **kwargs):
        calls.append(cmd)
        return 0

    monkeypatch.setattr(modal_job.subprocess, "call", fake_call)
    spec_file = tmp_path / "job.json"
    res = modal_job.policy(valid_hf_spec(gpu="L40S"), spec_file, None, "job7-test", 7)

    assert calls and any("modal_app.py" in str(a) for a in calls[0])
    written = json.loads((tmp_path / "policy_spec.json").read_text())
    assert written == res["spec"]
    assert written["trainer"] == "policy"
    assert written["gpu"] == "L40S"
    assert written["output_dir"] == "/store/runs/fastener-smolvla-v1__job7-test"
    assert written["_run_key"] == "job7-test"
    assert res["modal_run_key"] == "job7-test"
    assert res["job_id"] == 7
