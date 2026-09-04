"""Provider tests: no account, no network, no money.

HTTP is faked by swapping `podrun.providers._http._urlopen` for a router
keyed on (method, path). Each test names the invariant it guards.

Run with:  python3 tests/test_providers.py      (or python3 -m pytest tests/ -q)
"""

from __future__ import annotations

import contextlib
import email.message
import io
import json
import subprocess
import sys
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from podrun.core.types import (NAME_PREFIX, TAG_OWNER_KEY, TAG_OWNER_VALUE,
                               TAG_RUN_KEY, Endpoint, Machine, MachineReq,
                               Offer, Phase)
from podrun.providers import (NoCapacity, NotFound, Provider, ProviderError,
                              get_provider)
from podrun.providers import _http
from podrun.providers.lambda_ import Lambda, build_user_data
from podrun.providers.runpod import RunPod

# ---------------------------------------------------------------- fake HTTP


class Err:
    """Route value meaning: raise HTTPError(code) with this JSON body."""

    def __init__(self, code: int, body: Any = None):
        self.code = code
        self.body = body if body is not None else {"message": f"http {code}"}


class NetErr:
    """Route value meaning: raise URLError (no HTTP response at all)."""


class Seq:
    """Route value meaning: serve these one per call (the last one repeats).
    Plain lists are JSON bodies, so sequences need an explicit wrapper."""

    def __init__(self, *items):
        self.items = list(items)

    def next(self):
        return self.items.pop(0) if len(self.items) > 1 else self.items[0]


class Call:
    def __init__(self, method, path, headers, body, query):
        self.method, self.path, self.headers, self.body, self.query = method, path, headers, body, query


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False


class FakeHttp:
    """Stands in for urllib.request.urlopen. `routes` maps (METHOD, path) to a
    JSON-able value, an `Err`, `NetErr`, a callable(body) -> value, or a
    `Seq` of those consumed one per call (for retry sequences)."""

    def __init__(self, routes: Dict[tuple, Any]):
        self.routes = dict(routes)
        self.calls: List[Call] = []

    def __call__(self, req, timeout=None):
        url = urllib.parse.urlsplit(req.full_url)
        body = json.loads(req.data) if req.data else None
        headers = dict(req.header_items())
        self.calls.append(Call(req.get_method(), url.path, headers, body,
                               urllib.parse.parse_qs(url.query)))
        handler = self.routes.get((req.get_method(), url.path), Err(404, {"message": "no route"}))
        if isinstance(handler, Seq):
            handler = handler.next()
        if callable(handler) and not isinstance(handler, type):
            handler = handler(body)
        if isinstance(handler, NetErr) or handler is NetErr:
            raise urllib.error.URLError("connection refused")
        if isinstance(handler, Err):
            raw = json.dumps(handler.body).encode()
            raise urllib.error.HTTPError(req.full_url, handler.code, "err",
                                         email.message.Message(), io.BytesIO(raw))
        return _Resp(json.dumps(handler).encode())


@contextlib.contextmanager
def fake_http(routes: Dict[tuple, Any]):
    fake = FakeHttp(routes)
    old_open, old_sleep = _http._urlopen, _http._sleep
    _http._urlopen = fake
    _http._sleep = lambda s: None
    try:
        yield fake
    finally:
        _http._urlopen, _http._sleep = old_open, old_sleep


def _raises(exc_type, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


TAGS = {TAG_OWNER_KEY: TAG_OWNER_VALUE, TAG_RUN_KEY: "run123"}

# ================================================================ _http


def test_http_retries_5xx_then_succeeds():
    routes = {("GET", "/x"): Seq(Err(500), Err(503), {"ok": True})}
    with fake_http(routes) as fake:
        slept = []
        out = _http.request("GET", "https://h/x", headers={}, sleep=slept.append)
    assert out == {"ok": True}
    assert len(fake.calls) == 3
    assert slept == [1, 2], "2**attempt backoff"


def test_http_does_not_retry_4xx():
    with fake_http({("GET", "/x"): Err(400, {"message": "bad"})}) as fake:
        exc = _raises(ProviderError, _http.request, "GET", "https://h/x", headers={})
    assert exc.status == 400 and "bad" in str(exc)
    assert exc.body == {"message": "bad"}
    assert len(fake.calls) == 1


def test_http_404_is_notfound_via_wrapper():
    with fake_http({("GET", "/v/thing"): Err(404, {"message": "nope"})}):
        h = _http.Http("https://h/v", headers={"Authorization": "Bearer k"})
        exc = _raises(NotFound, h.get, "/thing")
    assert isinstance(exc, ProviderError) and exc.status == 404


def test_http_network_error_retries_then_raises_status_0():
    with fake_http({("GET", "/x"): NetErr()}) as fake:
        exc = _raises(ProviderError, _http.request, "GET", "https://h/x", headers={}, attempts=3)
    assert exc.status == 0 and "network" in str(exc)
    assert len(fake.calls) == 3
    assert not isinstance(exc, NotFound)


def test_http_list_params_expand_and_body_is_json():
    with fake_http({("POST", "/x"): {"r": 1}}) as fake:
        _http.request("POST", "https://h/x", headers={}, body={"a": [1]},
                      params={"k": ["p", "q"], "z": None, "n": 3})
    c = fake.calls[0]
    assert c.query == {"k": ["p", "q"], "n": ["3"]}
    assert c.body == {"a": [1]}
    assert c.headers["Content-type"] == "application/json"


def test_http_always_sends_a_user_agent():
    # Cloudflare in front of api.runpod.io bans urllib's default agent.
    with fake_http({("GET", "/x"): {}}) as fake:
        _http.request("GET", "https://h/x", headers={})
        _http.Http("https://h", ua="custom/1").get("/x")
    assert fake.calls[0].headers["User-agent"] == _http.DEFAULT_USER_AGENT
    assert fake.calls[1].headers["User-agent"] == "custom/1"


# ================================================================ RunPod

# A realistically shaped key: preflight rejects anything without the rpa_
# prefix locally, before any request (see the key-shape test below).
RP_CFG = {"api_key": "rpa_" + "T" * 46, "image": "runpod/pytorch:x", "cloud": "COMMUNITY",
          "ports": ["8888/http"], "env": {"FOO": "bar"}}
RP_REQ = MachineReq(gpu="NVIDIA RTX A4000", disk_gb=30, volume_gb=30, min_cuda="12.1")
# Shape from the live OpenAPI doc: {"gpus": [...]}, price keyed by cloud.
RP_CATALOG = {"gpus": [
    {"id": "NVIDIA RTX A4000", "price": {"secure": 0.36, "community": 0.29, "serverless": 0.5},
     "memory": 16, "availability": "HIGH"},
    {"id": "NVIDIA H100", "price": {"secure": 2.5, "community": 1.99}, "memory": 80, "availability": "NONE"},
]}
RP_ROUTES = {
    ("GET", "/v2/account/ssh-keys"): {"keys": ["ssh-ed25519 AAAA"]},
    ("GET", "/v2/catalog/gpus"): RP_CATALOG,
}


def test_runpod_requires_api_key():
    _raises(ProviderError, RunPod, {})
    assert RunPod(RP_CFG).name == "runpod"


def test_providers_satisfy_the_protocol():
    assert isinstance(RunPod(RP_CFG), Provider)
    assert isinstance(Lambda(LM_CFG), Provider)
    with fake_http({}):
        assert isinstance(get_provider("runpod", RP_CFG), RunPod)
        assert isinstance(get_provider("lambda", LM_CFG), Lambda)


def test_runpod_preflight_blocks_without_ssh_key():
    with fake_http({("GET", "/v2/account/ssh-keys"): {"keys": []}}):
        blockers = RunPod(RP_CFG).preflight()
    assert len(blockers) == 1 and "SSH" in blockers[0]                       # INV-1
    with fake_http(RP_ROUTES):
        assert RunPod(RP_CFG).preflight() == []
    with fake_http({("GET", "/v2/account/ssh-keys"): Err(401, {"message": "bad key"})}):
        blockers = RunPod(RP_CFG).preflight()
    assert blockers and "401" in blockers[0]


def test_runpod_candidates_single_offer_with_ssh_and_price():
    with fake_http(RP_ROUTES) as fake:
        offers = RunPod(RP_CFG).candidates(RP_REQ)
    assert len(offers) == 1
    o = offers[0]
    assert o.provider == "runpod" and o.gpu == RP_REQ.gpu and o.region is None
    assert o.price_per_hour == 0.29
    spec = o.payload
    assert "22/tcp" in spec["ports"] and "8888/http" in spec["ports"], "direct SSH needs 22/tcp"
    assert spec["startSsh"] is True
    assert spec["gpu"] == {"id": RP_REQ.gpu, "count": 1, "minCudaVersion": "12.1"}
    assert spec["mounts"]["persistent"] == {"size": 30, "path": "/workspace"}
    assert spec["cloud"] == "COMMUNITY" and spec["disk"] == 30 and spec["image"] == "runpod/pytorch:x"
    assert spec["env"] == {"FOO": "bar"}
    assert fake.calls[0].query == {"product": ["POD"], "include": ["AVAILABILITY"]}


def test_runpod_spec_forces_ssh_even_when_overridden():
    cfg = {**RP_CFG, "ports": []}
    req = MachineReq(gpu="NVIDIA H100", extra={"startSsh": False, "ports": ["80/http"]})
    with fake_http(RP_ROUTES):
        spec = RunPod(cfg).candidates(req)[0].payload
    assert spec["startSsh"] is True
    assert set(spec["ports"]) == {"22/tcp", "80/http"}
    # price follows the configured cloud; NONE availability is still offered
    with fake_http(RP_ROUTES):
        o = RunPod(cfg).candidates(req)[0]
        assert RunPod({**cfg, "cloud": "SECURE"}).candidates(req)[0].price_per_hour == 2.5
    assert o.price_per_hour == 1.99
    assert "minCudaVersion" not in o.payload["gpu"]
    assert "mounts" not in o.payload


def test_runpod_candidates_mounts_only_with_volume():
    req = MachineReq(gpu=RP_REQ.gpu, volume_gb=0)
    with fake_http(RP_ROUTES):
        assert "mounts" not in RunPod(RP_CFG).candidates(req)[0].payload


def test_runpod_candidates_unknown_gpu_or_bad_catalog_still_offers():
    # Availability is never pre-filtered; acquire is the authority (INV-9).
    with fake_http(RP_ROUTES):
        o = RunPod(RP_CFG).candidates(MachineReq(gpu="NVIDIA L40"))[0]
    assert o.gpu == "NVIDIA L40" and o.price_per_hour is None
    with fake_http({("GET", "/v2/catalog/gpus"): Err(500)}):
        o = RunPod(RP_CFG).candidates(MachineReq(gpu="NVIDIA L40"))[0]
    assert o.price_per_hour is None


def test_runpod_candidates_regions_become_data_center_ids():
    with fake_http(RP_ROUTES):
        spec = RunPod({**RP_CFG, "data_center_ids": ["EU-RO-1"]}).candidates(RP_REQ)[0].payload
        assert spec["dataCenterIds"] == ["EU-RO-1"]
        spec = RunPod(RP_CFG).candidates(MachineReq(gpu="x", regions=("US-TX-3",))).__getitem__(0).payload
        assert spec["dataCenterIds"] == ["US-TX-3"]
        assert "dataCenterIds" not in RunPod(RP_CFG).candidates(RP_REQ)[0].payload


def test_runpod_acquire_body_carries_name_prefix_and_env_tags():
    created = {}

    def create(body):
        created.update(body)
        return {"id": "pod1", "name": body["name"], "status": "PROVISIONING", "env": body["env"]}

    routes = {**RP_ROUTES, ("POST", "/v2/pods"): create}
    with fake_http(routes):
        rp = RunPod(RP_CFG)
        offer = rp.candidates(RP_REQ)[0]
        m = rp.acquire(offer, name=NAME_PREFIX + "abc", tags=TAGS,
                       env={"HF_TOKEN": "hf_x", "FOO": "override"}, user_data="#!/bin/sh\necho ignored")
    # INV-3: name prefix + tags (as env) are in the POST body
    assert created["name"].startswith(NAME_PREFIX)
    assert created["env"]["PODRUN_OWNER"] == "podrun"
    assert created["env"]["PODRUN_RUN"] == "run123"
    assert created["env"]["HF_TOKEN"] == "hf_x"
    assert created["env"]["FOO"] == "override", "caller env wins over cfg env"
    assert "22/tcp" in created["ports"] and created["startSsh"] is True
    assert "user_data" not in created and "userData" not in created
    assert isinstance(m, Machine)
    assert m.id == "pod1" and m.provider == "runpod" and m.tags == TAGS
    assert m.status == "PROVISIONING" and m.name == NAME_PREFIX + "abc"


def test_runpod_acquire_capacity_message_is_nocapacity():
    offer = Offer("runpod", "g", None, None, payload={"image": "i", "ports": ["22/tcp"], "startSsh": True})
    with fake_http({("POST", "/v2/pods"): Err(400, {"message": "There are no GPUs available in this region"})}):
        exc = _raises(NoCapacity, RunPod(RP_CFG).acquire, offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    assert exc.status == 400
    with fake_http({("POST", "/v2/pods"): Err(422, {"error": "Insufficient Capacity for NVIDIA H100"})}):
        _raises(NoCapacity, RunPod(RP_CFG).acquire, offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    # other 4xx is fatal, not NoCapacity
    with fake_http({("POST", "/v2/pods"): Err(400, {"message": "image not found"})}):
        exc = _raises(ProviderError, RunPod(RP_CFG).acquire, offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    assert not isinstance(exc, NoCapacity)
    # 5xx mentioning capacity is not NoCapacity either (retried, then fatal)
    with fake_http({("POST", "/v2/pods"): Err(503, {"message": "capacity service down"})}):
        exc = _raises(ProviderError, RunPod(RP_CFG).acquire, offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    assert not isinstance(exc, NoCapacity) and exc.status == 503
    # no id in response
    with fake_http({("POST", "/v2/pods"): {"status": "PROVISIONING"}}):
        exc = _raises(ProviderError, RunPod(RP_CFG).acquire, offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    assert "no pod id" in str(exc)


def test_runpod_describe_roundtrips_tags_and_404():
    pod = {"id": "pod1", "name": "podrun-abc", "status": "RUNNING",
           "env": {"PODRUN_OWNER": "podrun", "PODRUN_RUN": "run123", "HF_TOKEN": "x"}}
    with fake_http({("GET", "/v2/pods/pod1"): pod}):
        m = RunPod(RP_CFG).describe("pod1")
    assert m.tags == TAGS and m.status == "RUNNING" and m.raw == pod
    assert m.id == "pod1" and m.name == "podrun-abc"
    with fake_http({("GET", "/v2/pods/pod2"): Err(404, {"message": "pod not found"})}):
        _raises(NotFound, RunPod(RP_CFG).describe, "pod2")


def test_runpod_phase_mapping():
    rp = RunPod(RP_CFG)
    mk = lambda s: Machine("runpod", "id", "n", s)
    assert rp.phase(mk("PROVISIONING")) is Phase.BOOTING
    assert rp.phase(mk("STARTING")) is Phase.BOOTING
    assert rp.phase(mk("RUNNING")) is Phase.READY
    assert rp.phase(mk("ERROR")) is Phase.FAILED           # INV-8
    assert rp.phase(mk("TERMINATED")) is Phase.GONE        # INV-8
    assert rp.phase(mk("EXITED")) is Phase.GONE
    assert rp.phase(mk("SOMETHING_NEW")) is Phase.BOOTING
    assert rp.phase(mk("")) is Phase.BOOTING


def test_runpod_endpoint_from_ssh_direct():
    rp = RunPod(RP_CFG)
    raw = {"ssh": {"proxy": {"host": "ssh.runpod.io", "port": 22, "username": "pod1-abc"},
                   "direct": {"host": "1.2.3.4", "port": "40022", "username": "root"}}}
    assert rp.endpoint(Machine("runpod", "id", "n", "RUNNING", raw=raw)) == Endpoint("1.2.3.4", 40022, "root")
    # proxy alone is an interactive shell only: no endpoint until direct appears
    raw2 = {"ssh": {"proxy": {"host": "ssh.runpod.io", "port": 22}}}
    assert rp.endpoint(Machine("runpod", "id", "n", "RUNNING", raw=raw2)) is None
    assert rp.endpoint(Machine("runpod", "id", "n", "RUNNING", raw={})) is None


def test_runpod_release_404_is_notfound():
    with fake_http({("DELETE", "/v2/pods/pod1"): Err(404, {"message": "not found"})}):
        _raises(NotFound, RunPod(RP_CFG).release, "pod1")            # INV-5: core treats as done
    with fake_http({("DELETE", "/v2/pods/pod1"): None}) as fake:
        assert RunPod(RP_CFG).release("pod1") is None
    assert fake.calls[0].method == "DELETE" and fake.calls[0].path == "/v2/pods/pod1"


def test_runpod_list_owned_matches_only_ours():
    pods = [
        {"id": "a", "status": "RUNNING", "env": {"PODRUN_OWNER": "podrun", "PODRUN_RUN": "r1"}, "name": "whatever"},
        {"id": "b", "status": "RUNNING", "env": {}, "name": NAME_PREFIX + "123"},
        {"id": "c", "status": "RUNNING", "env": {}, "name": "my-own-jupyter-pod"},
        {"id": "d", "status": "TERMINATED", "env": {"PODRUN_OWNER": "podrun"}, "name": "gone"},
        {"id": "e", "status": "EXITED", "env": {}, "name": "tracked-but-renamed"},
        {"id": "f", "status": "RUNNING", "env": {"PODRUN_OWNER": "someone-else"}, "name": "not-ours"},
    ]
    for shape in (pods, {"data": pods}, {"pods": pods}):
        with fake_http({("GET", "/v2/pods"): shape}):
            found = RunPod(RP_CFG).list_owned(["e", "zzz"])
        assert {m.id for m in found} == {"a", "b", "e"}, "INV-4: tag, prefix, tracked; skip TERMINATED"
    assert all(isinstance(m, Machine) for m in found)
    assert next(m for m in found if m.id == "a").tags == {TAG_OWNER_KEY: "podrun", TAG_RUN_KEY: "r1"}


def test_runpod_catalog_shape():
    with fake_http(RP_ROUTES):
        rows = RunPod(RP_CFG).catalog()
    assert rows[0] == {"id": "NVIDIA RTX A4000", "price_per_hour": 0.29, "gpus": 1,
                       "vram_gb": 16, "regions": [], "availability": "HIGH"}
    assert rows[1]["price_per_hour"] == 1.99 and rows[1]["availability"] == "NONE"


def test_runpod_every_request_has_user_agent_and_bearer():
    routes = {**RP_ROUTES, ("POST", "/v2/pods"): {"id": "p", "status": "PROVISIONING"},
              ("GET", "/v2/pods/p"): {"id": "p", "status": "RUNNING"},
              ("GET", "/v2/pods"): [], ("DELETE", "/v2/pods/p"): None}
    with fake_http(routes) as fake:
        rp = RunPod(RP_CFG)
        rp.preflight()
        o = rp.candidates(RP_REQ)[0]
        rp.acquire(o, name="podrun-x", tags=TAGS, env={}, user_data=None)
        rp.describe("p")
        rp.list_owned([])
        rp.release("p")
        rp.catalog()
    assert len(fake.calls) == 7
    for c in fake.calls:
        assert c.headers.get("User-agent", "").startswith("podrun/"), c.path
        assert c.headers["Authorization"] == "Bearer " + RP_CFG["api_key"]


# ================================================================ Lambda

LM_CFG = {"api_key": "lm-key", "ssh_key_name": "laptop"}
LM_TYPES = {"data": {
    "gpu_1x_a10": {
        "instance_type": {"name": "gpu_1x_a10", "price_cents_per_hour": 75, "gpu_description": "A10 (24 GB)",
                          "specs": {"gpus": 1, "vcpus": 30, "memory_gib": 200, "storage_gib": 1400}},
        "regions_with_capacity_available": [{"name": "us-west-1", "description": "California"},
                                            {"name": "us-east-1", "description": "Virginia"},
                                            {"name": "europe-central-1", "description": "Germany"}],
    },
    "gpu_8x_h100_sxm5": {
        "instance_type": {"name": "gpu_8x_h100_sxm5", "price_cents_per_hour": 2392, "gpu_description": "H100",
                          "specs": {"gpus": 8, "vcpus": 208, "memory_gib": 1800, "storage_gib": 22000}},
        "regions_with_capacity_available": [],
    },
}}
LM_ROUTES = {
    ("GET", "/api/v1/ssh-keys"): {"data": [{"id": "k1", "name": "laptop", "public_key": "ssh-ed25519 A"},
                                    {"id": "k2", "name": "desktop", "public_key": "ssh-ed25519 B"}]},
    ("GET", "/api/v1/instance-types"): LM_TYPES,
}


def test_lambda_requires_api_key_and_ssh_key_name():
    _raises(ProviderError, Lambda, {"ssh_key_name": "x"})
    exc = _raises(ProviderError, Lambda, {"api_key": "k"})
    assert "ssh_key_name" in str(exc)
    assert Lambda(LM_CFG).name == "lambda"


def test_lambda_preflight_blockers():
    with fake_http({("GET", "/api/v1/ssh-keys"): {"data": []}}):
        blockers = Lambda(LM_CFG).preflight()
    assert len(blockers) == 1 and "No SSH key" in blockers[0]                  # INV-1
    with fake_http(LM_ROUTES):
        blockers = Lambda({**LM_CFG, "ssh_key_name": "phone"}).preflight()
    assert len(blockers) == 1 and "'phone'" in blockers[0]
    assert "desktop" in blockers[0] and "laptop" in blockers[0], "must list the names that exist"
    with fake_http(LM_ROUTES):
        assert Lambda(LM_CFG).preflight() == []
    with fake_http({("GET", "/api/v1/ssh-keys"): Err(403, {"error": {"code": "global/invalid-api-key",
                                                                "message": "bad key"}})}):
        blockers = Lambda(LM_CFG).preflight()
    assert blockers and "bad key" in blockers[0]


def test_lambda_candidates_one_per_region_price_in_dollars():
    with fake_http(LM_ROUTES):
        offers = Lambda(LM_CFG).candidates(MachineReq(gpu="gpu_1x_a10"))
    assert [o.region for o in offers] == ["us-west-1", "us-east-1", "europe-central-1"], "API order when no preference"
    assert all(o.price_per_hour == 0.75 for o in offers)
    assert all(o.provider == "lambda" and o.gpu == "gpu_1x_a10" for o in offers)
    assert offers[0].payload == {"region_name": "us-west-1", "instance_type_name": "gpu_1x_a10"}
    # INV-9: sorted ascending by price
    prices = [o.price_per_hour for o in offers]
    assert prices == sorted(prices)


def test_lambda_candidates_region_preference_filters_and_orders():
    req = MachineReq(gpu="gpu_1x_a10", regions=("europe-central-1", "asia-south-1", "us-west-1"))
    with fake_http(LM_ROUTES):
        offers = Lambda(LM_CFG).candidates(req)
    assert [o.region for o in offers] == ["europe-central-1", "us-west-1"]


def test_lambda_candidates_empty_when_no_capacity_and_error_on_unknown():
    with fake_http(LM_ROUTES):
        assert Lambda(LM_CFG).candidates(MachineReq(gpu="gpu_8x_h100_sxm5")) == []
        assert Lambda(LM_CFG).candidates(MachineReq(gpu="gpu_1x_a10", regions=("mars-1",))) == []
        exc = _raises(ProviderError, Lambda(LM_CFG).candidates, MachineReq(gpu="gpu_1x_nope"))
    assert "gpu_1x_nope" in str(exc) and "gpu_1x_a10" in str(exc)


def test_lambda_launch_body_shape_and_cloud_config():
    sent = {}

    def launch(body):
        sent.update(body)
        return {"data": {"instance_ids": ["i-abc"]}}

    cfg = {**LM_CFG, "file_system_names": ["shared-fs"], "image": {"id": "img-1"}}
    routes = {**LM_ROUTES, ("POST", "/api/v1/instance-operations/launch"): launch}
    with fake_http(routes):
        lm = Lambda(cfg)
        offer = lm.candidates(MachineReq(gpu="gpu_1x_a10", regions=("us-east-1",)))[0]
        m = lm.acquire(offer, name=NAME_PREFIX + "abc", tags=TAGS,
                       env={"HF_TOKEN": "hf_x", "MSG": "it's 'quoted'"},
                       user_data="#!/bin/bash\nset -e\necho boot\n")
    assert sent["region_name"] == "us-east-1" and sent["instance_type_name"] == "gpu_1x_a10"
    assert sent["ssh_key_names"] == ["laptop"], "Lambda requires exactly one key name"
    assert sent["name"].startswith(NAME_PREFIX)                                  # INV-3
    assert sorted(sent["tags"], key=lambda t: t["key"]) == [
        {"key": "podrun:owner", "value": "podrun"}, {"key": "podrun:run", "value": "run123"}]
    assert sent["file_system_names"] == ["shared-fs"] and sent["image"] == {"id": "img-1"}
    ud = sent["user_data"]
    assert ud.startswith("#cloud-config\n")
    assert "path: /etc/podrun.env" in ud and "permissions: '0600'" in ud and "owner: ubuntu:ubuntu" in ud and "defer: true" in ud
    assert "      HF_TOKEN='hf_x'\n" in ud
    assert "      MSG='it'\"'\"'s '\"'\"'quoted'\"'\"''\n" in ud
    assert "path: /etc/podrun-boot.sh" in ud
    assert "      #!/bin/bash\n      set -e\n      echo boot\n" in ud
    assert "runcmd:\n  - [bash, /etc/podrun-boot.sh]" in ud
    assert m.id == "i-abc" and m.provider == "lambda" and m.status == "booting"
    assert m.region == "us-east-1" and m.tags == TAGS and m.name == NAME_PREFIX + "abc"
    assert m.price_per_hour == 0.75


def test_lambda_launch_without_optionals():
    sent = {}
    routes = {**LM_ROUTES, ("POST", "/api/v1/instance-operations/launch"):
              lambda b: (sent.update(b), {"data": {"instance_ids": ["i-1"]}})[1]}
    with fake_http(routes):
        lm = Lambda(LM_CFG)
        offer = lm.candidates(MachineReq(gpu="gpu_1x_a10"))[0]
        lm.acquire(offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    assert "file_system_names" not in sent and "image" not in sent
    ud = sent["user_data"]
    assert "runcmd" not in ud and "podrun-boot.sh" not in ud
    assert "path: /etc/podrun.env" in ud


def test_lambda_user_data_builder_edge_cases():
    # indented script gets a shebang so the YAML block indentation is sane
    ud = build_user_data({"A": "1"}, "  echo hi\nls")
    assert "      #!/bin/bash\n        echo hi\n      ls\n" in ud
    # invalid env keys / newline values / caller cloud-config are rejected loudly
    _raises(ProviderError, build_user_data, {"BAD-KEY": "x"}, None)
    _raises(ProviderError, build_user_data, {"K": "a\nb"}, None)
    _raises(ProviderError, build_user_data, {}, "#cloud-config\nruncmd: []")
    # every non-blank line under content is indented: crude YAML sanity
    ud = build_user_data({"Z": "", "A": "x y"}, "#!/bin/sh\n\necho done")
    lines = ud.split("\n")
    i = lines.index("    content: |")
    assert lines[i + 1] == "      A='x y'" and lines[i + 2] == "      Z=''"
    assert lines[i + 3].startswith("  - path:")


def test_lambda_env_file_sources_back_to_the_same_values():
    """The env file is what the instance actually reads, so round-trip it
    through bash rather than trusting the quoting by eye (INV-15 delivery)."""
    env = {"HF_TOKEN": "hf_x", "MSG": "it's \"both\" $HOME `x` \\ kinds", "EMPTY": "", "SP": "a  b"}
    ud = build_user_data(env, None)
    lines = ud.split("\n")
    start = lines.index("    content: |") + 1
    block = []
    for ln in lines[start:]:
        if ln and not ln.startswith("      "):
            break
        block.append(ln[6:])
    script = "\n".join(block) + "\nfor k in HF_TOKEN MSG EMPTY SP; do printf '%s\\0' \"${!k}\"; done"
    done = subprocess.run(["bash", "-c", script], capture_output=True)
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout.decode().split("\0")[:-1] == [env["HF_TOKEN"], env["MSG"], env["EMPTY"], env["SP"]]


def test_lambda_insufficient_capacity_is_nocapacity():
    offer = Offer("lambda", "gpu_1x_a10", "us-west-1", 0.75,
                  payload={"region_name": "us-west-1", "instance_type_name": "gpu_1x_a10"})
    cap = Err(400, {"error": {"code": "instance-operations/launch/insufficient-capacity",
                              "message": "Not enough capacity", "suggestion": "Try another region"}})
    with fake_http({("POST", "/api/v1/instance-operations/launch"): cap}):
        exc = _raises(NoCapacity, Lambda(LM_CFG).acquire, offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    assert exc.status == 400
    other = Err(400, {"error": {"code": "instance-operations/launch/file-system-in-wrong-region",
                                "message": "wrong region", "suggestion": "Pick a region with the fs"}})
    with fake_http({("POST", "/api/v1/instance-operations/launch"): other}):
        exc = _raises(ProviderError, Lambda(LM_CFG).acquire, offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    assert not isinstance(exc, NoCapacity)
    assert "wrong region" in str(exc) and "Pick a region" in str(exc)
    with fake_http({("POST", "/api/v1/instance-operations/launch"): {"data": {"instance_ids": []}}}):
        exc = _raises(ProviderError, Lambda(LM_CFG).acquire, offer, name="podrun-x", tags=TAGS, env={}, user_data=None)
    assert "no instance id" in str(exc)


def test_lambda_describe_and_404():
    inst = {"id": "i-1", "name": "podrun-abc", "ip": "5.6.7.8", "status": "active",
            "region": {"name": "us-west-1", "description": "California"},
            "instance_type": {"name": "gpu_1x_a10", "price_cents_per_hour": 75},
            "tags": [{"key": "podrun:owner", "value": "podrun"}, {"key": "podrun:run", "value": "run123"}]}
    with fake_http({("GET", "/api/v1/instances/i-1"): {"data": inst}}):
        m = Lambda(LM_CFG).describe("i-1")
    assert m.tags == TAGS and m.region == "us-west-1" and m.status == "active"
    assert m.price_per_hour == 0.75 and m.raw == inst and m.name == "podrun-abc"
    nf = Err(404, {"error": {"code": "global/object-does-not-exist", "message": "no such instance"}})
    with fake_http({("GET", "/api/v1/instances/i-2"): nf}):
        _raises(NotFound, Lambda(LM_CFG).describe, "i-2")


def test_lambda_phase_mapping():
    lm = Lambda(LM_CFG)
    mk = lambda s: Machine("lambda", "id", "n", s)
    assert lm.phase(mk("booting")) is Phase.BOOTING
    assert lm.phase(mk("active")) is Phase.READY
    assert lm.phase(mk("unhealthy")) is Phase.FAILED       # INV-8
    assert lm.phase(mk("preempted")) is Phase.FAILED       # INV-8
    assert lm.phase(mk("terminating")) is Phase.GONE
    assert lm.phase(mk("terminated")) is Phase.GONE        # INV-8
    assert lm.phase(mk("mystery")) is Phase.BOOTING


def test_lambda_endpoint_is_ubuntu_on_22():
    lm = Lambda(LM_CFG)
    assert lm.endpoint(Machine("lambda", "i", "n", "active", raw={"ip": "5.6.7.8"})) == Endpoint("5.6.7.8", 22, "ubuntu")
    assert lm.endpoint(Machine("lambda", "i", "n", "booting", raw={"ip": None})) is None
    assert lm.endpoint(Machine("lambda", "i", "n", "booting", raw={"ip": ""})) is None
    assert lm.endpoint(Machine("lambda", "i", "n", "booting", raw={})) is None


def test_lambda_release_body_and_404():
    with fake_http({("POST", "/api/v1/instance-operations/terminate"): {"data": {"terminated_instances": [{"id": "i-1"}]}}}) as fake:
        assert Lambda(LM_CFG).release("i-1") is None
    c = fake.calls[0]
    assert c.method == "POST" and c.path == "/api/v1/instance-operations/terminate"
    assert c.body == {"instance_ids": ["i-1"]}
    nf = Err(404, {"error": {"code": "global/object-does-not-exist", "message": "gone"}})
    with fake_http({("POST", "/api/v1/instance-operations/terminate"): nf}):
        _raises(NotFound, Lambda(LM_CFG).release, "i-1")                     # INV-5


def test_lambda_list_owned_matches_only_ours():
    insts = [
        {"id": "a", "status": "active", "name": "whatever", "tags": [{"key": "podrun:owner", "value": "podrun"}]},
        {"id": "b", "status": "booting", "name": NAME_PREFIX + "123", "tags": []},
        {"id": "c", "status": "active", "name": "my-jupyter", "tags": [{"key": "team", "value": "ml"}]},
        {"id": "d", "status": "terminated", "name": NAME_PREFIX + "old", "tags": []},
        {"id": "e", "status": "terminating", "name": "x", "tags": [{"key": "podrun:owner", "value": "podrun"}]},
        {"id": "f", "status": "unhealthy", "name": "renamed", "tags": []},
        {"id": "g", "status": "active", "name": "not-ours", "tags": [{"key": "podrun:owner", "value": "bob"}]},
    ]
    with fake_http({("GET", "/api/v1/instances"): {"data": insts}}):
        found = Lambda(LM_CFG).list_owned(["f", "zzz"])
    assert {m.id for m in found} == {"a", "b", "f"}, "INV-4: tag, prefix, tracked; skip terminated/terminating"
    assert all(isinstance(m, Machine) for m in found)


def test_lambda_catalog_shape():
    with fake_http(LM_ROUTES):
        rows = {r["id"]: r for r in Lambda(LM_CFG).catalog()}
    assert rows["gpu_1x_a10"] == {"id": "gpu_1x_a10", "price_per_hour": 0.75, "gpus": 1, "vram_gb": None,
                                  "regions": ["us-west-1", "us-east-1", "europe-central-1"],
                                  "description": "A10 (24 GB)"}
    assert rows["gpu_8x_h100_sxm5"]["regions"] == [] and rows["gpu_8x_h100_sxm5"]["price_per_hour"] == 23.92


def test_lambda_every_request_has_user_agent_and_bearer():
    routes = {**LM_ROUTES, ("POST", "/api/v1/instance-operations/launch"): {"data": {"instance_ids": ["i"]}},
              ("GET", "/api/v1/instances/i"): {"data": {"id": "i", "status": "active"}},
              ("GET", "/api/v1/instances"): {"data": []},
              ("POST", "/api/v1/instance-operations/terminate"): {"data": {"terminated_instances": []}}}
    with fake_http(routes) as fake:
        lm = Lambda(LM_CFG)
        lm.preflight()
        o = lm.candidates(MachineReq(gpu="gpu_1x_a10"))[0]
        lm.acquire(o, name="podrun-x", tags=TAGS, env={}, user_data=None)
        lm.describe("i")
        lm.list_owned([])
        lm.release("i")
        lm.catalog()
    assert len(fake.calls) == 7
    for c in fake.calls:
        assert c.headers.get("User-agent", "").startswith("podrun/"), c.path
        assert c.headers["Authorization"] == "Bearer lm-key"


def test_runpod_rejects_a_key_that_is_not_a_key_without_a_round_trip():
    """A pasted command or an S3 key should fail locally with a readable
    reason, not as a bare 401 that looks like the key was revoked. The store
    prompt echoes nothing, so this is an easy way to lose an afternoon."""
    cmd = 'security add-generic-password -a "$USER" -s runpod-api-key -U -w'
    with fake_http({}) as fake:                      # any request would KeyError
        got = RunPod({**RP_CFG, "api_key": cmd}).preflight()
        assert not fake.calls, "must not spend a round trip on a malformed key"
    assert len(got) == 1 and "not look like a RunPod API key" in got[0], got
    assert "shell command" in got[0], got

    with fake_http({}):                              # 64 hex chars -> S3 hint
        got = RunPod({**RP_CFG, "api_key": "abcdef0123456789" * 4}).preflight()
    assert "S3 API key" in got[0], got

    # A well-formed key is not blocked locally; it reaches the API.
    with fake_http(RP_ROUTES):
        assert RunPod({**RP_CFG, "api_key": "rpa_" + "X" * 46}).preflight() == []


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok   {name}")
            except AssertionError as exc:
                failures += 1
                print(f"  FAIL {name}: {exc}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"  ERR  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{'FAILED' if failures else 'all passed'} ({failures} failure(s))")
    sys.exit(1 if failures else 0)
