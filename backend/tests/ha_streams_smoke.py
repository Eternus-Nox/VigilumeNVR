"""Smoke suite for GET /api/integrations/home-assistant/streams.

Home Assistant cannot show live video from the MQTT integration (its MQTT
camera is still images only), so the cameras are added to it as Generic
Camera entities pointed at go2rtc's RTSP restream. This route hands the
operator those addresses:

  - one main and one low-res RTSP URL per camera, on port 8554, with the
    server's LAN address filled in (VIGILUME_RTSP_HOST, else the WebRTC host
    derivation, else the private IP the request came in on)
  - a doorbell is flagged (its low-res stream is its main stream)
  - a camera in Privacy Mode is flagged (it has no stream while private)
  - no address is invented when none is known
  - admin only

Usage: python backend/tests/ha_streams_smoke.py  (needs backend deps)
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

BACKEND = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, BACKEND)

for i in (1, 2, 3):
    for suffix in ("NAME", "IP", "USER", "PASS", "MODEL", "FRIENDLY"):
        os.environ.pop(f"CAM{i}_{suffix}", None)
for key in ("VIGILUME_RTSP_HOST", "VIGILUME_RTSP_PORT", "VIGILUME_WEBRTC_HOST",
            "SENTINEL_WEBRTC_HOST"):
    os.environ.pop(key, None)
os.environ["ADMIN_PASSWORD"] = "test-password"
os.environ["PUBLIC_URL"] = ""
os.environ["GO2RTC_URL"] = "http://127.0.0.1:1"
TMP = Path(tempfile.mkdtemp(prefix="vigilume-hastreams-smoke-"))
os.environ["DATA_DIR"] = str(TMP / "data")
os.environ["MEDIA_DIR"] = str(TMP / "media")
os.environ["GO2RTC_CONFIG_DIR"] = str(TMP / "go2rtc-config")

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Config  # noqa: E402
from app.db import Database  # noqa: E402

PASS = 0


def check(cond: bool, msg: str) -> None:
    global PASS
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)
    PASS += 1
    print(f"  ok: {msg}")


async def seed() -> None:
    cfg = Config()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.db_path)
    await db.connect()
    now = time.time()
    for name, friendly, model in (("driveway_front", "Driveway Front", "IP5M-T1277EW-AI"),
                                  ("anthony_bedroom", "Anthonys Bedroom", "IP4M-1041B"),
                                  ("front_door", "Front Door", "AD410")):
        await db.conn.execute(
            "INSERT INTO cameras (name, friendly_name, model, ip, username, password,"
            " created_at) VALUES (?,?,?,?,?,?,?)",
            (name, friendly, model, "192.0.2.9", "u", "p", now),
        )
    await db.conn.commit()
    await db.close()


def main() -> None:
    asyncio.run(seed())
    from app.main import app
    from app.native import streams

    with TestClient(app, base_url="http://192.168.1.253:8080") as client:
        token = client.post("/api/auth/login", json={"password": "test-password"}).json()["token"]
        h = {"Authorization": f"Bearer {token}"}
        streams._observed_host = None
        saved_auto = streams._auto_lan_ipv4
        streams._auto_lan_ipv4 = lambda: None
        try:
            print("addresses")
            r = client.get("/api/integrations/home-assistant/streams", headers=h)
            check(r.status_code == 200, f"admin can read it ({r.status_code})")
            body = r.json()
            check(body["host"] == "192.168.1.253" and body["port"] == 8554,
                  f"the LAN address the page was reached on, port 8554 ({body['host']}:{body['port']})")
            cams = {c["name"]: c for c in body["cameras"]}
            check(set(cams) == {"driveway_front", "anthony_bedroom", "front_door"}, "every camera")
            check(cams["anthony_bedroom"]["main_url"] == "rtsp://192.168.1.253:8554/anthony_bedroom",
                  "main URL is the go2rtc stream named after the camera")
            check(cams["anthony_bedroom"]["sub_url"] == "rtsp://192.168.1.253:8554/anthony_bedroom_sub",
                  "low-res URL is its _sub stream")
            check(cams["anthony_bedroom"]["friendly_name"] == "Anthonys Bedroom",
                  "with the display name, which can differ from the stream name")
            check(cams["front_door"]["doorbell"] and not cams["driveway_front"]["doorbell"],
                  "the doorbell is flagged")
            check([c["friendly_name"] for c in body["cameras"]]
                  == ["Anthonys Bedroom", "Driveway Front", "Front Door"],
                  "sorted by display name")

            print("host precedence")
            os.environ["VIGILUME_WEBRTC_HOST"] = "10.0.0.5"
            body = client.get("/api/integrations/home-assistant/streams", headers=h).json()
            check(body["host"] == "10.0.0.5" and body["host_source"] == "env",
                  "the configured WebRTC host wins over the request's")
            os.environ["VIGILUME_RTSP_HOST"] = "nvr.lan"
            os.environ["VIGILUME_RTSP_PORT"] = "18554"
            body = client.get("/api/integrations/home-assistant/streams", headers=h).json()
            check(body["cameras"][0]["main_url"].startswith("rtsp://nvr.lan:18554/"),
                  "VIGILUME_RTSP_HOST / _PORT override both")
            for key in ("VIGILUME_RTSP_HOST", "VIGILUME_RTSP_PORT", "VIGILUME_WEBRTC_HOST"):
                os.environ.pop(key, None)

            # The earlier requests TAUGHT the server its LAN address (a LAN
            # client's Host header — native/streams.note_observed_host), which
            # is the intended behaviour; forget it to test the empty case.
            streams._observed_host = None
            body = client.get("/api/integrations/home-assistant/streams",
                              headers={**h, "Host": "nvr.example.com"}).json()
            check(body["host"] is None and body["cameras"][0]["main_url"] is None,
                  "no address is invented when none is known (reached by a public name)")

            print("privacy")
            app.state.private_cameras = frozenset({"driveway_front"})
            body = client.get("/api/integrations/home-assistant/streams", headers=h).json()
            cams = {c["name"]: c for c in body["cameras"]}
            check(cams["driveway_front"]["private"] and not cams["front_door"]["private"],
                  "a camera in Privacy Mode is flagged")
            app.state.private_cameras = frozenset()

            print("admin only")
            client.post("/api/users", headers=h, json={
                "username": "viewer1", "password": "password12", "role": "viewer"})
            vt = client.post("/api/auth/login", json={
                "username": "viewer1", "password": "password12"}).json().get("token")
            r = client.get("/api/integrations/home-assistant/streams",
                           headers={"Authorization": f"Bearer {vt}"})
            check(r.status_code == 403, f"a viewer is refused ({r.status_code})")
            check(client.get("/api/integrations/home-assistant/streams").status_code == 401,
                  "no token is refused")
        finally:
            streams._auto_lan_ipv4 = saved_auto

    print(f"\nALL {PASS} CHECKS PASSED (Home Assistant stream addresses)")


if __name__ == "__main__":
    main()
