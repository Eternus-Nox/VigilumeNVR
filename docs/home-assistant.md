# Home Assistant (MQTT auto-discovery)

Vigilume can **publish** to your MQTT broker so your cameras and detections show up
in Home Assistant automatically, with no manual YAML. This is a one-way, opt-in
bridge: Vigilume is an MQTT *client* that publishes state and HA MQTT
**auto-discovery** config. It is **unrelated** to the old inbound Frigate→MQTT
event feed that was removed in the standalone rewrite — nothing here makes Vigilume
depend on a broker; if the broker is down Vigilume keeps running normally.

## Point Vigilume at your broker

1. In Home Assistant, make sure the **MQTT integration** is set up (Settings →
   Devices & Services → MQTT) and pointed at your broker (e.g. Mosquitto at
   `192.168.1.10`, user `homeassistant`).
2. In Vigilume: **Settings → System → Home Assistant / MQTT** (or `PUT /api/settings`):

   | Field | Example | Meaning |
   |-------|---------|---------|
   | `enabled` | `true` | Turn the publisher on |
   | `host` | `192.168.1.10` | Broker hostname/IP |
   | `port` | `1883` | Broker port |
   | `username` | `homeassistant` | Broker user (blank = anonymous) |
   | `password` | `••••` | Broker password |
   | `discovery_prefix` | `homeassistant` | HA discovery prefix (match your MQTT integration) |
   | `base_topic` | `vigilume` | Root topic for all Vigilume state/command topics |

3. Save. The publisher connects immediately (no app restart) and HA discovers the
   entities within a few seconds. **Changing any MQTT field restarts the publisher**
   live. Use **Test connection** (`POST /api/integrations/mqtt/test`) to verify the
   broker/credentials before or after saving — it returns `{ok, detail}`
   (connected / authentication failed / unreachable).

## What appears in Home Assistant

Vigilume registers **one HA device per camera**, all grouped under a **"Vigilume NVR"**
bridge device (`via_device`). Per camera you get:

- **`binary_sensor` per tracked label** (from the camera's detect-objects list) — ON
  while that label is actively in frame (from the engine's live count / event
  new‥end), OFF once it clears. `device_class` is **`occupancy`** for person/cat/dog
  and **`motion`** for everything else.
- **`binary_sensor` "Connectivity"** (`device_class: connectivity`) — driven by
  Vigilume's camera reachability probe (the same `camera_status` the UI uses).
- **`sensor` "Last event"** — state is the last label; JSON attributes carry
  `count`, `score`, `started`, `ended`, and `snapshot_url`.
- **`image` "Last snapshot"** (only when a **Public URL** is configured in Settings →
  System) — HA fetches the annotated event snapshot from `snapshot_url`. We publish a
  **URL** (`url_topic`), **not** raw image bytes, so nothing large ever crosses the
  broker.

### Two-way controls (capability-gated)

For cameras whose capabilities include them, Vigilume also exposes controls that call
the **same** device paths the Vigilume UI uses:

- **IR night vision** — a `switch` (ON/OFF) — cameras with `ir`.
- **Spotlight** — a `switch` (ON/OFF) — cameras with `white_light` (the EW turrets).
- **Siren** — a `button` — cameras with `siren` (the AD410 doorbell; plays the
  generated alarm tone via `audio.cgi`).

Switch state is echoed back after a successful command. Device control is best-effort:
if a camera is unreachable the command is logged and dropped — it never affects the
MQTT connection.

## Topics & availability

All topics live under your `base_topic` (default `vigilume`):

> **Upgrading from a build that defaulted to `sentinel`?** Nothing to do. Your
> stored setting wins over the default — the settings store merges what you saved
> *over* the shipped defaults and never writes the defaults back — so a system
> that was already publishing keeps the `base_topic` it has. `vigilume` is the
> default for **new** installs only.
>
> Changing `base_topic` deliberately is a bigger step than it looks: it is part of
> every topic *and* of every Home Assistant `unique_id`. Home Assistant will not
> rename your entities — it will discover a whole second set under the new IDs and
> leave the old ones behind as unavailable, breaking any automation that names
> them. If you are pointing an existing Home Assistant at a fresh Vigilume install,
> set `base_topic` back to `sentinel` to keep your existing entities.

```
vigilume/status                       availability (retained; "online" on connect,
                                      "offline" via Last-Will on disconnect/crash)
vigilume/<cam>/<label>/state          per-label binary_sensor  (ON/OFF, retained)
vigilume/<cam>/connectivity/state     camera reachability      (ON/OFF, retained)
vigilume/<cam>/last_event/state       last event label         (retained)
vigilume/<cam>/last_event/attributes  last event JSON attrs    (retained)
vigilume/<cam>/image/url              annotated snapshot URL   (retained)
vigilume/<cam>/{ir,spotlight}/state   two-way switch state echo (retained)
vigilume/<cam>/{ir,spotlight}/set     two-way switch command   (subscribed)
vigilume/<cam>/siren/set              two-way siren button      (subscribed)
```

Discovery config is published (retained) under
`<discovery_prefix>/<component>/<base_topic>_<cam>_<slug>/config` with **stable
`unique_id`s**, so HA keeps the same entities across restarts. State topics are
retained, so HA restores the last known state after an HA or broker restart. The
Last-Will means HA marks all Vigilume entities *unavailable* if Vigilume crashes or
loses the broker.

## Live video in Home Assistant

The MQTT entities above have no video: Home Assistant's MQTT camera is still images
only. Live video comes from go2rtc's **RTSP restream**, which the stack already
publishes on port **8554**, added in Home Assistant as one **Generic Camera** per
camera:

```
rtsp://<vigilume-lan-ip>:8554/<camera>        full quality (the recorded stream)
rtsp://<vigilume-lan-ip>:8554/<camera>_sub    low-res substream (lighter dashboards)
```

`<camera>` is the camera's internal name, which can differ from its display name
(a camera shown as "Anthonys Bedroom" can be `anthony_bedroom`). **Settings →
Integrations → Live view in Home Assistant** lists every camera's exact addresses
with the server's LAN address filled in, and a Copy button for each.

In Home Assistant: **Settings → Devices & services → Add integration → Generic
Camera**. Paste the address into **Stream source URL**, leave **Still image URL**
empty (Home Assistant takes the picture from the stream), set **RTSP transport
protocol** to **TCP**, confirm the preview and name it. Home Assistant 2024.11 and
later plays it over WebRTC through its own built-in go2rtc, so it is near real time.

Why through Vigilume rather than straight from the camera: Home Assistant becomes
one more consumer of the session go2rtc already holds, so the camera is not asked
for another stream. That matters most for the AD410 doorbell, whose two-way talk
needs a free session (its `_sub` is its main stream, for the same reason).

- A camera in **Privacy Mode** has no stream until it leaves it, so Home Assistant
  shows it unavailable meanwhile.
- The restream needs **no password**, like the rest of port 8554: anything on the
  LAN can open it. Keep 8554 off the internet.
- The address comes from `VIGILUME_RTSP_HOST` if set, else the same LAN address
  WebRTC uses (`VIGILUME_WEBRTC_HOST`, a Public URL IP, or the address learned from
  a LAN client), else the address the settings page was opened on.
  `VIGILUME_RTSP_PORT` changes the port shown, for a stack that publishes 8554
  elsewhere.

## Notes & limits

- **Resilience:** a down/unreachable broker never crashes Vigilume — the publisher
  logs and reconnects with capped backoff. Detection, recording, and the UI are
  unaffected.
- **Camera add/remove:** new or deleted cameras appear in HA after the next publisher
  reconnect (e.g. after saving MQTT settings, or an HA/broker restart).
- **Snapshots in HA** require **Settings → System → Public URL** to be set and
  reachable from your HA host (the snapshot URL carries a short-lived media token).
- **`aiomqtt`** is imported lazily; the integration is only active when enabled, and
  the rest of Vigilume runs fine without it.
