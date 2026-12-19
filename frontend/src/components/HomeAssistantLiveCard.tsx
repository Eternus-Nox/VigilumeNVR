/**
 * Settings → Integrations: watch the cameras LIVE in Home Assistant.
 *
 * The MQTT card above puts every camera in Home Assistant as a device with
 * sensors and controls, but it cannot carry video: Home Assistant's MQTT
 * camera shows still images only. Live video comes from go2rtc's RTSP
 * restream instead, added in Home Assistant as one Generic Camera per camera.
 * Home Assistant then plays it through its own go2rtc (WebRTC), and the camera
 * is not asked for another stream — Home Assistant is one more consumer of the
 * session Vigilume already holds.
 *
 * This card only lists the addresses (GET /api/integrations/home-assistant/
 * streams, admin) with the server's LAN address filled in, so nothing has to
 * be typed by hand. The stream name is the camera's internal name, which can
 * differ from its display name — exactly the detail that goes wrong when
 * these are written out manually.
 */
import { useEffect, useState } from 'react';
import { api, type HomeAssistantStreams } from '../lib/api';
import SettingsDisclosure from './SettingsDisclosure';

type Load =
  | { kind: 'loading' }
  | { kind: 'ready'; data: HomeAssistantStreams }
  | { kind: 'error'; message: string };

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className="btn btn-sm"
      onClick={() =>
        void navigator.clipboard?.writeText(text).then(() => {
          setCopied(true);
          window.setTimeout(() => setCopied(false), 1500);
        })
      }
    >
      {copied ? 'Copied' : 'Copy'}
    </button>
  );
}

export default function HomeAssistantLiveCard() {
  const [load, setLoad] = useState<Load>({ kind: 'loading' });
  const [quality, setQuality] = useState<'sub' | 'main'>('main');

  useEffect(() => {
    let alive = true;
    api
      .homeAssistantStreams()
      .then((data) => alive && setLoad({ kind: 'ready', data }))
      .catch(
        (e) =>
          alive &&
          setLoad({ kind: 'error', message: e instanceof Error ? e.message : 'Could not load' }),
      );
    return () => {
      alive = false;
    };
  }, []);

  const badge =
    load.kind === 'ready'
      ? load.data.host
        ? `${load.data.cameras.length} camera${load.data.cameras.length === 1 ? '' : 's'}`
        : 'Address unknown'
      : load.kind === 'error'
        ? 'Unavailable'
        : '…';

  return (
    <SettingsDisclosure
      title="Live view in Home Assistant"
      badge={badge}
      tone={load.kind === 'ready' && !load.data.host ? 'warn' : 'muted'}
    >
      <p className="muted small">
        The MQTT card above adds each camera to Home Assistant with its sensors and controls, but
        Home Assistant&rsquo;s MQTT cameras only show still images. For live video, add each camera
        in Home Assistant as a <strong>Generic Camera</strong> pointed at Vigilume&rsquo;s RTSP
        stream below. Home Assistant plays it through its own go2rtc, and the camera itself is not
        asked for another stream.
      </p>
      <ol className="small ha-live-steps">
        <li>
          In Home Assistant: <strong>Settings → Devices &amp; services → Add integration →
          Generic Camera</strong>.
        </li>
        <li>
          Paste the camera&rsquo;s address into <strong>Stream source URL</strong>. Leave
          <strong> Still image URL</strong> empty — Home Assistant takes the picture from the
          stream.
        </li>
        <li>
          Set <strong>RTSP transport protocol</strong> to <strong>TCP</strong>, then confirm the
          preview and name the camera.
        </li>
      </ol>

      {load.kind === 'loading' && <p className="muted small">Loading…</p>}
      {load.kind === 'error' && <p className="form-error">{load.message}</p>}
      {load.kind === 'ready' && !load.data.host && (
        <p className="form-error">
          Vigilume does not know the address other devices reach it on. Open this page using the
          server&rsquo;s IP address (for example http://192.168.1.10:8080), or set
          VIGILUME_RTSP_HOST in the stack&rsquo;s environment.
        </p>
      )}
      {load.kind === 'ready' && load.data.host && (
        <>
          <div className="seg ha-live-quality" role="group" aria-label="Stream">
            <button
              type="button"
              aria-pressed={quality === 'main'}
              className={`seg-btn${quality === 'main' ? ' seg-on' : ''}`}
              onClick={() => setQuality('main')}
            >
              Full quality
            </button>
            <button
              type="button"
              aria-pressed={quality === 'sub'}
              className={`seg-btn${quality === 'sub' ? ' seg-on' : ''}`}
              onClick={() => setQuality('sub')}
            >
              Low-res
            </button>
          </div>
          <p className="control-hint">
            {quality === 'main'
              ? 'The recorded stream, at the resolution set under Video quality. Best for one camera at a time.'
              : 'The small substream live tiles use. Lighter for a dashboard showing many cameras at once.'}
          </p>
          <ul className="ha-live-list">
            {load.data.cameras.map((cam) => {
              const url = quality === 'main' ? cam.main_url : cam.sub_url;
              return (
                <li key={cam.name}>
                  <div className="ha-live-name">
                    <strong>{cam.friendly_name}</strong>
                    {cam.private && <span className="muted small"> · Privacy Mode — no stream until it is turned off</span>}
                    {cam.doorbell && quality === 'sub' && (
                      <span className="muted small"> · doorbell: same as full quality</span>
                    )}
                  </div>
                  {url && (
                    <div className="ha-live-url">
                      <code className="mono">{url}</code>
                      <CopyButton text={url} />
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
          <p className="control-hint">
            These addresses need no password, like the rest of the RTSP restream on port{' '}
            {load.data.port}: anything on your network can open them. Keep that port off the
            internet.
          </p>
        </>
      )}
    </SettingsDisclosure>
  );
}
