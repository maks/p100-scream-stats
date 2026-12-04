# p100-scream-stats

Live stats dashboard for the P100-scream (ink2) engine. Polls the engine's
`/metrics` endpoint (Prometheus text format, llama-server metric names) and
serves a small auto-refreshing page.

## Features

- Current generation / prefill t/s (5 s window) and since-start averages
- Engine status (IDLE / BUSY / OFFLINE)
- Totals: prompt tokens, cached tokens, predicted tokens, drafted/accepted,
  loop turns/dropped
- 10-minute rolling graph of generation and prefill t/s
- System stats: CPU %, RAM used/total, GPU %, GPU VRAM used/total (via /proc and nvidia-smi)
- JSON API: `/api/stats` and `/api/history`

## Run

Stdlib only, Python 3.

```sh
python3 app.py [--port 9090] [--metrics http://127.0.0.1:8080/metrics]
```

Then open http://127.0.0.1:9090/ (page refreshes every second).

## systemd service

The app can run as a user service that starts on boot. The unit lives in
`systemd/p100-scream-stats.service`; it runs
`python3 app.py --port 9090 --metrics http://127.0.0.1:8080/metrics` with
`Restart=always` (5 s backoff).

```sh
mkdir -p ~/.config/systemd/user
cp systemd/p100-scream-stats.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now p100-scream-stats.service
loginctl enable-linger "$USER"   # start without an active login session
```

Logs: `journalctl --user -u p100-scream-stats.service`.

Notes:

- It is a **user** service, not a system service. System-level units need
  sudo; if you want one (like `ink2.service` in the Scream-P100 repo), copy
  the unit to `/etc/systemd/system/` and run `sudo systemctl enable --now
  p100-scream-stats.service`.
- The service depends on the ink2 engine being up (it polls
  `127.0.0.1:8080/metrics`). If the engine is not running, the page shows
  OFFLINE but keeps retrying — it does not crash.
- `loginctl enable-linger` is required for the service to start on boot
  without an active login session.
