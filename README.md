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
- JSON API: `/api/stats` and `/api/history`

## Run

Stdlib only, Python 3.

```sh
python3 app.py [--port 9090] [--metrics http://127.0.0.1:8080/metrics]
```

Then open http://127.0.0.1:9090/ (page refreshes every second).
