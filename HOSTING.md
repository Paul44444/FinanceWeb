# Hosting

The React frontend runs on Vercel. The Python backend runs on this computer at
`127.0.0.1:8001` and is exposed through a Cloudflare Quick Tunnel.

The frontend reads the current public backend address from
`public/backend.json`. Two user-level systemd services keep the backend and the
tunnel running. When the tunnel restarts, its new address is committed to
GitHub and the Vercel production deployment is updated automatically.

```bash
systemctl --user status finance1-backend finance1-quick-tunnel
journalctl --user -u finance1-quick-tunnel -f
```

The computer must remain awake, connected to the internet, and logged in. A
Quick Tunnel is public and unauthenticated, and its address changes after a
restart.

## Order book recorder

`finance1-recorder.service` records every public Bitstamp BTC/EUR order event
to `~/finance1-orderbook/` (outside the repository). It is separate from the
backend, so restarting the backend does not interrupt the archive. Recording
pauses when less than 50 GB of disk space is free, checked every hour.

```bash
systemctl --user status finance1-recorder
python -m unittest discover tests
# Refresh the backtest stored with the page (shown when this computer is off):
python -m backend.market_making --hours 12 > public/market-making-report.json
```
