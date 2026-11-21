# Demo

No third-party video or media is needed or included: all screenshots in `docs/images/` are generated from the running
application by `scripts/capture_screenshots.py` (project-generated, MIT).

## Live demo in 4 commands

```bash
make setup data train     # ~6 min on a laptop
make run                  # replays ~3000 live events through the full pipeline into SQLite
make api                  # terminal 2: http://127.0.0.1:8000/docs
make dashboard            # terminal 3: http://localhost:8501
```

PowerShell: `./tasks.ps1 setup; ./tasks.ps1 data; ./tasks.ps1 train; ./tasks.ps1 run`, then `./tasks.ps1 api` and
`./tasks.ps1 dashboard` in separate terminals.

For a continuously updating demo, use `make run-live` (real-time stream at `events_per_second`) and switch on
*Auto-refresh* in the dashboard sidebar.

## Regenerate screenshots

```bash
pip install playwright && python -m playwright install chromium
make run && make screenshots
```

## Record a GIF / video of your own run

* **Windows:** Win + G (Xbox Game Bar) → record the browser window; convert with
  `ffmpeg -i demo.mp4 -vf "fps=10,scale=1200:-1" docs/images/demo.gif`.
* **macOS:** ⌘⇧5 → record selected portion. **Linux:** OBS Studio or Peek.

Suggested script (60 s): Today page → explain the recommendation (risk, confidence, interval) → Explainability tab
(SHAP + counterfactual) → Model Monitoring (calibration, ACI coverage, drift) → Decision History (open a decision,
verify the audit chain).

## API walkthrough

```bash
curl -s localhost:8000/api/v1/health | jq
curl -s -X POST localhost:8000/api/v1/decision -H 'Content-Type: application/json' \
     -d '{"meter_id":"meter-001"}' | jq '{decision,recommended_action,risk_score,confidence,reasoning}'
curl -s localhost:8000/api/v1/decisions?limit=3 | jq
curl -s localhost:8000/api/v1/audit/verify
```
