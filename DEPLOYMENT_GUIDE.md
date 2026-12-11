# SmartEvac — Deployment Guide

## 1. Local Deployment

```powershell
git clone <repository-url>
cd SmartEvac
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On first launch, `core/data.py` initializes `data/smartevac.sqlite3` automatically (migrating `session_id` and `source` schema columns if an older database is present).

---

## 2. Streamlit Community Cloud Configuration

Verify the following settings before deploying `app.py`:

1. **Main file path**: `app.py`
2. **Python version**: Set **Python `3.14`** (must match `scikit-learn==1.9.1` binary wheel built with `ai_models/member1_anomaly/model/isolation_forest.joblib` — verify `.python-version` / Community Cloud Python selector is `3.14`!).
3. **Dependencies**: Managed strictly by pinned `requirements.txt`:
   - `streamlit==1.68.0`
   - `networkx==3.7`
   - `plotly==7.2.0`
   - `pandas==3.1.2`
   - `numpy==2.5.5`
   - `scikit-learn==1.9.1`
   - `joblib==1.6.0`
   - `paho-mqtt==2.2.0`
   - `pytest==9.2.0`
4. **Repository Hygiene**: Do **not** commit local SQLite databases (`data/*.sqlite3`), `.venv/`, `.env`, or `.streamlit/secrets.toml` (already ignored in `.gitignore`).
5. **Runtime Environment / Secrets (Optional for MQTT Hardware Testing)**:
   Configure via Streamlit Cloud Secrets (`SMARTEVAC_MQTT_HOST`, `SMARTEVAC_MQTT_PORT`, `SMARTEVAC_MQTT_USERNAME`, `SMARTEVAC_MQTT_PASSWORD`, `SMARTEVAC_MQTT_SENSOR_TOPIC`, `SMARTEVAC_MQTT_INDICATOR_TOPIC`) only if connecting an authorized broker. Keep Simulation as the default public demonstration mode.

---

## 3. Production & Public Demo Guidance

- **Multi-User Isolation**: Encourage public Cloud visitors to click **Initialize Demonstration (isolated fresh session)** so each browser session writes and reads under its own `session_id` without interfering with other active users or legacy unscoped records.
- **Storage Durability**: Streamlit Community Cloud restarts reset ephemeral local SQLite storage; configure an external managed database before any long-term field deployment.
- **Promotion Gate**: Keep production branch (`master`) protected by backup tag (`backup/pre-autonomous-baseline`); merge `feat/autonomous-qa-release` and push only after explicit team/project lead approval.
