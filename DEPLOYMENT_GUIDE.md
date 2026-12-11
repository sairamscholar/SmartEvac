# SmartEvac — Deployment Guide

## 1. Local Deployment

```powershell
git clone <repository-url>
cd SmartEvac
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On first launch, `core/data.py` initializes `data/smartevac.sqlite3` cleanly (automatically migrating `source` and `session_id` columns if upgrading an older DB).

---

## 2. Streamlit Community Cloud Configuration (Critical Python 3.14 Note)

> **IMPORTANT:** Streamlit Community Cloud ignores `runtime.txt` and `.python-version` files. You **must** choose **Python 3.14** inside the Streamlit Community Cloud deployment UI (`Advanced settings... -> Python version`). Using Python 3.12 or 3.13 with a serialized `scikit-learn==1.9.1` model mismatch triggers `Member1AnomalyDetector`'s safe fallback (`FALLBACK` status) rather than `PRIMARY` inference.

1. **Main file path**: `app.py`
2. **Python version (Advanced settings)**: **`3.14`** (supported on Community Cloud and verified reproducibly in a clean Python `3.14.6` virtual environment).
3. **Pinned Dependencies (`requirements.txt`)**:
   - `streamlit==1.68.0`, `networkx==3.7`, `plotly==7.2.0`, `pandas==3.1.2`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `paho-mqtt==2.2.0`, `pytest==9.2.0`
4. **Security & Secrets Hygiene**:
   - Recommended public Cloud secret/env setting to lock down unauthenticated MQTT connect/disconnect controls:
     ```toml
     SMARTEVAC_ALLOW_PUBLIC_HARDWARE_CONTROLS = "false"
     ```
   - Never commit `data/*.sqlite3`, `.env`, `.venv/`, or `.streamlit/secrets.toml` (all ignored in `.gitignore`).
   - If wiring an authenticated remote MQTT broker over TLS (`8883`), `core/hardware.py` enables `tls_set()` automatically when `SMARTEVAC_MQTT_PORT = "8883"`.

---

## 3. Public Demonstration & Release Promotion

- Public visitors should click **Initialize Demonstration (isolated fresh session)** so concurrent browsers maintain isolated `session_id`-scoped SIMULATION telemetry without polluting one another or erasing historical database logs.
- Keep `master` protected by tag `backup/pre-autonomous-baseline`; merge `feat/autonomous-qa-release` and push only after explicit project lead sign-off.
