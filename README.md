# Deep Reinforcement Learning-Based Dynamic VM Scheduling Algorithm for Energy-Efficient Cloud Datacenters

An autonomous **Action-Masked PPO (`MaskablePPO`)** cloud resource scheduler coupled with **`SPECpower_ssj2008`** datacenter physics, **CloudSimPlus 7.3.0** ZeroMQ IPC simulation, and a **real-time FastAPI + WebSocket telemetry dashboard**.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-SB3%20MaskablePPO-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Vite](https://img.shields.io/badge/Vite-6.0-646CFF?style=flat-square&logo=vite&logoColor=white)](https://vitejs.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-4.0-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Chart.js](https://img.shields.io/badge/Chart.js-4.4-FF6384?style=flat-square&logo=chartdotjs&logoColor=white)](https://www.chartjs.org/)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![CloudSimPlus](https://img.shields.io/badge/CloudSimPlus-7.3.0%20(JDK%2017)-ED8B00?style=flat-square&logo=openjdk&logoColor=white)](https://cloudsimplus.org/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=flat-square&logo=vercel&logoColor=white)](https://deep-reinforcement-learning-based-d.vercel.app)
[![Backend API](https://img.shields.io/badge/Backend%20API-Render%20Swagger-46E3B7?style=flat-square&logo=render&logoColor=black)](https://drl-cloudsim-backend.onrender.com/docs)

**Live Deployments:**
- **Frontend Dashboard:** https://deep-reinforcement-learning-based-d.vercel.app
- **Backend API & Swagger Docs:** https://drl-cloudsim-backend.onrender.com/docs

---

## System Architecture

```mermaid
flowchart LR
    UI["Vercel Frontend<br/>Vite + Tailwind v4 + Chart.js"] <-->|"HTTPS REST + WSS /ws/telemetry"| API["FastAPI Gateway (Render)<br/>web_backend/server.py"]
    API -->|"40-D State Vector"| AGENT["PyTorch MaskablePPO Agent<br/>95% RAM Action-Masking Layer"]
    AGENT -->|"20-VM Target Host Vector"| RUNNER["SimulationRunner<br/>Cooldown & Cap Guard"]
    RUNNER -->|"Default Live Engine"| PY["Python SPECpower_ssj2008<br/>datacenter_physics.py"]
    RUNNER -.->|"Optional ZeroMQ IPC (tcp://*:5555)"| JAVA["Java CloudSimPlus 7.3.0<br/>CloudSimEnvServer.java"]
```

### Key Highlights & Problem Solved

- **Eliminating Datacenter Idle Power Waste:** Unconsolidated cloud hosts consume **~65% of peak power at low or idle load**, burning energy even when serving few VMs. By packing workloads onto high-capacity Rack A nodes and transitioning empty hosts to `SLEEPING` (`0.0 W`), `MaskablePPO` cuts cluster draw from `~1165 W` down to **`~753–830 W`** (**27–32% reduction vs. heuristics**, **34–40% vs. the 1250 W static baseline**).
- **Zero Memory-Overcommit Crashes via 95% RAM Action Masking:** Unmasked DRL agents frequently trigger invalid allocations (`3939.8` migrations and `21x` composite cost surge in Phase 5 ablation). Our action-masking layer zeros out selection probabilities for hosts at `>= 95%` RAM prior to categorical sampling, paired with a **safe fallback guard** that wakes the lowest-load sleeping host (or queues safely) if all active nodes saturate.
- **Replacing Static Threshold Heuristics:** Classical policies (`MMT`, `Local Regression`, `Power-Spread`) rely on fixed CPU thresholds that either scatter VMs across all 10 hosts (`10/0` Active/Sleep) or thrash migrations during workload surges.
- **Hybrid JVM / Free-Tier Cloud Execution:** Runs natively against **CloudSimPlus 7.3.0** over ZeroMQ (`tcp://127.0.0.1:5555`) when the JVM engine is active, or falls back seamlessly to the in-process **`SPECpower_ssj2008`** physics simulator on single-container cloud tiers.

---

## Core Technical Design & Engineering

### 1. MDP Formulation

#### Cluster Topology (10 Heterogeneous Hosts, 20 Heterogeneous VMs)
| Tier / Spec | Count | CPU Cores & MIPS | RAM | SPECpower Idle → Max |
|---|---:|---|---|---|
| **Rack A — Type A** (`Host-00`–`Host-04`) | 5 | 4 PEs × 2,500 MIPS (`10,000 MIPS`) | 16,384 MB | `93.7 W` → `250.0 W` |
| **Rack B — Type B** (`Host-05`–`Host-09`) | 5 | 2 PEs × 3,000 MIPS (`6,000 MIPS`) | 8,192 MB | `66.0 W` → `180.0 W` |
| **Workload VMs** (`VM-00`–`VM-19`) | 20 | 8 Small (`1,000 MIPS`, 2 GB), 8 Medium (`2,400 MIPS`, 4 GB), 4 Large (`4,000 MIPS`, 4 GB) | 64 GB Total | Dynamic sinusoidal / surge / stochastic / trace |

#### 40-D Normalized Observation Space $S_t \in [0.0, 1.0]^{40}$
- `obs[0..9]` — **Host CPU Utilization** across `Host-00`–`Host-09`
- `obs[10..19]` — **Host RAM Utilization** across `Host-00`–`Host-09` *(95% action-mask target)*
- `obs[20..29]` — **Host Network Bandwidth Utilization** across `Host-00`–`Host-09`
- `obs[30..39]` — **Host Task Queue Load Ratio** (`assigned_vms / 20`) across `Host-00`–`Host-09`

#### Action Space & 95% RAM Safe Fallback Guard
- **Action Space:** `MultiDiscrete([10] * 20)` selecting target host `0..9` for each of the 20 VMs.
- **Masking Rule:** Any host $h$ with $\text{RAM}_h \ge 0.95$ receives mask bit `0`, forcing softmax probability $p(\text{host}=h) = 0.0$.
- **Safe Fallback Guard:** In [`web_backend/model_service.py`](web_backend/model_service.py) and [`python_agent/env/cloudsim_env.py`](python_agent/env/cloudsim_env.py), if all active hosts exceed `95%` RAM simultaneously, the guard wakes the lowest-utilization sleeping host (or routes to `argmin(ram + 0.25 * queue)` if all 10 hosts are saturated) so logits never collapse to `NaN`.

#### Multi-Objective Reward Function
Defined in [`web_backend/datacenter_physics.py`](web_backend/datacenter_physics.py):

$$R_t = -\left(\alpha_{\text{power}} \cdot P_t + \beta_{\text{sla}} \cdot \text{SLA}_t + \gamma_{\text{mig}} \cdot M_t + \delta_{\text{host}} \cdot H_{\text{active}, t}\right)$$

| Coefficient | Value | Role |
|---|---:|---|
| `ALPHA_POWER` | `0.005` | Penalizes total instantaneous cluster power draw $P_t$ (Watts) |
| `BETA_SLA` | `2.5` | Penalizes hosts breaching the `90%` CPU SLA throttling threshold |
| `GAMMA_MIGRATION` | `1.2` | Penalizes live VM migration overhead $M_t$ per step |
| `DELTA_ACTIVE_HOST` | `0.35` | Penalizes keeping underutilized physical hosts powered on |

### 2. Anti-Thrashing & Stabilization

- **4-Step Per-VM Migration Cooldown (`MIGRATION_COOLDOWN_STEPS = 4`):** Non-emergency migrations (`CPU < 90%` and `RAM < 95%`) are skipped if `current_step - vm_last_migration_step[vm] < 4`.
- **2-VM/Tick Non-Emergency Cap (`MAX_NON_EMERGENCY_MIGRATIONS_PER_STEP = 2`):** Bounds routine consolidation churn to at most 2 VMs per simulation tick while permitting immediate emergency offload on SLA or RAM saturation.
- **Immediate `SLEEPING` (`0.0 W`) Transition:** As soon as consolidation drains a host to `0` VMs, its state switches to `SLEEPING` and power draw drops to `0.0 W`.

### 3. Platform Capabilities

- **Live Datacenter Canvas:** 4 KPI cards (Power & % saved, Energy & EDP, SLA Violation %, VM Migrations & Active/Sleep ratio), expandable 10-host status table (`ACTIVE`, `RAM-MASKED ≥95%`, `SLA-THROTTLED`, `SLEEPING`), and a 20-VM allocation matrix pulsing on `from Host-X → Host-Y` transitions.
- **60-Step Rolling Telemetry:** Smooth gradient area chart comparing active scheduler power against the `1250 W` static baseline with optional live heuristic overlay (`MMT`, `Local Regression`, `Power-Spread`), plus a 4-metric grouped host bar chart.
- **Single-Step 40-D Inference Inspector:** Modal running `POST /api/inference` on the live state vector, displaying forward-pass latency (ms), per-host 95% RAM masks, 40-D telemetry slices, safe fallback status, and per-VM softmax probabilities.
- **Custom Workload Trace Engine:** Drag-and-drop `.csv` / `.json` trace uploader (`POST /api/upload-trace`) validated and registered for both live simulation and comparative benchmarking.
- **Comparative Benchmark Suite & Export:** Side-by-side multi-metric charts and summary table across all 4 algorithms with one-click CSV export.
- **TensorBoard Training Convergence:** 100 logged evaluation points extracted from [`logs/tensorboard/MaskablePPO_5`](logs/tensorboard/MaskablePPO_5) into [`web_backend/training_history.json`](web_backend/training_history.json).

---

## Verified Benchmark Results (60 Steps per Policy, Seed 42)

Evaluated across identical deterministic traces via `POST /api/benchmark`:

### Sinusoidal Wave (`sinusoidal`)
| Algorithm | Avg Power | Energy (kWh) | EDP (MJ·s) | VM Migrations | SLA % | Active / Sleep | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MaskablePPO (Ours)** | **811.44 W** | **0.13524** | **4.8768** | **5** | **0.000%** | **5.1 / 4.9** | **-5.931** |
| MMT | 1117.34 W | 0.18622 | 6.7152 | 76 | 0.000% | 9.4 / 0.6 | -10.403 |
| Local Regression (LR) | 1166.51 W | 0.19442 | 7.0107 | 62 | 0.000% | 10.0 / 0.0 | -10.573 |
| Power-Spread | 1165.62 W | 0.19427 | 7.0054 | 46 | 0.000% | 10.0 / 0.0 | -10.248 |

### Sudden Traffic Surge (`surge`)
| Algorithm | Avg Power | Energy (kWh) | EDP (MJ·s) | VM Migrations | SLA % | Active / Sleep | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MaskablePPO (Ours)** | **758.44 W** | **0.12641** | **4.5582** | **5** | **0.000%** | **5.1 / 4.9** | **-5.666** |
| MMT | 1084.03 W | 0.18067 | 6.5150 | 88 | 0.000% | 9.7 / 0.3 | -10.564 |
| Local Regression (LR) | 1107.34 W | 0.18456 | 6.6551 | 56 | 0.000% | 10.0 / 0.0 | -10.157 |
| Power-Spread | 1108.74 W | 0.18479 | 6.6635 | 23 | 0.000% | 10.0 / 0.0 | -9.504 |

### Stochastic Noise (`stochastic`)
| Algorithm | Avg Power | Energy (kWh) | EDP (MJ·s) | VM Migrations | SLA % | Active / Sleep | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MaskablePPO (Ours)** | **829.84 W** | **0.13831** | **4.9874** | **5** | **0.000%** | **5.1 / 4.9** | **-6.023** |
| MMT | 1120.50 W | 0.18675 | 6.7342 | 55 | 0.000% | 9.2 / 0.8 | -9.917 |
| Local Regression (LR) | 1187.63 W | 0.19794 | 7.1377 | 80 | 0.000% | 10.0 / 0.0 | -11.038 |
| Power-Spread | 1183.59 W | 0.19727 | 7.1134 | 49 | 0.000% | 10.0 / 0.0 | -10.398 |

### Continuous Linear Ramp (`linear`)
| Algorithm | Avg Power | Energy (kWh) | EDP (MJ·s) | VM Migrations | SLA % | Active / Sleep | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MaskablePPO (Ours)** | **753.24 W** | **0.12554** | **4.5270** | **5** | **0.000%** | **5.1 / 4.9** | **-5.640** |
| MMT | 1022.28 W | 0.17038 | 6.1439 | 22 | 0.000% | 9.1 / 0.9 | -8.748 |
| Local Regression (LR) | 1103.14 W | 0.18386 | 6.6299 | 36 | 0.000% | 10.0 / 0.0 | -9.736 |
| Power-Spread | 1103.87 W | 0.18398 | 6.6343 | 25 | 0.000% | 10.0 / 0.0 | -9.519 |

> **Key Takeaway:** Across all 4 workload traces, `MaskablePPO` achieves **~27–32% power and EDP reduction** over classical heuristics, settles at **`5 Active / 5 Sleeping`** hosts with **`5` total migrations** (vs. `22–88` migrations), and maintains **`0.000%` SLA violations**.

---

## Repository Structure

```text
.
├── pom.xml                                  # Maven config (CloudSimPlus 7.3.0, JeroMQ 0.6.0, JDK 17)
├── requirements.txt                         # Python dependencies (FastAPI, PyTorch, SB3-Contrib, PyZMQ)
├── Dockerfile.backend                       # Render-ready multi-stage build (Vite dist + FastAPI + PyTorch)
├── Dockerfile.java                          # Standalone Java 17 CloudSimPlus ZeroMQ server image
├── Dockerfile.production                    # Unified 3-stage image (Maven JRE + Vite + FastAPI)
├── docker-compose.yml                       # Two-container setup (cloudsim-engine + drl-scheduler-api)
├── docker-compose.prod.yml                  # Production single-container compose harness
├── entrypoint.sh                            # Launches optional JVM engine + Uvicorn API gateway
├── models/ppo_vm_scheduler/ppo_vm_final.zip # Trained 50k-step MaskablePPO PyTorch policy weights
├── src/main/java/com/capstone/sim/
│   ├── CloudSimEnvServer.java               # ZeroMQ REP socket server on tcp://*:5555
│   ├── DatacenterEnvironment.java           # CloudSimPlus 10-host / 20-VM engine & 40-D state extractor
│   └── IpcBenchmarkServer.java              # Phase 0 ZeroMQ IPC throughput verification server
├── python_agent/
│   ├── env/cloudsim_env.py                  # Gymnasium Env wrapper with 95% RAM action_masks() & fallback
│   ├── train.py                             # MaskablePPO training pipeline with TensorBoard callbacks
│   ├── evaluate.py                          # Multi-policy CLI benchmark harness
│   ├── phase5/                              # Hyperparameter sensitivity & ablation evaluation suite
│   └── tests/                               # Phase 0 IPC speed & Phase 1 Gymnasium tests
├── web_backend/
│   ├── server.py                            # FastAPI REST endpoints, CORS, WebSocket /ws/telemetry
│   ├── datacenter_physics.py                # SPECpower_ssj2008 physics engine + HybridSimulationBridge
│   ├── model_service.py                     # MaskablePPO inference, softmax extraction & heuristics
│   ├── simulation_runner.py                 # Async episode orchestrator, trace store & telemetry broadcaster
│   ├── config.py                            # Environment settings (HOST, PORT, ALLOWED_ORIGINS, USE_JAVA_IPC)
│   └── training_history.json                # 100-point TensorBoard training convergence series
└── web_dashboard/
    ├── index.html                           # SaaS dashboard layout, native <dialog> modals & drawer
    ├── package.json                         # Vite 6, Tailwind CSS 4, Chart.js 4.4, Lucide
    ├── vite.config.js                       # Vite build & local dev proxy (/health, /api, /ws)
    ├── vercel.json                          # Vercel SPA rewrite & security headers
    └── src/
        ├── main.js                          # App state, telemetry rendering, trace upload & CSV export
        ├── api.js                           # Fetch client & exponential-backoff WebSocket manager
        ├── charts.js                        # Rolling power area, host bar, benchmark & training charts
        └── style.css                        # Light SaaS theme, responsive table & drawer styles
```

---

## REST & WebSocket API Reference

Legacy `/api/v1/*` aliases remain mounted alongside the clean `/api/*` routes for backward compatibility. Interactive OpenAPI documentation is available at `/docs`.

| Method & Path | Description |
|---|---|
| `GET /health` | Returns service health, `model_loaded` flag, `engine_mode`, active simulation state, and trace count. |
| `WebSocket /ws/telemetry` | Full-duplex stream broadcasting per-tick 40-D observations, 10-host states, 20-VM placements, power, EDP, and SLA metrics; accepts `START`, `STOP`, and `PING` JSON commands. |
| `POST /api/simulate` | Starts an asynchronous simulation run (`algorithm`, `workload` or `trace_id`, `total_steps`, `delay_ms`) streamed over `/ws/telemetry`. |
| `POST /api/stop` | Cleanly stops the active simulation run and releases runner state. |
| `POST /api/upload-trace` | Validates and stores `.csv` or `.json` workload utilization traces (`<= 5 MB`) and returns a `trace_id`. |
| `GET /api/traces` | Lists uploaded workload trace metadata (`trace_id`, `filename`, `datapoints`, `min`, `max`, `mean`). |
| `POST /api/benchmark` | Evaluates `MaskablePPO`, `MMT`, `Local Regression`, and `Power-Spread` on the identical workload trace and returns comparative metrics + step power series. |
| `POST /api/inference` | Runs a single PyTorch `MaskablePPO` forward pass on a 40-D state vector (or latest live state), returning `host_mask`, `chosen_hosts`, `probabilities`, `safe_fallback_triggered`, and latency in ms. |
| `GET /api/training-history` | Returns the 100-checkpoint TensorBoard reward, power, SLA, and migration convergence logs. |

### Sample `curl` Commands

```bash
# 1. Health Check
curl -s https://drl-cloudsim-backend.onrender.com/health

# 2. Single-Step PyTorch Inference with 95% RAM Mask Inspection
curl -s -X POST https://drl-cloudsim-backend.onrender.com/api/inference \
  -H "Content-Type: application/json" \
  -d '{"algorithm": "MaskablePPO", "deterministic": true}'

# 3. Upload a Custom CSV Workload Trace
curl -s -X POST https://drl-cloudsim-backend.onrender.com/api/upload-trace \
  -F "file=@trace.csv"

# 4. Run 4-Algorithm Comparative Benchmark
curl -s -X POST https://drl-cloudsim-backend.onrender.com/api/benchmark \
  -H "Content-Type: application/json" \
  -d '{"steps_per_policy": 60, "workload": "surge", "seed": 42}'
```

---

## Local Setup, Environment Variables & Deployment

### 1. Local Development

**Backend (FastAPI + PyTorch):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn web_backend.server:app --host 0.0.0.0 --port 8000 --reload
```

**Frontend (Vite Dev Server):**
```bash
cd web_dashboard
npm install
npm run dev
```
The Vite dev server runs on `http://localhost:5173` and automatically proxies `/health`, `/api`, `/docs`, and `/ws` to `http://localhost:8000`.

**Optional — Java CloudSimPlus ZeroMQ Engine (JDK 17 + Maven):**
```bash
mvn clean compile exec:java
# Set USE_JAVA_IPC=true in the backend environment to route sinusoidal steps to tcp://127.0.0.1:5555
```

**Optional — Docker Compose (Multi-Service):**
```bash
docker-compose up --build
```

### 2. Environment Variables

| Variable | Target | Default / Recommended Value | Purpose |
|---|---|---|---|
| `VITE_API_URL` | Vercel Frontend | `https://drl-cloudsim-backend.onrender.com` | Backend REST base URL (`wss://` auto-derived on HTTPS) |
| `ALLOWED_ORIGINS` | Render Backend | `https://deep-reinforcement-learning-based-d.vercel.app,http://localhost:5173,http://localhost:3000` | Explicit CORS allow-list |
| `USE_JAVA_IPC` | Render Backend | `false` (`true` when JVM running on port `5555`) | Switches between Python `SPECpower_ssj2008` and Java ZeroMQ IPC |
| `PYTHONUNBUFFERED` | Render Backend | `1` | Real-time unbuffered container logs |

### 3. Production Deployment

#### Render (Backend Web Service)
- **Option A — Native Python Runtime (Free Tier):**
  - **Build Command:** `pip install -r requirements.txt`
  - **Start Command:** `uvicorn web_backend.server:app --host 0.0.0.0 --port $PORT --workers 1`
- **Option B — Docker Runtime:**
  - **Dockerfile Path:** `Dockerfile.backend` *(or `Dockerfile.production` to bundle the Java 17 CloudSimPlus JRE sidecar)*
- **Environment Variables:** `ALLOWED_ORIGINS`, `USE_JAVA_IPC=false`, `PYTHONUNBUFFERED=1`.

#### Vercel (Frontend Static CDN)
- **Root Directory:** `web_dashboard`
- **Framework Preset:** `Vite`
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **Environment Variable:** `VITE_API_URL=https://drl-cloudsim-backend.onrender.com`
