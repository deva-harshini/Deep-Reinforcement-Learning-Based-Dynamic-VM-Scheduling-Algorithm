"""
Enterprise FastAPI Backend Gateway for Dynamic DRL VM Scheduling.
Exposes REST endpoints (/health, /api/*, /api/v1/*) and WebSocket /ws/telemetry.
"""

import os
import sys
import csv
import io
import json
import time
import asyncio
import numpy as np
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from web_backend.config import settings
from web_backend.model_service import model_service, normalize_algorithm_name
from web_backend.simulation_runner import simulation_runner

APP_VERSION = "2.1.0"

app = FastAPI(
    title="CloudSim DRL Dynamic VM Scheduler API",
    description="Real-time FastAPI + PyTorch Action-Masked PPO & SPECpower Datacenter Simulation API.",
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# CORS Configuration (Vercel Production + Local Dev)
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_origin_regex=r"^https://.*\.(vercel\.app|onrender\.com|netlify\.app)$|^http://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request Schemas (accept both clean /api/* and legacy /api/v1/* payloads)
# ---------------------------------------------------------------------------

class SimulateRequest(BaseModel):
    algorithm: Optional[str] = Field(None, description="MaskablePPO | MMT | LR | Power-Spread")
    policy: Optional[str] = Field(None, description="Alias for algorithm")
    workload: Optional[str] = Field(None, description="sinusoidal | surge | stochastic | linear | <trace_id>")
    workload_pattern: Optional[str] = Field(None, description="Alias for workload")
    trace_id: Optional[str] = Field(None, description="Uploaded custom workload trace ID")
    noise_std: float = Field(0.0, ge=0.0, le=0.5)
    total_steps: int = Field(120, ge=1, le=500)
    delay_ms: int = Field(120, ge=0, le=1000)
    seed: int = Field(42)
    custom_workload: Optional[List[float]] = None


class InferenceRequest(BaseModel):
    observation: Optional[List[float]] = Field(None, description="Optional 40-D state vector; defaults to live state")
    algorithm: Optional[str] = Field("MaskablePPO")
    policy: Optional[str] = Field(None)
    deterministic: bool = Field(True)


class BenchmarkRequest(BaseModel):
    steps_per_policy: int = Field(60, ge=10, le=250)
    workload: Optional[str] = Field("sinusoidal")
    workload_pattern: Optional[str] = Field(None)
    trace_id: Optional[str] = Field(None)
    noise_std: float = Field(0.0, ge=0.0, le=0.5)
    seed: int = Field(42)
    algorithms: Optional[List[str]] = Field(None, description="Defaults to [MaskablePPO, MMT, Local Regression, Power-Spread]")


# ---------------------------------------------------------------------------
# Health Endpoints (/health and /api/v1/health)
# ---------------------------------------------------------------------------

def _health_payload() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "CloudSim-DRL-Scheduler-Backend",
        "mode": "live",
        "version": APP_VERSION,
        "model_loaded": bool(model_service.is_model_loaded),
        "model_path": model_service.model_path,
        "engine_mode": simulation_runner.engine_mode,
        "available_algorithms": model_service.AVAILABLE_POLICIES,
        "available_policies": model_service.ALL_SUPPORTED_POLICIES,
        "active_simulation": bool(simulation_runner.is_running),
        "connected_clients": len(simulation_runner.active_connections),
        "uploaded_traces": len(simulation_runner.trace_store),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@app.api_route("/health", methods=["GET", "HEAD"], tags=["System Health"])
async def health_check():
    return _health_payload()


@app.api_route("/api/v1/health", methods=["GET", "HEAD"], tags=["System Health"])
async def health_check_v1():
    return _health_payload()


# ---------------------------------------------------------------------------
# Simulation Control Endpoints (/api/simulate, /api/stop + /api/v1 aliases)
# ---------------------------------------------------------------------------

async def _start_sim_internal(req: SimulateRequest) -> Dict[str, Any]:
    # Stop any prior active run cleanly before starting a fresh simulation
    if simulation_runner.is_running:
        simulation_runner.stop()
        await asyncio.sleep(0.05)

    algo = normalize_algorithm_name(req.algorithm or req.policy or "MaskablePPO")
    workload_arg = req.trace_id or req.workload or req.workload_pattern or "sinusoidal"

    task = asyncio.create_task(
        simulation_runner.run_simulation_episode(
            policy=algo,
            workload_pattern=workload_arg,
            noise_std=req.noise_std,
            total_steps=req.total_steps,
            delay_ms=req.delay_ms,
            custom_workload=req.custom_workload,
            seed=req.seed,
            broadcast=True,
        )
    )
    simulation_runner.current_task = task

    return {
        "status": "started",
        "algorithm": algo,
        "workload": workload_arg,
        "total_steps": req.total_steps,
        "delay_ms": req.delay_ms,
        "ws_endpoint": "/ws/telemetry",
    }


@app.post("/api/simulate", tags=["Simulation Control"])
async def start_simulation(req: SimulateRequest):
    return await _start_sim_internal(req)


@app.post("/api/v1/simulate", tags=["Simulation Control"])
async def start_simulation_v1(req: SimulateRequest):
    return await _start_sim_internal(req)


async def _stop_sim_internal() -> Dict[str, Any]:
    simulation_runner.stop()
    await asyncio.sleep(0.02)
    return {"status": "stopped", "is_running": False, "message": "Active simulation stopped cleanly."}


@app.post("/api/stop", tags=["Simulation Control"])
async def stop_simulation():
    return await _stop_sim_internal()


@app.post("/api/v1/simulate/stop", tags=["Simulation Control"])
async def stop_simulation_v1():
    return await _stop_sim_internal()


# ---------------------------------------------------------------------------
# Workload Trace Upload (/api/upload-trace + /api/v1/upload-trace)
# ---------------------------------------------------------------------------

def _parse_trace_bytes(filename: str, content: bytes) -> List[float]:
    lower = filename.lower()
    if lower.endswith(".csv"):
        text = content.decode("utf-8-sig", errors="replace").strip()
        reader = csv.reader(io.StringIO(text))
        rows = [r for r in reader if any(cell.strip() for cell in r)]
        if not rows:
            raise ValueError("CSV file is empty.")

        # Detect header row & preferred numeric column (cpu / util / load / value)
        first_row = rows[0]
        target_col = 0
        start_idx = 0
        header_numeric = True
        for c_idx, cell in enumerate(first_row):
            try:
                float(cell.strip())
            except ValueError:
                header_numeric = False
                col_lower = cell.strip().lower()
                if any(k in col_lower for k in ("cpu", "util", "load", "usage", "val")):
                    target_col = c_idx
                    break
        if not header_numeric:
            start_idx = 1

        values: List[float] = []
        for row in rows[start_idx:]:
            if len(row) <= target_col:
                continue
            raw_cell = row[target_col].strip().rstrip("%")
            try:
                val = float(raw_cell)
                if np.isfinite(val):
                    values.append(val / 100.0 if val > 1.0 else val)
            except ValueError:
                continue

        if len(values) < 5:
            raise ValueError("CSV must contain at least 5 valid numeric utilization rows.")
        return values

    elif lower.endswith(".json"):
        parsed = json.loads(content.decode("utf-8-sig"))
        raw_list: Any = parsed
        if isinstance(parsed, dict):
            for key in ("trace", "values", "data", "cpu", "utilization", "workload"):
                if key in parsed and isinstance(parsed[key], list):
                    raw_list = parsed[key]
                    break
        if not isinstance(raw_list, list):
            raise ValueError("JSON trace must be an array of numbers or objects.")

        values = []
        for item in raw_list:
            if isinstance(item, (int, float)) and np.isfinite(item):
                val = float(item)
                values.append(val / 100.0 if val > 1.0 else val)
            elif isinstance(item, dict):
                for key in ("cpu", "utilization", "cpu_utilization", "load", "value", "usage"):
                    if key in item and isinstance(item[key], (int, float)) and np.isfinite(item[key]):
                        val = float(item[key])
                        values.append(val / 100.0 if val > 1.0 else val)
                        break

        if len(values) < 5:
            raise ValueError("JSON trace must contain at least 5 numeric utilization datapoints.")
        return values

    raise ValueError("Unsupported file type. Upload a .csv or .json trace file.")


async def _handle_upload_trace(file: UploadFile) -> Dict[str, Any]:
    filename = file.filename or "trace.csv"
    if not (filename.lower().endswith(".csv") or filename.lower().endswith(".json")):
        raise HTTPException(status_code=400, detail="Only .csv and .json workload trace files are supported.")

    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Trace file exceeds 5MB limit.")

    try:
        values = _parse_trace_bytes(filename, content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse trace: {e}")

    record = simulation_runner.register_trace(filename=filename, values=values)
    return {
        "status": "ok",
        "trace_id": record["trace_id"],
        "filename": record["filename"],
        "datapoints": record["datapoints"],
        "min": record["min"],
        "max": record["max"],
        "mean": record["mean"],
        "preview": record["preview"],
        "uploaded_at": record["uploaded_at"],
    }


@app.post("/api/upload-trace", tags=["Workload Engine"])
async def upload_workload_trace(file: UploadFile = File(...)):
    return await _handle_upload_trace(file)


@app.post("/api/v1/upload-trace", tags=["Workload Engine"])
async def upload_workload_trace_v1(file: UploadFile = File(...)):
    return await _handle_upload_trace(file)


@app.get("/api/traces", tags=["Workload Engine"])
async def list_uploaded_traces():
    return {
        "traces": [
            {k: v for k, v in rec.items() if k != "values"}
            for rec in simulation_runner.trace_store.values()
        ]
    }


# ---------------------------------------------------------------------------
# Comparative Benchmark Endpoint (/api/benchmark + /api/v1/benchmark)
# ---------------------------------------------------------------------------

async def _run_benchmark_internal(req: BenchmarkRequest) -> Dict[str, Any]:
    target_algos = req.algorithms or ["MaskablePPO", "MMT", "Local Regression", "Power-Spread"]
    workload_arg = req.trace_id or req.workload or req.workload_pattern or "sinusoidal"
    results = []

    for algo in target_algos:
        res = await simulation_runner.run_simulation_episode(
            policy=algo,
            workload_pattern=workload_arg,
            noise_std=req.noise_std,
            total_steps=req.steps_per_policy,
            delay_ms=0,
            seed=req.seed,
            broadcast=False,
        )
        results.append(res)

    return {
        "status": "ok",
        "benchmark_type": "Multi-Algorithm Identical Trace Benchmark",
        "steps_per_policy": req.steps_per_policy,
        "workload": workload_arg,
        "seed": req.seed,
        "results": results,
    }


@app.post("/api/benchmark", tags=["Benchmarking Suite"])
async def run_policy_benchmark(req: BenchmarkRequest):
    return await _run_benchmark_internal(req)


@app.post("/api/v1/benchmark", tags=["Benchmarking Suite"])
async def run_policy_benchmark_v1(req: BenchmarkRequest):
    return await _run_benchmark_internal(req)


# ---------------------------------------------------------------------------
# Single-Step PyTorch Inference Inspection (/api/inference + /api/v1/predict)
# ---------------------------------------------------------------------------

def _run_inference_internal(req: InferenceRequest) -> Dict[str, Any]:
    obs_list = req.observation if req.observation is not None else simulation_runner.latest_observation
    if len(obs_list) != 40:
        raise HTTPException(status_code=400, detail=f"Observation must contain exactly 40 floats, got {len(obs_list)}")

    obs_arr = np.nan_to_num(np.asarray(obs_list, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    algo = normalize_algorithm_name(req.algorithm or req.policy or "MaskablePPO")

    t0 = time.perf_counter()
    action_masks, mask_meta = model_service.compute_action_masks_with_info(obs_arr)
    actions, pred_meta = model_service.predict(
        policy=algo,
        obs=obs_arr,
        action_masks=action_masks,
        deterministic=req.deterministic,
    )
    probs = model_service.extract_action_probabilities(obs_arr, action_masks)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    mask_2d = action_masks.reshape(20, 10).astype(int).tolist()
    return {
        "status": "ok",
        "algorithm": algo,
        "policy": algo,
        "model_loaded": bool(model_service.is_model_loaded),
        "observation": [round(float(x), 4) for x in obs_arr.tolist()],
        "chosen_hosts": actions,
        "actions": actions,
        "host_mask": mask_meta["host_mask"],
        "masked_hosts": mask_meta["masked_hosts"],
        "action_mask": mask_2d,
        "action_masks_valid_ratio": round(float(np.mean(action_masks)), 4),
        "probabilities": probs,
        "safe_fallback_triggered": mask_meta["safe_fallback_triggered"],
        "fallback_reason": mask_meta["fallback_reason"],
        "inference_latency_ms": round(latency_ms, 3),
        "metadata": pred_meta,
        "timestamp": time.time(),
    }


@app.post("/api/inference", tags=["Inference Engine"])
async def run_single_inference(req: InferenceRequest):
    return _run_inference_internal(req)


@app.post("/api/v1/predict", tags=["Inference Engine"])
async def predict_single_step_v1(req: InferenceRequest):
    return _run_inference_internal(req)


# ---------------------------------------------------------------------------
# Training Convergence History (/api/training-history + /api/v1/training-history)
# ---------------------------------------------------------------------------

def _load_training_history() -> Dict[str, Any]:
    hist_path = os.path.join(PROJECT_ROOT, "web_backend", "training_history.json")
    if os.path.exists(hist_path):
        with open(hist_path, "r") as f:
            data = json.load(f)
    else:
        data = {
            "source": "fallback",
            "steps": [5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000],
            "mean_reward": [-9.8, -8.2, -7.1, -6.4, -6.0, -5.85, -5.80, -5.76, -5.75, -5.74],
            "mean_power_watts": [1180.0, 1090.2, 1045.0, 1010.5, 990.2, 982.0, 978.1, 975.0, 974.0, 973.3],
            "sla_violations": [14, 8, 3, 1, 0, 0, 0, 0, 0, 0],
            "vm_migrations": [2800, 2100, 1500, 1200, 1080, 1020, 980, 960, 950, 940],
        }
    data["power_watts"] = data.get("mean_power_watts", [])
    return data


@app.get("/api/training-history", tags=["Training Log Engine"])
async def get_training_history():
    return _load_training_history()


@app.get("/api/v1/training-history", tags=["Training Log Engine"])
async def get_training_history_v1():
    return _load_training_history()


# ---------------------------------------------------------------------------
# WebSocket Telemetry Streaming Endpoint (/ws/telemetry)
# ---------------------------------------------------------------------------

@app.websocket("/ws/telemetry")
async def websocket_telemetry_endpoint(websocket: WebSocket):
    await simulation_runner.connect_websocket(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                cmd = json.loads(raw)
                action = str(cmd.get("action", "")).upper()
                if action == "START":
                    await _start_sim_internal(SimulateRequest(
                        algorithm=cmd.get("algorithm") or cmd.get("policy") or "MaskablePPO",
                        workload=cmd.get("trace_id") or cmd.get("workload") or cmd.get("workload_pattern") or "sinusoidal",
                        noise_std=float(cmd.get("noise_std", 0.0)),
                        total_steps=int(cmd.get("total_steps", 120)),
                        delay_ms=int(cmd.get("delay_ms", 120)),
                        custom_workload=cmd.get("custom_workload"),
                    ))
                elif action == "STOP":
                    simulation_runner.stop()
                elif action == "PING":
                    await websocket.send_text(json.dumps({"type": "pong", "ts": time.time()}))
            except Exception as exc:
                await websocket.send_text(json.dumps({"type": "error", "detail": str(exc)}))
    except WebSocketDisconnect:
        simulation_runner.disconnect_websocket(websocket)


# ---------------------------------------------------------------------------
# Static Frontend Serving (Vite dist/ preferred, fallback to raw index.html)
# ---------------------------------------------------------------------------

DASHBOARD_DIR = os.path.join(PROJECT_ROOT, "web_dashboard")
DASHBOARD_DIST = os.path.join(DASHBOARD_DIR, "dist")
ACTIVE_WEB_DIR = DASHBOARD_DIST if os.path.exists(os.path.join(DASHBOARD_DIST, "index.html")) else DASHBOARD_DIR

if os.path.exists(os.path.join(ACTIVE_WEB_DIR, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(ACTIVE_WEB_DIR, "assets")), name="assets")
if os.path.exists(os.path.join(DASHBOARD_DIR, "static")):
    app.mount("/static", StaticFiles(directory=os.path.join(DASHBOARD_DIR, "static")), name="static")


@app.api_route("/", methods=["GET", "HEAD"], tags=["Frontend"])
async def serve_dashboard():
    index_file = os.path.join(ACTIVE_WEB_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "CloudSim DRL API online. Build web_dashboard to serve UI."}


if __name__ == "__main__":
    import uvicorn
    print(f"Starting CloudSim DRL Scheduler API v{APP_VERSION} on http://{settings.HOST}:{settings.PORT}")
    uvicorn.run("web_backend.server:app", host=settings.HOST, port=settings.PORT, workers=1)
