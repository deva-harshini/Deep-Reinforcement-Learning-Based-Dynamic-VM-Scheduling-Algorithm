"""
Live Datacenter Simulation Engine, Trace Store & Real-Time WebSocket Telemetry Streamer.
"""

import asyncio
import json
import time
import uuid
import numpy as np
from typing import Dict, List, Any, Optional, Set
from fastapi import WebSocket

from web_backend.config import settings
from web_backend.datacenter_physics import HybridSimulationBridge, PythonDatacenterEnv, is_java_ipc_reachable
from web_backend.model_service import model_service, normalize_algorithm_name


class SimulationRunner:
    """Manages active simulation runs, trace uploads, benchmarks, and WebSocket clients."""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self.is_running: bool = False
        self.current_task: Optional[asyncio.Task] = None
        self.current_step: int = 0
        self.max_steps: int = 120
        self.current_algorithm: str = "MaskablePPO"
        self.current_workload: str = "sinusoidal"
        self.engine_mode: str = "python_specpower"
        self.history_metrics: List[Dict[str, Any]] = []
        self.trace_store: Dict[str, Dict[str, Any]] = {}
        self.latest_frame: Optional[Dict[str, Any]] = None
        self.latest_observation: List[float] = self._build_initial_observation()

    def _build_initial_observation(self) -> List[float]:
        env = PythonDatacenterEnv(workload_pattern="sinusoidal", seed=42)
        obs, _ = env.reset()
        return [round(float(x), 4) for x in obs.tolist()]

    def register_trace(self, filename: str, values: List[float]) -> Dict[str, Any]:
        """Stores validated workload trace values and returns trace metadata."""
        trace_id = f"trace_{uuid.uuid4().hex[:8]}"
        clean_vals = [float(np.clip(v, 0.05, 0.98)) for v in values]
        record = {
            "trace_id": trace_id,
            "filename": filename,
            "datapoints": len(clean_vals),
            "values": clean_vals,
            "min": round(float(min(clean_vals)), 4),
            "max": round(float(max(clean_vals)), 4),
            "mean": round(float(np.mean(clean_vals)), 4),
            "preview": [round(x, 4) for x in clean_vals[:12]],
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.trace_store[trace_id] = record
        return record

    def get_trace_values(self, workload_or_trace_id: Optional[str], inline_custom: Optional[List[float]] = None) -> tuple[str, Optional[List[float]]]:
        """Resolves a workload pattern string or trace ID into (pattern_name, custom_values)."""
        if inline_custom and len(inline_custom) > 0:
            return "custom", [float(x) for x in inline_custom]

        if workload_or_trace_id and workload_or_trace_id in self.trace_store:
            return "custom", self.trace_store[workload_or_trace_id]["values"]

        if workload_or_trace_id == "custom" and self.trace_store:
            latest = list(self.trace_store.values())[-1]
            return "custom", latest["values"]

        pattern = (workload_or_trace_id or "sinusoidal").lower().strip()
        if pattern not in ("sinusoidal", "surge", "stochastic", "linear", "custom"):
            pattern = "sinusoidal"
        return pattern, None

    async def connect_websocket(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.add(websocket)
        # Push current status/snapshot immediately so UI is never blank on connect
        try:
            await websocket.send_text(json.dumps({
                "type": "connection",
                "status": "running" if self.is_running else "ready",
                "is_running": self.is_running,
                "algorithm": self.current_algorithm,
                "workload": self.current_workload,
                "latest_frame": self.latest_frame,
            }))
        except Exception:
            pass

    def disconnect_websocket(self, websocket: WebSocket) -> None:
        self.active_connections.discard(websocket)

    async def broadcast_telemetry(self, data: Dict[str, Any]) -> None:
        if not self.active_connections:
            return
        message = json.dumps(data)
        dead: Set[WebSocket] = set()
        for conn in list(self.active_connections):
            try:
                await conn.send_text(message)
            except Exception:
                dead.add(conn)
        for d in dead:
            self.active_connections.discard(d)

    def _build_hosts_from_obs(
        self, obs: np.ndarray, action: List[int], info: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        if "hosts" in info and isinstance(info["hosts"], list):
            return info["hosts"]

        hosts_data = []
        for h in range(10):
            is_type_a = h < 5
            max_p = 250.0 if is_type_a else 180.0
            idle_p = 93.7 if is_type_a else 66.0
            cpu_util = float(np.clip(obs[h], 0.0, 1.0) * 100.0)
            ram_util = float(np.clip(obs[10 + h], 0.0, 1.0) * 100.0)
            bw_util = float(np.clip(obs[20 + h], 0.0, 1.0) * 100.0)
            queue_load = float(np.clip(obs[30 + h], 0.0, 1.0) * 100.0)
            vms_on_host = [i for i, target in enumerate(action) if target == h]
            is_active = len(vms_on_host) > 0
            host_power = (idle_p + (max_p - idle_p) * (cpu_util / 100.0)) if is_active else 0.0
            if not is_active:
                status = "SLEEPING"
            elif ram_util >= 95.0:
                status = "RAM-MASKED"
            elif cpu_util >= 90.0:
                status = "SLA-THROTTLED"
            else:
                status = "ACTIVE"

            hosts_data.append({
                "id": h,
                "name": f"Host-{h:02d}",
                "rack": "Rack A (High Performance)" if is_type_a else "Rack B (Energy Saver)",
                "type": "Type A (Quad-Core 2.5GHz, 16GB)" if is_type_a else "Type B (Dual-Core 3.0GHz, 8GB)",
                "status": status,
                "is_ram_masked": bool(is_active and ram_util >= 95.0),
                "is_sla_breach": bool(is_active and cpu_util >= 90.0),
                "cpu_percent": round(cpu_util, 1),
                "ram_percent": round(ram_util, 1),
                "bw_percent": round(bw_util, 1),
                "queue_percent": round(queue_load, 1),
                "power_watts": round(host_power, 1),
                "ram_used_mb": int((ram_util / 100.0) * (16384 if is_type_a else 8192)),
                "ram_total_mb": 16384 if is_type_a else 8192,
                "vm_count": len(vms_on_host),
                "vms": vms_on_host,
            })
        return hosts_data

    async def run_simulation_episode(
        self,
        policy: str = "MaskablePPO",
        workload_pattern: str = "sinusoidal",
        noise_std: float = 0.0,
        total_steps: int = 120,
        delay_ms: int = 60,
        custom_workload: Optional[List[float]] = None,
        seed: int = 42,
        broadcast: bool = True,
    ) -> Dict[str, Any]:
        """Executes a full simulation episode, streaming step telemetry when broadcast=True."""
        canonical_algo = normalize_algorithm_name(policy)
        resolved_pattern, trace_vals = self.get_trace_values(workload_pattern, custom_workload)

        if broadcast:
            self.is_running = True
            self.max_steps = total_steps
            self.current_algorithm = canonical_algo
            self.current_workload = workload_pattern
            self.history_metrics.clear()

        model_service.reset_history()
        bridge = HybridSimulationBridge(
            server_endpoint=settings.SERVER_ENDPOINT,
            workload_pattern=resolved_pattern,
            noise_std=noise_std,
            custom_workload=trace_vals,
            prefer_java_ipc=settings.USE_JAVA_IPC,
            seed=seed,
        )
        if broadcast:
            self.engine_mode = bridge.engine_mode

        obs, info = bridge.reset(seed=seed)
        current_allocations = list(info.get("current_hosts", [0, 0, 1, 1, 2, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 3, 4]))
        vm_last_migration_step = list(info.get("vm_last_migration_step", [-10] * 20))
        cumulative_energy_kwh = 0.0
        total_migrations = 0
        total_sla_violations = 0
        powers: List[float] = []
        rewards: List[float] = []
        sla_percents: List[float] = []
        edps_mjs: List[float] = []
        sleep_counts: List[int] = []
        power_series: List[float] = []

        start_time = time.perf_counter()

        try:
            for step in range(1, total_steps + 1):
                if broadcast and not self.is_running:
                    break

                if broadcast:
                    self.current_step = step

                action_masks = bridge.action_masks()
                action, meta = model_service.predict(
                    policy=canonical_algo,
                    obs=obs,
                    action_masks=action_masks,
                    deterministic=True,
                    current_allocations=current_allocations,
                    current_step=step,
                    vm_last_migration_step=vm_last_migration_step,
                    seed=seed + step,
                )

                obs, reward, terminated, truncated, info = bridge.step(action)
                prev_hosts = info.get("prev_hosts", list(current_allocations))
                curr_hosts = info.get("current_hosts", [int(a) for a in action])
                current_allocations = list(curr_hosts)
                vm_last_migration_step = list(info.get("vm_last_migration_step", vm_last_migration_step))

                power_w = float(info.get("power_watts", 950.0))
                baseline_w = float(info.get("static_baseline_watts", 1250.0))
                sla_v = int(info.get("sla_violations", 0))
                migs = int(info.get("migrations", 0))
                shutdowns = int(info.get("active_shutdowns", 0))
                sla_pct = float(info.get("sla_percent", 0.0))
                edp_js = float(info.get("edp", 0.0))
                edp_mjs = float(info.get("edp_mjs", edp_js / 1_000_000.0))

                step_energy_kwh = (power_w * 10.0) / (3600.0 * 1000.0)
                cumulative_energy_kwh += step_energy_kwh
                total_migrations += migs
                total_sla_violations += sla_v

                powers.append(power_w)
                rewards.append(float(reward))
                power_series.append(round(power_w, 2))
                sla_percents.append(sla_pct)
                edps_mjs.append(edp_mjs)
                sleep_counts.append(shutdowns)

                clean_obs = [round(float(x), 4) for x in np.nan_to_num(obs, nan=0.0).tolist()]
                if broadcast:
                    self.latest_observation = clean_obs

                hosts_data = self._build_hosts_from_obs(obs, curr_hosts, info)
                recent_migrations = []
                vm_data = []
                for vm_id in range(20):
                    vm_size = "Small (2GB, 1C)" if vm_id < 8 else ("Medium (4GB, 2C)" if vm_id < 16 else "Large (4GB, 2C)")
                    prev_h = int(prev_hosts[vm_id])
                    alloc_h = int(curr_hosts[vm_id])
                    migrated = prev_h != alloc_h
                    if migrated:
                        recent_migrations.append({"vm_id": vm_id, "from_host": prev_h, "to_host": alloc_h})
                    vm_data.append({
                        "id": vm_id,
                        "name": f"VM-{vm_id:02d}",
                        "size": vm_size,
                        "allocated_host": alloc_h,
                        "previous_host": prev_h,
                        "migrated": migrated,
                        "host_type": "Rack A" if alloc_h < 5 else "Rack B",
                    })

                power_saved_pct = max(0.0, ((baseline_w - power_w) / baseline_w) * 100.0)
                frame = {
                    "type": "telemetry",
                    "step": step,
                    "total_steps": total_steps,
                    "policy": canonical_algo,
                    "algorithm": canonical_algo,
                    "workload": workload_pattern,
                    "workload_pattern": resolved_pattern,
                    "engine_mode": bridge.engine_mode,
                    "power_watts": round(power_w, 2),
                    "static_baseline_watts": round(baseline_w, 2),
                    "power_saved_pct": round(power_saved_pct, 1),
                    "cumulative_energy_kwh": round(cumulative_energy_kwh, 5),
                    "sla_violations": sla_v,
                    "sla_percent": round(sla_pct, 3),
                    "step_migrations": migs,
                    "total_migrations": total_migrations,
                    "active_shutdowns": shutdowns,
                    "active_hosts": 10 - shutdowns,
                    "edp": round(edp_js, 2),
                    "edp_mjs": round(edp_mjs, 4),
                    "reward": round(float(reward), 3),
                    "observation": clean_obs,
                    "hosts": hosts_data,
                    "vms": vm_data,
                    "recent_migrations": recent_migrations,
                    "safe_fallback_triggered": bool(meta.get("safe_fallback_triggered", False)),
                    "fallback_reason": meta.get("fallback_reason"),
                    "timestamp": time.strftime("%H:%M:%S"),
                    "iso_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }

                if broadcast:
                    self.latest_frame = frame
                    self.history_metrics.append(frame)
                    await self.broadcast_telemetry(frame)

                if delay_ms > 0:
                    await asyncio.sleep(delay_ms / 1000.0)
                elif step % 15 == 0:
                    await asyncio.sleep(0)

                if terminated or truncated:
                    obs, info = bridge.reset(seed=seed + step)
        finally:
            bridge.close()
            if broadcast:
                was_stopped = not self.is_running
                self.is_running = False
                await self.broadcast_telemetry({
                    "type": "status",
                    "status": "stopped" if was_stopped else "completed",
                    "is_running": False,
                    "algorithm": canonical_algo,
                    "step": self.current_step,
                    "total_steps": total_steps,
                })

        elapsed = time.perf_counter() - start_time
        avg_power = float(np.mean(powers)) if powers else 0.0
        avg_sla = float(np.mean(sla_percents)) if sla_percents else 0.0
        final_edp_mjs = float(edps_mjs[-1]) if edps_mjs else 0.0
        mean_reward = float(np.mean(rewards)) if rewards else 0.0

        return {
            "algorithm": canonical_algo,
            "policy": canonical_algo,
            "workload": workload_pattern,
            "total_steps": len(powers),
            "execution_duration_sec": round(elapsed, 3),
            "steps_per_second": round(len(powers) / max(0.001, elapsed), 1),
            "avg_power_watts": round(avg_power, 2),
            "power_saved_pct": round(max(0.0, ((1250.0 - avg_power) / 1250.0) * 100.0), 1),
            "energy_kwh": round(cumulative_energy_kwh, 5),
            "cumulative_energy_kwh": round(cumulative_energy_kwh, 5),
            "total_sla_violations": total_sla_violations,
            "sla_violation_pct": round(avg_sla, 3),
            "avg_sla_percent": round(avg_sla, 3),
            "migrations": total_migrations,
            "total_vm_migrations": total_migrations,
            "avg_sleeping_hosts": round(float(np.mean(sleep_counts)), 1) if sleep_counts else 0.0,
            "edp_mjs": round(final_edp_mjs, 4),
            "final_edp": round(final_edp_mjs * 1_000_000.0, 2),
            "mean_reward": round(mean_reward, 3),
            "power_series": power_series,
            "status": "COMPLETED",
        }

    def stop(self) -> None:
        self.is_running = False
        if self.current_task and not self.current_task.done():
            self.current_task.cancel()


simulation_runner = SimulationRunner()
