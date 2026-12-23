"""
High-Fidelity Python CloudSimPlus Physics & Hybrid IPC Datacenter Environment.

Mirrors the exact 10-host heterogeneous topology, 20-VM workload mix, SPECpower_ssj2008
non-linear power curves, SLA throttling model, migration tracking, and 40-D MDP observation
vector of `DatacenterEnvironment.java`, enabling seamless live execution on platforms
without a running JVM (e.g., Render free tier) as well as hybrid ZeroMQ IPC when available.
"""

import socket
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import numpy as np

from python_agent.env.cloudsim_env import CloudSimEnv


# SPECpower_ssj2008 normalized utilization curves (0%, 10%, ..., 100%)
# Derived from SPECpower_ssj2008 benchmarks (HP ProLiant G7 / Xeon class servers)
SPECPOWER_UTIL_POINTS = np.linspace(0.0, 1.0, 11)
SPECPOWER_TYPE_A_WATTS = np.array(
    [93.7, 112.0, 128.5, 144.2, 160.8, 177.5, 194.0, 210.4, 225.8, 239.2, 250.0],
    dtype=np.float64,
)
SPECPOWER_TYPE_B_WATTS = np.array(
    [66.0, 78.5, 90.2, 102.0, 113.8, 126.0, 138.2, 150.1, 161.4, 171.5, 180.0],
    dtype=np.float64,
)


def is_java_ipc_reachable(endpoint: str = "tcp://127.0.0.1:5555", timeout_sec: float = 0.15) -> bool:
    """Fast non-blocking TCP probe to check if CloudSimEnvServer JVM is listening."""
    try:
        parsed = urlparse(endpoint)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 5555
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


class PythonDatacenterEnv:
    """
    Real-time SPECpower_ssj2008 Cloud Datacenter Simulation Engine in Python.
    Produces 40-D normalized state vectors and full host/VM telemetry.
    """

    NUM_HOSTS = 10
    NUM_VMS = 20
    OBS_DIM = 40
    STEP_DURATION_SEC = 10.0
    MAX_STEPS = 500
    SLA_CPU_THRESHOLD = 0.90
    RAM_MASK_THRESHOLD = 0.95
    STATIC_BASELINE_WATTS = 1250.0

    ALPHA_POWER = 0.005
    BETA_SLA = 2.5
    GAMMA_MIGRATION = 1.2
    DELTA_ACTIVE_HOST = 0.35
    MIGRATION_COOLDOWN_STEPS = 4
    MAX_NON_EMERGENCY_MIGRATIONS_PER_STEP = 2

    def __init__(
        self,
        workload_pattern: str = "sinusoidal",
        noise_std: float = 0.0,
        custom_workload: Optional[List[float]] = None,
        seed: int = 42,
    ):
        self.workload_pattern = (workload_pattern or "sinusoidal").lower().strip()
        self.noise_std = float(max(0.0, min(0.5, noise_std)))
        self.custom_workload = custom_workload
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Build host specifications matching DatacenterEnvironment.java
        self.host_specs: List[Dict[str, Any]] = []
        for h in range(self.NUM_HOSTS):
            is_type_a = h < 5
            self.host_specs.append({
                "id": h,
                "rack": "Rack A (High Performance)" if is_type_a else "Rack B (Energy Saver)",
                "type": "Type A (Quad-Core 2.5GHz, 16GB)" if is_type_a else "Type B (Dual-Core 3.0GHz, 8GB)",
                "pes": 4 if is_type_a else 2,
                "mips_per_pe": 2500.0 if is_type_a else 3000.0,
                "total_mips": 10000.0 if is_type_a else 6000.0,
                "ram_mb": 16384.0 if is_type_a else 8192.0,
                "bw_mbps": 100000.0,
                "power_curve": SPECPOWER_TYPE_A_WATTS if is_type_a else SPECPOWER_TYPE_B_WATTS,
            })

        # Build VM specifications matching DatacenterEnvironment.java
        self.vm_specs: List[Dict[str, Any]] = []
        for i in range(self.NUM_VMS):
            pes = 1 if i < 8 else 2
            mips_per_pe = 1000.0 if i < 8 else (1200.0 if i < 16 else 2000.0)
            ram_mb = 2048.0 if i < 8 else 4096.0
            size_label = "Small (2GB, 1C)" if i < 8 else ("Medium (4GB, 2C)" if i < 16 else "Large (4GB, 2C)")
            self.vm_specs.append({
                "id": i,
                "size": size_label,
                "pes": pes,
                "total_mips": mips_per_pe * pes,
                "ram_mb": ram_mb,
                "bw_mbps": 1000.0,
            })

        self.vm_host: List[int] = self._initial_vm_placement()
        self.vm_last_migration_step: List[int] = [-10] * self.NUM_VMS
        self.vm_cpu_util: np.ndarray = np.full(self.NUM_VMS, 0.40, dtype=np.float64)
        self.current_step = 0
        self.sim_time = 0.0
        self.cumulative_energy_joules = 0.0
        self.total_sla_throttling_sec = 0.0
        self.total_execution_sec = 0.0
        self.total_migrations = 0
        self.cooldown_skips = 0
        self.cap_skips = 0
        self.queued_vms: List[int] = []
        self.woken_hosts: List[int] = []
        self.safe_fallback_events = 0
        self._current_obs: np.ndarray = np.zeros(self.OBS_DIM, dtype=np.float32)

    @staticmethod
    def _initial_vm_placement() -> List[int]:
        """Initial heterogeneous placement across all 10 hosts (strictly < 95% RAM)."""
        # 15 VMs across Rack A (H0..H4), 5 VMs across Rack B (H5..H9)
        return [
            0, 0, 1, 1, 2, 2, 3, 4,   # Small VMs (2GB)
            0, 1, 2, 3, 4, 5, 6, 7,   # Medium VMs (4GB)
            8, 9, 3, 4,               # Large VMs (4GB)
        ]

    def _specpower_watts(self, host_idx: int, cpu_util: float) -> float:
        u = float(np.clip(cpu_util, 0.0, 1.0))
        curve = self.host_specs[host_idx]["power_curve"]
        return float(np.interp(u, SPECPOWER_UTIL_POINTS, curve))

    def _update_vm_demands(self) -> None:
        t = self.sim_time
        pattern = self.workload_pattern

        if self.custom_workload and len(self.custom_workload) > 0:
            raw_val = float(self.custom_workload[self.current_step % len(self.custom_workload)])
            base_center = raw_val / 100.0 if raw_val > 1.0 else raw_val
            base_center = float(np.clip(base_center, 0.10, 0.96))
            for i in range(self.NUM_VMS):
                phase_mod = 0.08 * np.sin((2.0 * np.pi * i / self.NUM_VMS) + (t / 60.0))
                noise = float(self.rng.normal(0.0, max(0.02, self.noise_std)))
                self.vm_cpu_util[i] = float(np.clip(base_center + phase_mod + noise, 0.10, 0.98))
            return

        for i in range(self.NUM_VMS):
            phase = i * np.pi / 10.0
            period = 100.0 + (i * 15.0)
            if pattern == "surge":
                # Periodic flash-crowd spikes hitting primary workloads
                cycle = (self.current_step % 30)
                spike = 0.42 if (4 <= cycle <= 11 and i < 12) else 0.0
                base = 0.34 + spike + 0.16 * np.sin(2.0 * np.pi * t / period + phase)
                noise = float(self.rng.uniform(-0.06, 0.06))
            elif pattern == "stochastic":
                base = 0.48 + 0.30 * np.sin(2.0 * np.pi * t / period + phase)
                noise = float(self.rng.normal(0.0, max(0.10, self.noise_std)))
            elif pattern == "linear":
                progress = min(1.0, self.current_step / 120.0)
                base = 0.22 + 0.65 * progress + 0.08 * np.sin(phase + t / 40.0)
                noise = float(self.rng.normal(0.0, max(0.02, self.noise_std)))
            else:  # sinusoidal (matches DatacenterEnvironment.java)
                base = 0.45 + 0.35 * np.sin(2.0 * np.pi * t / period + phase)
                noise = float(self.rng.uniform(-0.10, 0.10))

            if self.noise_std > 0.0 and pattern != "stochastic":
                noise += float(self.rng.normal(0.0, self.noise_std))

            self.vm_cpu_util[i] = float(np.clip(base + noise, 0.10, 0.98))

    def _compute_host_metrics(self, host_migration_counts: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs = np.zeros(self.OBS_DIM, dtype=np.float32)
        host_vms: List[List[int]] = [[] for _ in range(self.NUM_HOSTS)]
        for vm_id, h_id in enumerate(self.vm_host):
            host_vms[h_id].append(vm_id)

        total_power = 0.0
        sla_violations = 0
        active_shutdowns = 0
        hosts_detail: List[Dict[str, Any]] = []

        for h in range(self.NUM_HOSTS):
            spec = self.host_specs[h]
            vms_here = host_vms[h]
            is_active = len(vms_here) > 0

            demand_mips = sum(self.vm_specs[v]["total_mips"] * self.vm_cpu_util[v] for v in vms_here)
            alloc_ram = sum(self.vm_specs[v]["ram_mb"] for v in vms_here)
            alloc_bw = sum(self.vm_specs[v]["bw_mbps"] for v in vms_here)
            if host_migration_counts is not None and host_migration_counts[h] > 0:
                alloc_bw += host_migration_counts[h] * 12500.0  # migration traffic overhead

            raw_cpu_ratio = demand_mips / spec["total_mips"]
            cpu_ratio = float(np.clip(raw_cpu_ratio, 0.0, 1.0)) if is_active else 0.0
            ram_ratio = float(np.clip(alloc_ram / spec["ram_mb"], 0.0, 1.0)) if is_active else 0.0
            bw_ratio = float(np.clip(alloc_bw / spec["bw_mbps"], 0.0, 1.0)) if is_active else 0.0
            queue_ratio = float(np.clip(len(vms_here) / float(self.NUM_VMS), 0.0, 1.0))

            obs[h] = cpu_ratio
            obs[10 + h] = ram_ratio
            obs[20 + h] = bw_ratio
            obs[30 + h] = queue_ratio

            if is_active:
                host_power = self._specpower_watts(h, cpu_ratio)
                total_power += host_power
                if raw_cpu_ratio >= self.SLA_CPU_THRESHOLD:
                    sla_violations += 1
                    status = "SLA-THROTTLED" if raw_cpu_ratio >= 1.0 else "ACTIVE"
                elif ram_ratio >= self.RAM_MASK_THRESHOLD:
                    status = "RAM-MASKED"
                else:
                    status = "ACTIVE"
            else:
                host_power = 0.0
                active_shutdowns += 1
                status = "SLEEPING"

            hosts_detail.append({
                "id": h,
                "name": f"Host-{h:02d}",
                "rack": spec["rack"],
                "type": spec["type"],
                "status": status,
                "is_ram_masked": bool(is_active and ram_ratio >= self.RAM_MASK_THRESHOLD),
                "is_sla_breach": bool(is_active and raw_cpu_ratio >= self.SLA_CPU_THRESHOLD),
                "cpu_percent": round(cpu_ratio * 100.0, 1),
                "ram_percent": round(ram_ratio * 100.0, 1),
                "bw_percent": round(bw_ratio * 100.0, 1),
                "queue_percent": round(queue_ratio * 100.0, 1),
                "power_watts": round(host_power, 1),
                "ram_used_mb": int(alloc_ram),
                "ram_total_mb": int(spec["ram_mb"]),
                "vm_count": len(vms_here),
                "vms": vms_here,
            })

        self._current_obs = obs
        return obs, {
            "power_watts": total_power,
            "sla_violations": sla_violations,
            "active_shutdowns": active_shutdowns,
            "active_hosts": self.NUM_HOSTS - active_shutdowns,
            "hosts": hosts_detail,
        }

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.vm_host = self._initial_vm_placement()
        self.vm_last_migration_step = [-10] * self.NUM_VMS
        self.current_step = 0
        self.sim_time = 1.0
        self.cumulative_energy_joules = 0.0
        self.total_sla_throttling_sec = 0.0
        self.total_execution_sec = 0.0
        self.total_migrations = 0
        self.cooldown_skips = 0
        self.cap_skips = 0
        self.queued_vms = []
        self.woken_hosts = []
        self.safe_fallback_events = 0

        self._update_vm_demands()
        obs, agg = self._compute_host_metrics()
        info = {
            "step": 0,
            "sim_time": self.sim_time,
            "power_watts": round(agg["power_watts"], 2),
            "static_baseline_watts": self.STATIC_BASELINE_WATTS,
            "sla_violations": agg["sla_violations"],
            "sla_percent": 0.0,
            "migrations": 0,
            "active_shutdowns": agg["active_shutdowns"],
            "active_hosts": agg["active_hosts"],
            "edp": 0.0,
            "edp_mjs": 0.0,
            "total_energy_joules": 0.0,
            "hosts": agg["hosts"],
            "current_hosts": list(self.vm_host),
            "vm_last_migration_step": list(self.vm_last_migration_step),
            "queued_vms": [],
            "woken_hosts": [],
        }
        return obs, info

    def step(self, action: List[int] | np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        self.sim_time += self.STEP_DURATION_SEC
        prev_hosts = list(self.vm_host)

        # Compute current host RAM & MIPS occupancy prior to migrations
        host_ram_used = np.zeros(self.NUM_HOSTS, dtype=np.float64)
        host_mips_used = np.zeros(self.NUM_HOSTS, dtype=np.float64)
        was_sleeping = [True] * self.NUM_HOSTS
        for vm_id, h_id in enumerate(self.vm_host):
            host_ram_used[h_id] += self.vm_specs[vm_id]["ram_mb"]
            host_mips_used[h_id] += self.vm_specs[vm_id]["total_mips"] * self.vm_cpu_util[vm_id]
            was_sleeping[h_id] = False

        migrations_this_step = 0
        non_emergency_migrations = 0
        host_migration_counts = np.zeros(self.NUM_HOSTS, dtype=np.int32)
        self.queued_vms = []
        self.woken_hosts = []

        action_arr = [int(a) for a in action] if action is not None else list(self.vm_host)

        for vm_id in range(self.NUM_VMS):
            target_h = int(np.clip(action_arr[vm_id], 0, self.NUM_HOSTS - 1))
            curr_h = self.vm_host[vm_id]
            if target_h == curr_h:
                continue

            curr_cpu_ratio = host_mips_used[curr_h] / self.host_specs[curr_h]["total_mips"]
            curr_ram_ratio = host_ram_used[curr_h] / self.host_specs[curr_h]["ram_mb"]
            is_emergency = (curr_cpu_ratio >= self.SLA_CPU_THRESHOLD) or (curr_ram_ratio >= self.RAM_MASK_THRESHOLD)

            # Stability guard 1: 4-step migration cooldown per VM for non-emergency moves
            if not is_emergency and (self.current_step - self.vm_last_migration_step[vm_id]) < self.MIGRATION_COOLDOWN_STEPS:
                self.cooldown_skips += 1
                continue

            # Stability guard 2: Cap non-emergency migrations at 2 VMs per tick
            if not is_emergency and non_emergency_migrations >= self.MAX_NON_EMERGENCY_MIGRATIONS_PER_STEP:
                self.cap_skips += 1
                continue

            vm_ram = self.vm_specs[vm_id]["ram_mb"]
            vm_mips = self.vm_specs[vm_id]["total_mips"] * self.vm_cpu_util[vm_id]
            target_ram_cap = self.host_specs[target_h]["ram_mb"]

            # Enforce physical 95% RAM threshold on destination host (hard physical limit fallback)
            if host_ram_used[target_h] + vm_ram <= target_ram_cap * self.RAM_MASK_THRESHOLD:
                if was_sleeping[target_h]:
                    was_sleeping[target_h] = False
                    if target_h not in self.woken_hosts:
                        self.woken_hosts.append(target_h)
                host_ram_used[curr_h] -= vm_ram
                host_mips_used[curr_h] -= vm_mips
                host_ram_used[target_h] += vm_ram
                host_mips_used[target_h] += vm_mips
                self.vm_host[vm_id] = target_h
                self.vm_last_migration_step[vm_id] = self.current_step
                migrations_this_step += 1
                if not is_emergency:
                    non_emergency_migrations += 1
                host_migration_counts[curr_h] += 1
                host_migration_counts[target_h] += 1
            else:
                # Safe fallback: wake a sleeping host with enough RAM or queue the VM safely
                sleeping_candidates = [
                    h for h in range(self.NUM_HOSTS)
                    if was_sleeping[h] and host_ram_used[h] + vm_ram <= self.host_specs[h]["ram_mb"] * self.RAM_MASK_THRESHOLD
                ]
                if sleeping_candidates:
                    wake_h = sleeping_candidates[0]
                    was_sleeping[wake_h] = False
                    self.woken_hosts.append(wake_h)
                    self.safe_fallback_events += 1
                    host_ram_used[curr_h] -= vm_ram
                    host_mips_used[curr_h] -= vm_mips
                    host_ram_used[wake_h] += vm_ram
                    host_mips_used[wake_h] += vm_mips
                    self.vm_host[vm_id] = wake_h
                    self.vm_last_migration_step[vm_id] = self.current_step
                    migrations_this_step += 1
                    if not is_emergency:
                        non_emergency_migrations += 1
                    host_migration_counts[curr_h] += 1
                    host_migration_counts[wake_h] += 1
                else:
                    # Queue in place safely rather than crashing with OOM
                    self.queued_vms.append(vm_id)

        self._update_vm_demands()
        obs, agg = self._compute_host_metrics(host_migration_counts=host_migration_counts)

        power_watts = float(agg["power_watts"])
        sla_violations = int(agg["sla_violations"])
        active_shutdowns = int(agg["active_shutdowns"])
        active_hosts = int(agg["active_hosts"])

        self.total_migrations += migrations_this_step
        self.cumulative_energy_joules += power_watts * self.STEP_DURATION_SEC
        self.total_execution_sec += self.STEP_DURATION_SEC * self.NUM_HOSTS
        if sla_violations > 0:
            self.total_sla_throttling_sec += sla_violations * self.STEP_DURATION_SEC

        sla_percent = (
            (self.total_sla_throttling_sec / self.total_execution_sec) * 100.0
            if self.total_execution_sec > 0
            else 0.0
        )
        edp_js = self.cumulative_energy_joules * (self.sim_time / max(1, self.current_step))
        edp_mjs = edp_js / 1_000_000.0

        reward = -(
            self.ALPHA_POWER * power_watts
            + self.BETA_SLA * sla_violations
            + self.GAMMA_MIGRATION * migrations_this_step
            + self.DELTA_ACTIVE_HOST * active_hosts
        )
        done = self.current_step >= self.MAX_STEPS

        info = {
            "step": self.current_step,
            "sim_time": self.sim_time,
            "power_watts": round(power_watts, 2),
            "static_baseline_watts": self.STATIC_BASELINE_WATTS,
            "sla_violations": sla_violations,
            "sla_percent": round(sla_percent, 4),
            "migrations": migrations_this_step,
            "non_emergency_migrations": non_emergency_migrations,
            "active_shutdowns": active_shutdowns,
            "active_hosts": active_hosts,
            "edp": round(edp_js, 2),
            "edp_mjs": round(edp_mjs, 4),
            "total_energy_joules": round(self.cumulative_energy_joules, 2),
            "hosts": agg["hosts"],
            "prev_hosts": prev_hosts,
            "current_hosts": list(self.vm_host),
            "vm_last_migration_step": list(self.vm_last_migration_step),
            "queued_vms": list(self.queued_vms),
            "woken_hosts": list(self.woken_hosts),
            "safe_fallback_events": self.safe_fallback_events,
        }
        return obs, float(reward), done, False, info

    def action_masks(self) -> np.ndarray:
        mask = np.ones((self.NUM_VMS, self.NUM_HOSTS), dtype=bool)
        ram_util = self._current_obs[self.NUM_HOSTS : 2 * self.NUM_HOSTS]
        queue_ratio = self._current_obs[3 * self.NUM_HOSTS : 4 * self.NUM_HOSTS]

        for h in range(self.NUM_HOSTS):
            if ram_util[h] >= self.RAM_MASK_THRESHOLD:
                mask[:, h] = False

        # Safe fallback guard: if all active hosts exceed 95% RAM, wake a sleeping host or queue
        if not np.any(mask):
            sleeping_hosts = [h for h in range(self.NUM_HOSTS) if queue_ratio[h] <= 0.001]
            if sleeping_hosts:
                best_wake = min(sleeping_hosts, key=lambda h: float(ram_util[h]))
                mask[:, best_wake] = True
            else:
                best_host = int(np.argmin(ram_util + 0.25 * queue_ratio))
                mask[:, best_host] = True

        for vm in range(self.NUM_VMS):
            if not np.any(mask[vm]):
                mask[vm, int(np.argmin(ram_util))] = True

        return mask.reshape(-1)

    def close(self) -> None:
        pass


class HybridSimulationBridge:
    """
    Connects to Java CloudSimEnvServer over ZeroMQ when reachable and using standard
    workload; seamlessly falls back to `PythonDatacenterEnv` (SPECpower_ssj2008) on
    cloud tiers without JVM or when running custom/surge/comparative traces.
    """

    def __init__(
        self,
        server_endpoint: str = "tcp://127.0.0.1:5555",
        workload_pattern: str = "sinusoidal",
        noise_std: float = 0.0,
        custom_workload: Optional[List[float]] = None,
        prefer_java_ipc: bool = False,
        seed: int = 42,
    ):
        self.engine_mode = "python_specpower"
        self._java_env: Optional[CloudSimEnv] = None
        self._py_env: Optional[PythonDatacenterEnv] = None
        self.prev_hosts = [i % 10 for i in range(20)]

        use_java = (
            prefer_java_ipc
            and (workload_pattern in ("sinusoidal", "default"))
            and not custom_workload
            and noise_std == 0.0
            and is_java_ipc_reachable(server_endpoint, timeout_sec=0.15)
        )
        if use_java:
            try:
                self._java_env = CloudSimEnv(server_endpoint=server_endpoint, timeout_ms=2000)
                self.engine_mode = "cloudsim_java_ipc"
            except Exception:
                self._java_env = None

        if self._java_env is None:
            self._py_env = PythonDatacenterEnv(
                workload_pattern=workload_pattern,
                noise_std=noise_std,
                custom_workload=custom_workload,
                seed=seed,
            )

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if self._java_env is not None:
            obs, info = self._java_env.reset(seed=seed)
            self.prev_hosts = [i % 10 for i in range(20)]
            info["static_baseline_watts"] = 1250.0
            info["edp_mjs"] = round(float(info.get("edp", 0.0)) / 1_000_000.0, 4)
            return obs, info
        return self._py_env.reset(seed=seed)

    def step(self, action: List[int] | np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._java_env is not None:
            obs, reward, terminated, truncated, info = self._java_env.step(action)
            curr = [int(a) for a in action]
            info["prev_hosts"] = list(self.prev_hosts)
            info["current_hosts"] = curr
            info["static_baseline_watts"] = 1250.0
            info["edp_mjs"] = round(float(info.get("edp", 0.0)) / 1_000_000.0, 4)
            self.prev_hosts = curr
            return obs, reward, terminated, truncated, info
        return self._py_env.step(action)

    def action_masks(self) -> np.ndarray:
        if self._java_env is not None:
            return self._java_env.action_masks()
        return self._py_env.action_masks()

    def close(self) -> None:
        if self._java_env is not None:
            self._java_env.close()
        if self._py_env is not None:
            self._py_env.close()
