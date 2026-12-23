"""
Model Inference & Heuristic Policy Service for Dynamic VM Scheduling.
Manages trained MaskablePPO PyTorch weights, safe 95% RAM action masking,
per-VM probability inspection, and realistic baseline heuristics (MMT, LR, Power-Spread, First-Fit).
"""

import os
import sys
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sb3_contrib import MaskablePPO

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


VM_RAM_MB = np.array([2048.0] * 8 + [4096.0] * 12, dtype=np.float64)
HOST_RAM_MB = np.array([16384.0] * 5 + [8192.0] * 5, dtype=np.float64)


def normalize_algorithm_name(raw_name: Optional[str]) -> str:
    """Normalizes short or descriptive policy names into canonical algorithm keys."""
    if not raw_name:
        return "MaskablePPO"
    s = raw_name.strip().lower()
    if "ppo" in s or "drl" in s or "masked" in s:
        return "MaskablePPO"
    if "mmt" in s or "minimum migration" in s:
        return "MMT"
    if "local regression" in s or s == "lr" or "lr)" in s or "trend" in s:
        return "Local Regression"
    if "power-spread" in s or "spread" in s:
        return "Power-Spread"
    if "first-fit" in s or "first fit" in s:
        return "First-Fit"
    if "random" in s:
        return "Random"
    return "MaskablePPO"


class ModelService:
    """Manages MaskablePPO checkpoint inference and classical cloud heuristics."""

    AVAILABLE_POLICIES = [
        "MaskablePPO",
        "MMT",
        "Local Regression",
        "Power-Spread",
    ]

    ALL_SUPPORTED_POLICIES = [
        "MaskablePPO",
        "MMT",
        "Local Regression",
        "Power-Spread",
        "First-Fit",
        "Random",
    ]

    def __init__(self, model_path: Optional[str] = None):
        self.candidate_paths = [
            model_path,
            os.path.join(PROJECT_ROOT, "models", "ppo_vm_scheduler", "ppo_vm_final.zip"),
            os.path.join(PROJECT_ROOT, "web_backend", "models", "ppo_vm_final.zip"),
        ]
        self.model_path: Optional[str] = None
        self.model: Optional[MaskablePPO] = None
        self.is_model_loaded = False
        self.cpu_history: List[np.ndarray] = []
        self._load_model()

    def _load_model(self) -> None:
        for path in self.candidate_paths:
            if path and os.path.exists(path):
                try:
                    self.model = MaskablePPO.load(path, env=None, device="cpu")
                    self.model_path = path
                    self.is_model_loaded = True
                    print(f"[MODEL_SERVICE] Loaded MaskablePPO checkpoint: {path}")
                    return
                except Exception as e:
                    print(f"[MODEL_SERVICE] Warning: Failed loading {path}: {e}")

        print("[MODEL_SERVICE] Warning: Checkpoint missing; using safe masked fallback policy.")
        self.is_model_loaded = False

    def reset_history(self) -> None:
        self.cpu_history.clear()

    def compute_action_masks_with_info(
        self, obs: np.ndarray | List[float], num_hosts: int = 10, num_vms: int = 20
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Computes action masks (hosts >= 95% RAM marked 0 / False) with a safe fallback guard:
        if all active hosts exceed 95% RAM, wakes a sleeping host or queues onto the least-loaded host.
        """
        obs_arr = np.nan_to_num(np.asarray(obs, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        mask = np.ones((num_vms, num_hosts), dtype=bool)
        ram_util = obs_arr[num_hosts : 2 * num_hosts] if len(obs_arr) >= 2 * num_hosts else np.zeros(num_hosts)
        queue_ratio = obs_arr[3 * num_hosts : 4 * num_hosts] if len(obs_arr) >= 4 * num_hosts else np.zeros(num_hosts)

        masked_hosts = []
        active_hosts = []
        sleeping_hosts = []

        for h in range(num_hosts):
            is_sleeping = float(queue_ratio[h]) <= 0.001 and float(ram_util[h]) <= 0.01
            if is_sleeping:
                sleeping_hosts.append(h)
            else:
                active_hosts.append(h)

            if float(ram_util[h]) >= 0.95:
                mask[:, h] = False
                masked_hosts.append(h)

        safe_fallback_triggered = False
        fallback_reason = None

        all_active_saturated = len(active_hosts) > 0 and all(float(ram_util[h]) >= 0.95 for h in active_hosts)
        if all_active_saturated and sleeping_hosts:
            best_wake = min(sleeping_hosts, key=lambda h: float(ram_util[h]))
            mask[:, best_wake] = True
            safe_fallback_triggered = True
            fallback_reason = f"All active hosts >=95% RAM; woke sleeping Host-{best_wake:02d}"

        if not np.any(mask):
            safe_fallback_triggered = True
            if sleeping_hosts:
                best_wake = min(sleeping_hosts, key=lambda h: float(ram_util[h]))
                mask[:, best_wake] = True
                fallback_reason = f"All hosts >=95% RAM; woke Host-{best_wake:02d}"
            else:
                best_host = int(np.argmin(ram_util + 0.25 * queue_ratio))
                mask[:, best_host] = True
                fallback_reason = f"All hosts >=95% RAM; queued to lowest-load Host-{best_host:02d}"

        host_mask = [1 if bool(np.any(mask[:, h])) else 0 for h in range(num_hosts)]
        return mask.reshape(-1), {
            "host_mask": host_mask,
            "masked_hosts": masked_hosts,
            "sleeping_hosts": sleeping_hosts,
            "safe_fallback_triggered": safe_fallback_triggered,
            "fallback_reason": fallback_reason,
        }

    def compute_action_masks(self, obs: np.ndarray | List[float], num_hosts: int = 10, num_vms: int = 20) -> np.ndarray:
        mask, _ = self.compute_action_masks_with_info(obs, num_hosts=num_hosts, num_vms=num_vms)
        return mask

    def extract_action_probabilities(
        self, obs: np.ndarray, action_masks: np.ndarray
    ) -> List[List[float]]:
        """Extracts real softmax policy probabilities per VM from MaskablePPO after applying action masks."""
        if not self.is_model_loaded or self.model is None:
            # Uniform over valid masked hosts if model is absent
            mask_2d = action_masks.reshape(20, 10).astype(np.float64)
            row_sums = np.maximum(mask_2d.sum(axis=1, keepdims=True), 1.0)
            return np.round(mask_2d / row_sums, 4).tolist()

        obs_clean = np.nan_to_num(obs.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        obs_tensor, _ = self.model.policy.obs_to_tensor(obs_clean.reshape(1, -1))
        dist = self.model.policy.get_distribution(obs_tensor)
        dist.apply_masking(action_masks)
        probs = [
            np.nan_to_num(d.probs.detach().cpu().numpy()[0], nan=0.0).round(4).tolist()
            for d in dist.distributions
        ]
        return probs

    def predict(
        self,
        policy: str,
        obs: np.ndarray | List[float],
        action_masks: Optional[np.ndarray] = None,
        deterministic: bool = True,
        current_allocations: Optional[List[int]] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[int], Dict[str, Any]]:
        obs_arr = np.nan_to_num(np.asarray(obs, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if len(obs_arr) != 40:
            raise ValueError(f"Observation vector must have length 40, received {len(obs_arr)}")

        if action_masks is None:
            action_masks, mask_meta = self.compute_action_masks_with_info(obs_arr)
        else:
            _, mask_meta = self.compute_action_masks_with_info(obs_arr)

        canonical = normalize_algorithm_name(policy)
        curr = list(current_allocations) if current_allocations and len(current_allocations) == 20 else [i % 10 for i in range(20)]

        if canonical == "MaskablePPO":
            if self.is_model_loaded and self.model is not None:
                action, _ = self.model.predict(obs_arr, action_masks=action_masks, deterministic=deterministic)
                action_list = [int(a) for a in action]
                return action_list, {"policy": "MaskablePPO", "type": "DRL_Inference", "masked": True, **mask_meta}
            return self._intelligent_drl_fallback(obs_arr, action_masks, mask_meta)

        if canonical == "MMT":
            return self._predict_mmt(obs_arr, curr), {"policy": "MMT", "type": "Heuristic", **mask_meta}

        if canonical == "Local Regression":
            return self._predict_lr(obs_arr, curr), {"policy": "Local Regression", "type": "Heuristic", **mask_meta}

        if canonical == "Power-Spread":
            return self._predict_power_spread(obs_arr), {"policy": "Power-Spread", "type": "Heuristic", **mask_meta}

        if canonical == "First-Fit":
            return self._predict_first_fit(obs_arr), {"policy": "First-Fit", "type": "Heuristic", **mask_meta}

        if canonical == "Random":
            rng = np.random.default_rng(seed)
            return [int(rng.integers(0, 10)) for _ in range(20)], {"policy": "Random", "type": "Baseline", **mask_meta}

        return curr, {"policy": canonical, "type": "Default", **mask_meta}

    def _predict_mmt(self, obs: np.ndarray, curr: List[int]) -> List[int]:
        """Minimum Migration Time: migrates smallest-RAM VM off overloaded (>=85%) or underutilized (<20%) hosts."""
        host_cpu = obs[0:10].copy()
        host_ram = obs[10:20].copy()
        next_alloc = list(curr)

        host_vms: List[List[int]] = [[] for _ in range(10)]
        for vm_id, h_id in enumerate(curr):
            host_vms[h_id].append(vm_id)

        # Pick destination hosts with headroom (prefer active Rack A/B hosts under 75% CPU & 85% RAM)
        for h in range(10):
            if not host_vms[h]:
                continue
            if host_cpu[h] >= 0.85 or (host_cpu[h] < 0.20 and len(host_vms[h]) <= 2):
                # Select smallest-RAM VM first for minimum migration time
                candidate_vms = sorted(host_vms[h], key=lambda v: VM_RAM_MB[v])
                vm_to_move = candidate_vms[0]
                vm_ram_frac = VM_RAM_MB[vm_to_move] / HOST_RAM_MB

                # Find host with sufficient RAM & moderate CPU (avoid waking sleeping unless needed)
                targets = [
                    t for t in range(10)
                    if t != h and (host_ram[t] + vm_ram_frac[t] < 0.90) and host_cpu[t] < 0.78
                ]
                if targets:
                    best_target = max(targets, key=lambda t: (len(host_vms[t]) > 0, -host_cpu[t]))
                    next_alloc[vm_to_move] = best_target
                    host_ram[h] = max(0.0, host_ram[h] - VM_RAM_MB[vm_to_move] / HOST_RAM_MB[h])
                    host_ram[best_target] += VM_RAM_MB[vm_to_move] / HOST_RAM_MB[best_target]
                    host_cpu[best_target] += 0.15
                    host_vms[h].remove(vm_to_move)
                    host_vms[best_target].append(vm_to_move)
        return next_alloc

    def _predict_lr(self, obs: np.ndarray, curr: List[int]) -> List[int]:
        """Local Regression (LR): fits linear CPU slope over window and proactively migrates before SLA breach."""
        host_cpu = obs[0:10].copy()
        host_ram = obs[10:20].copy()
        self.cpu_history.append(host_cpu)
        if len(self.cpu_history) > 5:
            self.cpu_history.pop(0)

        predicted_cpu = host_cpu.copy()
        if len(self.cpu_history) >= 3:
            y = np.stack(self.cpu_history, axis=0)  # (T, 10)
            x = np.arange(len(self.cpu_history), dtype=np.float64)
            x_mean = x.mean()
            denom = float(np.sum((x - x_mean) ** 2)) + 1e-8
            for h in range(10):
                y_h = y[:, h]
                slope = float(np.sum((x - x_mean) * (y_h - y_h.mean())) / denom)
                predicted_cpu[h] = float(np.clip(host_cpu[h] + slope, 0.0, 1.2))

        next_alloc = list(curr)
        host_vms: List[List[int]] = [[] for _ in range(10)]
        for vm_id, h_id in enumerate(curr):
            host_vms[h_id].append(vm_id)

        for h in range(10):
            if predicted_cpu[h] >= 0.82 and host_vms[h]:
                vm_to_move = max(host_vms[h], key=lambda v: v)  # offload heaviest VM to drop CPU quickly
                targets = [
                    t for t in range(10)
                    if t != h and (host_ram[t] + VM_RAM_MB[vm_to_move] / HOST_RAM_MB[t]) < 0.88 and predicted_cpu[t] < 0.72
                ]
                if targets:
                    best_t = min(targets, key=lambda t: (predicted_cpu[t], t))
                    next_alloc[vm_to_move] = best_t
                    host_ram[best_t] += VM_RAM_MB[vm_to_move] / HOST_RAM_MB[best_t]
                    predicted_cpu[best_t] += 0.18
        return next_alloc

    def _predict_power_spread(self, obs: np.ndarray) -> List[int]:
        """Power-Spread: distributes VMs across all 10 hosts to balance thermal/CPU load evenly."""
        return [i % 10 for i in range(20)]

    def _predict_first_fit(self, obs: np.ndarray) -> List[int]:
        """First-Fit Consolidation: packs VMs tightly onto lowest-index Rack A/B hosts within RAM limit."""
        alloc = []
        used_ram = np.zeros(10, dtype=np.float64)
        for v in range(20):
            placed = 0
            for h in range(10):
                if used_ram[h] + VM_RAM_MB[v] <= HOST_RAM_MB[h] * 0.92:
                    used_ram[h] += VM_RAM_MB[v]
                    placed = h
                    break
            alloc.append(placed)
        return alloc

    def _intelligent_drl_fallback(
        self, obs: np.ndarray, action_masks: np.ndarray, mask_meta: Dict[str, Any]
    ) -> Tuple[List[int], Dict[str, Any]]:
        mask_2d = action_masks.reshape(20, 10)
        action_list = []
        host_ram = obs[10:20].copy()
        host_cpu = obs[0:10].copy()

        for vm_id in range(20):
            valid_hosts = [h for h in range(10) if mask_2d[vm_id, h]]
            if not valid_hosts:
                valid_hosts = [int(np.argmin(host_ram))]
            scored_hosts = sorted(valid_hosts, key=lambda h: (host_ram[h] > 0.85, host_cpu[h], h))
            chosen = scored_hosts[0]
            action_list.append(chosen)
            host_ram[chosen] += VM_RAM_MB[vm_id] / HOST_RAM_MB[chosen]

        return action_list, {"policy": "MaskablePPO_Fallback", "type": "DRL_Fallback", "masked": True, **mask_meta}


model_service = ModelService()
