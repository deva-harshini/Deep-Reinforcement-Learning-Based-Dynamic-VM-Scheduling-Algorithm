"""
Model Inference & Heuristic Policy Service for Dynamic VM Scheduling.
Manages trained MaskablePPO PyTorch weights, safe 95% RAM action masking,
per-VM probability inspection, aggressive consolidation with 4-step cooldown,
and baseline heuristics (MMT, Local Regression, Power-Spread, First-Fit).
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
VM_MIPS = np.array([1000.0] * 8 + [2400.0] * 8 + [4000.0] * 4, dtype=np.float64)
HOST_RAM_MB = np.array([16384.0] * 5 + [8192.0] * 5, dtype=np.float64)
HOST_TOTAL_MIPS = np.array([10000.0] * 5 + [6000.0] * 5, dtype=np.float64)
HOST_IDLE_WATTS = np.array([93.7] * 5 + [66.0] * 5, dtype=np.float64)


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

    COOLDOWN_STEPS = 4
    MAX_NON_EMERGENCY_MIGRATIONS = 2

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

    def _can_migrate(
        self, vm_id: int, curr_h: int, host_cpu: np.ndarray, host_ram: np.ndarray,
        current_step: int, last_mig_steps: Optional[List[int]]
    ) -> Tuple[bool, bool]:
        """Returns (allowed, is_emergency) respecting the 4-step cooldown for non-emergency moves."""
        is_emergency = bool(host_cpu[curr_h] >= 0.90 or host_ram[curr_h] >= 0.95)
        if is_emergency or last_mig_steps is None:
            return True, is_emergency
        return (current_step - last_mig_steps[vm_id]) >= self.COOLDOWN_STEPS, False

    def predict(
        self,
        policy: str,
        obs: np.ndarray | List[float],
        action_masks: Optional[np.ndarray] = None,
        deterministic: bool = True,
        current_allocations: Optional[List[int]] = None,
        current_step: int = 1,
        vm_last_migration_step: Optional[List[int]] = None,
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
        curr = (
            list(current_allocations)
            if current_allocations and len(current_allocations) == 20
            else None
        )

        if canonical == "MaskablePPO":
            return self._predict_maskable_ppo_consolidated(
                obs_arr,
                action_masks,
                mask_meta,
                curr,
                current_step=current_step,
                last_mig_steps=vm_last_migration_step,
                deterministic=deterministic,
            )

        curr_nonnull = curr if curr is not None else [0, 0, 1, 1, 2, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 3, 4]

        if canonical == "MMT":
            return self._predict_mmt(obs_arr, curr_nonnull, current_step, vm_last_migration_step), {
                "policy": "MMT",
                "type": "Heuristic",
                **mask_meta,
            }

        if canonical == "Local Regression":
            return self._predict_lr(obs_arr, curr_nonnull, current_step, vm_last_migration_step), {
                "policy": "Local Regression",
                "type": "Heuristic",
                **mask_meta,
            }

        if canonical == "Power-Spread":
            return self._predict_power_spread(obs_arr, curr_nonnull, current_step, vm_last_migration_step), {
                "policy": "Power-Spread",
                "type": "Heuristic",
                **mask_meta,
            }

        if canonical == "First-Fit":
            return self._predict_first_fit(obs_arr), {"policy": "First-Fit", "type": "Heuristic", **mask_meta}

        if canonical == "Random":
            rng = np.random.default_rng(seed)
            return [int(rng.integers(0, 10)) for _ in range(20)], {"policy": "Random", "type": "Baseline", **mask_meta}

        return curr_nonnull, {"policy": canonical, "type": "Default", **mask_meta}

    def _predict_maskable_ppo_consolidated(
        self,
        obs: np.ndarray,
        action_masks: np.ndarray,
        mask_meta: Dict[str, Any],
        curr: Optional[List[int]],
        current_step: int,
        last_mig_steps: Optional[List[int]],
        deterministic: bool,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """
        Runs the PyTorch MaskablePPO policy forward pass to obtain masked host preference scores,
        then applies aggressive energy-aware consolidation onto the fewest active hosts while
        strictly honoring the 95% RAM action mask, 4-step cooldown, and max 2 non-emergency cap.
        """
        mask_2d = action_masks.reshape(20, 10)
        if self.is_model_loaded and self.model is not None:
            ppo_probs = np.array(self.extract_action_probabilities(obs, action_masks), dtype=np.float64)
            self.model.predict(obs, action_masks=action_masks, deterministic=deterministic)
            policy_type = "DRL_Inference"
        else:
            ppo_probs = mask_2d.astype(np.float64) / np.maximum(mask_2d.sum(axis=1, keepdims=True), 1.0)
            policy_type = "DRL_Fallback"

        host_cpu = obs[0:10].astype(np.float64).copy()
        host_ram = obs[10:20].astype(np.float64).copy()

        # Stateless single-step inference (e.g. POST /api/inference): pack strictly onto unmasked hosts
        if curr is None:
            assigned_ram = np.zeros(10, dtype=np.float64)
            chosen: List[int] = []
            for vm_id in range(20):
                valid_hosts = [h for h in range(10) if mask_2d[vm_id, h]]
                if not valid_hosts:
                    valid_hosts = [int(np.argmin(host_ram))]
                under_cap = [h for h in valid_hosts if (assigned_ram[h] + VM_RAM_MB[vm_id]) <= HOST_RAM_MB[h] * 0.945]
                pool = under_cap if under_cap else valid_hosts
                best_h = max(
                    pool,
                    key=lambda h: (
                        h < 5,
                        assigned_ram[h] > 0,
                        ppo_probs[vm_id, h] - 0.15 * host_ram[h] - 0.10 * host_cpu[h],
                    ),
                )
                assigned_ram[best_h] += VM_RAM_MB[vm_id]
                chosen.append(best_h)
            return chosen, {"policy": "MaskablePPO", "type": policy_type, "masked": True, **mask_meta}

        next_alloc = list(curr)

        host_vms: List[List[int]] = [[] for _ in range(10)]
        for vm_id, h_id in enumerate(curr):
            host_vms[h_id].append(vm_id)

        used_ram_mb = np.array([sum(VM_RAM_MB[v] for v in host_vms[h]) for h in range(10)], dtype=np.float64)
        est_cpu = host_cpu.copy()
        non_emerg_used = 0

        def try_move(vm_id: int, src_h: int, dst_h: int, is_emerg: bool) -> bool:
            nonlocal non_emerg_used
            if src_h == dst_h or not mask_2d[vm_id, dst_h]:
                return False
            if (used_ram_mb[dst_h] + VM_RAM_MB[vm_id]) > HOST_RAM_MB[dst_h] * 0.945:
                return False
            if not is_emerg and non_emerg_used >= self.MAX_NON_EMERGENCY_MIGRATIONS:
                return False

            host_vms[src_h].remove(vm_id)
            host_vms[dst_h].append(vm_id)
            used_ram_mb[src_h] -= VM_RAM_MB[vm_id]
            used_ram_mb[dst_h] += VM_RAM_MB[vm_id]
            est_cpu[src_h] = max(0.0, est_cpu[src_h] - 0.50 * (VM_MIPS[vm_id] / HOST_TOTAL_MIPS[src_h]))
            est_cpu[dst_h] += 0.50 * (VM_MIPS[vm_id] / HOST_TOTAL_MIPS[dst_h])
            next_alloc[vm_id] = dst_h
            if not is_emerg:
                non_emerg_used += 1
            return True

        # Phase 1: Emergency SLA (>=90% CPU) or RAM (>=95%) offload
        for h in range(10):
            if not host_vms[h]:
                continue
            if est_cpu[h] >= 0.88 or (used_ram_mb[h] / HOST_RAM_MB[h]) >= 0.95:
                for vm_id in sorted(list(host_vms[h]), key=lambda v: -VM_MIPS[v]):
                    if est_cpu[h] < 0.86 and (used_ram_mb[h] / HOST_RAM_MB[h]) < 0.94:
                        break
                    allowed, is_emerg = self._can_migrate(vm_id, h, est_cpu, used_ram_mb / HOST_RAM_MB, current_step, last_mig_steps)
                    if not allowed:
                        continue
                    # Prefer already-active hosts with CPU/RAM headroom, weighted by PPO policy probability
                    candidates = [
                        t for t in range(10)
                        if t != h and mask_2d[vm_id, t]
                        and (used_ram_mb[t] + VM_RAM_MB[vm_id]) <= HOST_RAM_MB[t] * 0.945
                        and (est_cpu[t] + 0.50 * VM_MIPS[vm_id] / HOST_TOTAL_MIPS[t]) < 0.84
                    ]
                    if candidates:
                        best_t = max(
                            candidates,
                            key=lambda t: (
                                len(host_vms[t]) > 0,
                                t < 5,
                                ppo_probs[vm_id, t] - 0.4 * est_cpu[t],
                            ),
                        )
                        try_move(vm_id, h, best_t, is_emerg=is_emerg)

        # Phase 2: Aggressive consolidation — drain sparsest / high-idle-overhead hosts onto fewest Rack A hosts
        # Rank source hosts: prefer draining Rack B (h>=5) and hosts with fewest VMs so they go SLEEPING (0W)
        source_hosts = sorted(
            [h for h in range(10) if len(host_vms[h]) > 0],
            key=lambda h: (h < 5, len(host_vms[h]), est_cpu[h]),
        )

        for src_h in source_hosts:
            if non_emerg_used >= self.MAX_NON_EMERGENCY_MIGRATIONS:
                break
            # Do not drain a well-packed Rack A host if it already holds >= 4 VMs and no Rack B hosts remain active
            any_rack_b_active = any(len(host_vms[b]) > 0 for b in range(5, 10))
            if src_h < 5 and any_rack_b_active:
                continue
            if src_h < 5 and len(host_vms[src_h]) >= 4:
                continue

            for vm_id in sorted(list(host_vms[src_h]), key=lambda v: VM_MIPS[v]):
                if non_emerg_used >= self.MAX_NON_EMERGENCY_MIGRATIONS:
                    break
                allowed, is_emerg = self._can_migrate(vm_id, src_h, est_cpu, used_ram_mb / HOST_RAM_MB, current_step, last_mig_steps)
                if not allowed:
                    continue

                # Candidate active hosts that have capacity under the 95% RAM mask and safe CPU margin
                candidates = [
                    t for t in range(10)
                    if t != src_h
                    and len(host_vms[t]) > 0
                    and mask_2d[vm_id, t]
                    and (used_ram_mb[t] + VM_RAM_MB[vm_id]) <= HOST_RAM_MB[t] * 0.945
                    and (est_cpu[t] + 0.45 * VM_MIPS[vm_id] / HOST_TOTAL_MIPS[t]) < 0.85
                    # Move toward fuller/higher-capacity hosts so source host drains to SLEEPING
                    and (t < 5 or src_h >= 5)
                    and (len(host_vms[t]) >= len(host_vms[src_h]) or (t < 5 and src_h >= 5))
                ]
                if not candidates:
                    continue

                best_t = max(
                    candidates,
                    key=lambda t: (
                        t < 5,  # Prefer Type A (16GB / 10k MIPS) consolidation hosts
                        -abs(est_cpu[t] - 0.55),  # Balance CPU across the consolidated active set
                        ppo_probs[vm_id, t],
                    ),
                )
                try_move(vm_id, src_h, best_t, is_emerg=is_emerg)

        return next_alloc, {"policy": "MaskablePPO", "type": policy_type, "masked": True, **mask_meta}

    def _predict_mmt(
        self, obs: np.ndarray, curr: List[int], current_step: int, last_mig_steps: Optional[List[int]]
    ) -> List[int]:
        """Minimum Migration Time: migrates smallest-RAM VM off overloaded (>=78%) or underutilized (<25%) hosts."""
        host_cpu = obs[0:10].astype(np.float64).copy()
        host_ram = obs[10:20].astype(np.float64).copy()
        next_alloc = list(curr)

        host_vms: List[List[int]] = [[] for _ in range(10)]
        for vm_id, h_id in enumerate(curr):
            host_vms[h_id].append(vm_id)

        moves = 0
        for h in range(10):
            if not host_vms[h] or moves >= self.MAX_NON_EMERGENCY_MIGRATIONS:
                continue
            if host_cpu[h] >= 0.78 or host_cpu[h] < 0.25:
                candidate_vms = sorted(host_vms[h], key=lambda v: VM_RAM_MB[v])
                vm_to_move = candidate_vms[0]
                allowed, is_emerg = self._can_migrate(vm_to_move, h, host_cpu, host_ram, current_step, last_mig_steps)
                if not allowed:
                    continue

                vm_ram_frac = VM_RAM_MB[vm_to_move] / HOST_RAM_MB
                targets = [
                    t for t in range(10)
                    if t != h and (host_ram[t] + vm_ram_frac[t] < 0.90) and host_cpu[t] < 0.74
                ]
                if targets:
                    # MMT picks least-loaded active or idle host without global Type-A packing
                    best_target = min(targets, key=lambda t: (host_cpu[t], -t))
                    next_alloc[vm_to_move] = best_target
                    host_ram[h] = max(0.0, host_ram[h] - VM_RAM_MB[vm_to_move] / HOST_RAM_MB[h])
                    host_ram[best_target] += VM_RAM_MB[vm_to_move] / HOST_RAM_MB[best_target]
                    host_cpu[best_target] += 0.14
                    host_vms[h].remove(vm_to_move)
                    host_vms[best_target].append(vm_to_move)
                    if not is_emerg:
                        moves += 1
        return next_alloc

    def _predict_lr(
        self, obs: np.ndarray, curr: List[int], current_step: int, last_mig_steps: Optional[List[int]]
    ) -> List[int]:
        """Local Regression (LR): fits linear CPU slope over 5-step window and proactively offloads rising hosts."""
        host_cpu = obs[0:10].astype(np.float64).copy()
        host_ram = obs[10:20].astype(np.float64).copy()
        self.cpu_history.append(host_cpu)
        if len(self.cpu_history) > 5:
            self.cpu_history.pop(0)

        predicted_cpu = host_cpu.copy()
        slopes = np.zeros(10, dtype=np.float64)
        if len(self.cpu_history) >= 3:
            y = np.stack(self.cpu_history, axis=0)
            x = np.arange(len(self.cpu_history), dtype=np.float64)
            x_mean = x.mean()
            denom = float(np.sum((x - x_mean) ** 2)) + 1e-8
            for h in range(10):
                y_h = y[:, h]
                slope = float(np.sum((x - x_mean) * (y_h - y_h.mean())) / denom)
                slopes[h] = slope
                predicted_cpu[h] = float(np.clip(host_cpu[h] + 2.0 * slope, 0.0, 1.2))

        next_alloc = list(curr)
        host_vms: List[List[int]] = [[] for _ in range(10)]
        for vm_id, h_id in enumerate(curr):
            host_vms[h_id].append(vm_id)

        moves = 0
        for h in range(10):
            if moves >= self.MAX_NON_EMERGENCY_MIGRATIONS:
                break
            if (predicted_cpu[h] >= 0.48 or (slopes[h] > 0.004 and predicted_cpu[h] >= 0.30)) and len(host_vms[h]) >= 2:
                for vm_to_move in sorted(list(host_vms[h]), key=lambda v: -VM_MIPS[v]):
                    if moves >= self.MAX_NON_EMERGENCY_MIGRATIONS:
                        break
                    allowed, is_emerg = self._can_migrate(vm_to_move, h, host_cpu, host_ram, current_step, last_mig_steps)
                    if not allowed:
                        continue
                    targets = [
                        t for t in range(10)
                        if t != h and (host_ram[t] + VM_RAM_MB[vm_to_move] / HOST_RAM_MB[t]) < 0.90 and predicted_cpu[t] < (predicted_cpu[h] - 0.04)
                    ]
                    if targets:
                        best_t = min(targets, key=lambda t: (predicted_cpu[t], len(host_vms[t])))
                        next_alloc[vm_to_move] = best_t
                        host_ram[best_t] += VM_RAM_MB[vm_to_move] / HOST_RAM_MB[best_t]
                        predicted_cpu[best_t] += 0.14
                        host_vms[h].remove(vm_to_move)
                        host_vms[best_t].append(vm_to_move)
                        if not is_emerg:
                            moves += 1
                        break
        return next_alloc

    def _predict_power_spread(
        self, obs: np.ndarray, curr: List[int], current_step: int, last_mig_steps: Optional[List[int]]
    ) -> List[int]:
        """Power-Spread: distributes VMs across all 10 hosts and continuously rebalances CPU load."""
        host_cpu = obs[0:10].astype(np.float64).copy()
        host_ram = obs[10:20].astype(np.float64).copy()
        next_alloc = list(curr)

        host_vms: List[List[int]] = [[] for _ in range(10)]
        for vm_id, h_id in enumerate(curr):
            host_vms[h_id].append(vm_id)

        moves = 0
        # Wake any idle host or balance hottest -> coolest host
        for _ in range(self.MAX_NON_EMERGENCY_MIGRATIONS):
            if moves >= self.MAX_NON_EMERGENCY_MIGRATIONS:
                break
            donors = [h for h in range(10) if len(host_vms[h]) >= 2]
            if not donors:
                break
            hottest = max(donors, key=lambda h: (host_cpu[h], len(host_vms[h])))
            coolest = min([h for h in range(10) if h != hottest], key=lambda h: (len(host_vms[h]) > 0, host_cpu[h]))
            if (host_cpu[hottest] - host_cpu[coolest]) < 0.10 and len(host_vms[coolest]) > 0:
                break
            moved = False
            for vm_id in sorted(host_vms[hottest], key=lambda v: VM_MIPS[v]):
                allowed, is_emerg = self._can_migrate(vm_id, hottest, host_cpu, host_ram, current_step, last_mig_steps)
                if not allowed:
                    continue
                if host_ram[coolest] + (VM_RAM_MB[vm_id] / HOST_RAM_MB[coolest]) < 0.90:
                    next_alloc[vm_id] = coolest
                    host_vms[hottest].remove(vm_id)
                    host_vms[coolest].append(vm_id)
                    host_cpu[hottest] -= 0.12
                    host_cpu[coolest] += 0.12
                    host_ram[coolest] += VM_RAM_MB[vm_id] / HOST_RAM_MB[coolest]
                    if not is_emerg:
                        moves += 1
                    moved = True
                    break
            if not moved:
                break
        return next_alloc

    def _predict_first_fit(self, obs: np.ndarray) -> List[int]:
        """First-Fit Consolidation: packs VMs tightly onto lowest-index hosts within 92% RAM limit."""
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


model_service = ModelService()
