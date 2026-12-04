"""
SDV-DGGF-DAG: Generalized Speculative Schedule Drafting with Consensus-Guided Graph Fixing
for Resource-Constrained DAG Scheduling (JSSP, AI-Agent Orchestration, Airline Disruption Recovery).

Pure Python + NumPy implementation (CPU-verified, zero external DL/solver dependencies).
"""

from __future__ import annotations

import bisect
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * (x ** 3))))


def _layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def _norm_prio(v: np.ndarray) -> np.ndarray:
    std = float(np.std(v))
    return ((v - float(np.mean(v))) / max(std, 1e-6)).astype(np.float32)


def wilcoxon_signed_rank_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value (exact normal approx with tie correction)."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    diff = diff[np.abs(diff) > 1e-12]
    n = len(diff)
    if n == 0:
        return 1.0
    abs_d = np.abs(diff)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i + 1
        while j < n and abs(abs_d[order[j]] - abs_d[order[i]]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        t_cnt = j - i
        if t_cnt > 1:
            tie_corr += t_cnt * (t_cnt * t_cnt - 1.0)
        i = j
    w_pos = float(np.sum(ranks[diff > 0]))
    w_neg = float(np.sum(ranks[diff < 0]))
    w_stat = min(w_pos, w_neg)
    mean_w = 0.25 * n * (n + 1.0)
    var_w = (n * (n + 1.0) * (2.0 * n + 1.0) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return 1.0
    z = (w_stat - mean_w) / math.sqrt(var_w)
    # Two-sided normal p-value via erfc
    return float(min(1.0, max(1e-300, math.erfc(abs(z) / math.sqrt(2.0)))))


def ci95(arr: Sequence[float]) -> Tuple[float, float, float]:
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    m = float(np.mean(a))
    if n <= 1:
        return m, m, m
    se = float(np.std(a, ddof=1) / math.sqrt(n))
    # t_0.975 approximation (exact for n=30 is 2.045, n=15 is 2.145, large n is 1.96)
    t_table = {14: 2.145, 15: 2.131, 29: 2.045, 30: 2.042, 79: 1.990, 80: 1.990, 161: 1.975}
    tval = t_table.get(n - 1, 1.96 + 2.4 / max(n - 1, 1))
    return m, m - tval * se, m + tval * se


class NumPySpeculativeDraftGNN:
    """
    Pure-NumPy inference engine for SpeculativeDraftGNN (compatible with checkpoints/sdv_gnn.npz)
    supporting both JSSP (linear chains) and general Resource-Constrained DAGs.
    """

    def __init__(self, ckpt_path: str = "checkpoints/sdv_gnn.npz"):
        z = np.load(ckpt_path, allow_pickle=True)
        self.W_in = z["W_in"].astype(np.float32)       # (11, d)
        self.W_q = z["W_q"].astype(np.float32)         # (d+11, d_p)
        self.W_k = z["W_k"].astype(np.float32)         # (d+11, d_p)
        self.w_s = z["w_s"].astype(np.float32)         # (d+11,)
        self.in_dim, self.hidden_dim = self.W_in.shape
        self.pair_dim = self.W_q.shape[1]
        self.num_layers = 3
        self.layers = []
        for l in range(self.num_layers):
            self.layers.append({
                "W_self": z[f"L{l}_W_self"].astype(np.float32),
                "W_fwd": z[f"L{l}_W_fwd"].astype(np.float32),
                "W_bwd": z[f"L{l}_W_bwd"].astype(np.float32),
                "W_mach": z[f"L{l}_W_mach"].astype(np.float32),
            })

    def forward_jssp_factors(self, machines: np.ndarray, durations: np.ndarray) -> Dict[str, np.ndarray]:
        """Exact O(Nd^2) forward pass + O(Nd_p) Theorem 1 Copeland centroid readout for JSSP."""
        J, M = machines.shape
        N = J * M
        x = compute_jssp_11d_features(machines, durations)
        mid = machines.reshape(-1).astype(np.int64)
        jp = np.arange(N, dtype=np.int64) - 1
        jp[np.arange(0, N, M)] = -1
        js = np.arange(N, dtype=np.int64) + 1
        js[np.arange(M - 1, N, M)] = -1

        h = _layer_norm(_gelu(x @ self.W_in))
        for lay in self.layers:
            h_jp = np.where((jp >= 0)[:, None], h[np.maximum(jp, 0)], 0.0)
            h_js = np.where((js >= 0)[:, None], h[np.maximum(js, 0)], 0.0)
            m_conj = h_jp @ lay["W_fwd"] + h_js @ lay["W_bwd"]

            mach_sum = np.zeros((M, self.hidden_dim), dtype=np.float32)
            np.add.at(mach_sum, mid, h)
            cnt = np.bincount(mid, minlength=M).astype(np.float32).clip(min=1.0)[:, None]
            h_bar = mach_sum / cnt
            m_disj = (h_bar[mid] - h) @ lay["W_mach"]
            h = _layer_norm(h + _gelu(h @ lay["W_self"] + m_conj + m_disj))

        return self._readout_with_theorem1(h, x, mid, M)

    def forward_dag_factors(
        self,
        x: np.ndarray,
        preds: List[List[int]],
        succs: List[List[int]],
        primary_res: np.ndarray,
        num_resources: int,
    ) -> Dict[str, np.ndarray]:
        """
        Generalized O(Nd^2 + |E|d) DAG forward pass + O(Nd_p) Theorem 1 Copeland centroid readout.
        Aggregates predecessor/successor embeddings over arbitrary DAG edges and centered
        resource-clique residuals over shared resources.
        """
        N = x.shape[0]
        h = _layer_norm(_gelu(x @ self.W_in))
        for lay in self.layers:
            h_pred = np.zeros_like(h)
            h_succ = np.zeros_like(h)
            for u in range(N):
                pu = preds[u]
                if pu:
                    h_pred[u] = np.mean(h[pu], axis=0)
                su = succs[u]
                if su:
                    h_succ[u] = np.mean(h[su], axis=0)
            m_conj = h_pred @ lay["W_fwd"] + h_succ @ lay["W_bwd"]

            res_sum = np.zeros((num_resources, self.hidden_dim), dtype=np.float32)
            np.add.at(res_sum, primary_res, h)
            cnt = np.bincount(primary_res, minlength=num_resources).astype(np.float32).clip(min=1.0)[:, None]
            h_bar = res_sum / cnt
            m_disj = (h_bar[primary_res] - h) @ lay["W_mach"]
            h = _layer_norm(h + _gelu(h @ lay["W_self"] + m_conj + m_disj))

        return self._readout_with_theorem1(h, x, primary_res, num_resources)

    def _readout_with_theorem1(
        self, h: np.ndarray, x: np.ndarray, mid: np.ndarray, num_resources: int
    ) -> Dict[str, np.ndarray]:
        f = np.concatenate([h, x], axis=-1)
        q = f @ self.W_q
        k = f @ self.W_k
        s = f @ self.w_s

        q_bar = np.zeros((num_resources, self.pair_dim), dtype=np.float32)
        k_bar = np.zeros((num_resources, self.pair_dim), dtype=np.float32)
        s_bar = np.zeros((num_resources,), dtype=np.float32)
        np.add.at(q_bar, mid, q)
        np.add.at(k_bar, mid, k)
        np.add.at(s_bar, mid, s)
        cnt = np.bincount(mid, minlength=num_resources).astype(np.float32).clip(min=1.0)
        q_bar /= cnt[:, None]
        k_bar /= cnt[:, None]
        s_bar /= cnt

        inv_sq = 1.0 / math.sqrt(float(self.pair_dim))
        q_m = q_bar[mid]
        k_m = k_bar[mid]
        s_m = s_bar[mid]
        bilinear_centroid = (np.sum(q * k_m, axis=-1) - np.sum(q_m * k, axis=-1)) * inv_sq
        s_hat = (s - s_m) - bilinear_centroid
        return {"q": q, "k": k, "s": s, "s_hat": s_hat, "f": f}


def compute_jssp_11d_features(machines: np.ndarray, durations: np.ndarray) -> np.ndarray:
    J, M = machines.shape
    N = J * M
    tau = durations.reshape(-1).astype(np.float32)
    tau_bar = max(float(np.mean(tau)), 1e-6)
    tau_max = max(float(np.max(tau)), 1e-6)

    w_job = np.sum(durations, axis=1).astype(np.float32)
    w_job_max = max(float(np.max(w_job)), 1e-6)
    r_job = np.zeros((J, M), dtype=np.float32)
    w_rem = np.zeros((J, M), dtype=np.float32)
    for k in range(M):
        if k > 0:
            r_job[:, k] = r_job[:, k - 1] + durations[:, k - 1]
        w_rem[:, k] = w_job - r_job[:, k]

    r_flat = r_job.reshape(-1)
    rem_flat = w_rem.reshape(-1)
    w_job_flat = np.repeat(w_job, M)
    rem_bar = max(float(np.mean(rem_flat)), 1e-6)

    mid = machines.reshape(-1).astype(np.int64)
    mach_load = np.bincount(mid, weights=tau, minlength=M).astype(np.float32)
    w_mach_max = max(float(np.max(mach_load)), 1e-6)
    k_idx = np.tile(np.arange(M, dtype=np.float32), J) / max(float(M - 1), 1.0)

    x = np.zeros((N, 11), dtype=np.float32)
    x[:, 0] = tau / (2.0 * tau_bar)
    x[:, 1] = tau / tau_max
    x[:, 2] = rem_flat / w_job_max
    x[:, 3] = r_flat / w_job_max
    x[:, 4] = w_job_flat / w_job_max
    x[:, 5] = mach_load[mid] / w_mach_max
    x[:, 6] = 1.0 - rem_flat / np.maximum(w_job_flat, 1e-6)
    x[:, 7] = k_idx
    x[:, 8] = 1.0 - k_idx
    x[:, 9] = rem_flat / (2.0 * rem_bar)
    x[:, 10] = np.minimum(r_flat / np.maximum(rem_flat, 1.0), 2.0)
    return x


# =============================================================================
# Generalized Resource-Constrained DAG Scheduling (SDV-DGGF-DAG)
# =============================================================================

@dataclass
class DAGInstance:
    """
    Unified representation for Resource-Constrained DAG Scheduling:
      - JSSP (linear chains, C_m = 1, single eligible resource)
      - AI-Agent Orchestration (arbitrary DAG, heterogeneous capable agents, capacity C_m >= 1, costs)
      - Airline Disruption Recovery (flight rotation + connection DAG, release times, aircraft/gate/crew capacity)
    """
    instance_id: str
    domain: str
    num_tasks: int
    num_resources: int
    resource_capacities: np.ndarray          # (M,) int
    eligible_resources: List[List[int]]      # len N: candidate resource IDs for task u
    durations: List[Dict[int, float]]        # len N: durations[u][m] = duration on resource m
    costs: List[Dict[int, float]]            # len N: costs[u][m] = cost on resource m
    release_times: np.ndarray                # (N,) float
    edges: List[Tuple[int, int]]             # precedence arcs (u -> v)
    secondary_req: Optional[List[Optional[int]]] = None  # optional secondary resource (e.g. airport/crew pool)
    meta: Dict[str, Any] = field(default_factory=dict)

    def build_adjacency(self) -> Tuple[List[List[int]], List[List[int]], List[int]]:
        N = self.num_tasks
        preds: List[List[int]] = [[] for _ in range(N)]
        succs: List[List[int]] = [[] for _ in range(N)]
        indeg = [0] * N
        for u, v in self.edges:
            preds[v].append(u)
            succs[u].append(v)
            indeg[v] += 1
        # Topological order
        q = [u for u in range(N) if indeg[u] == 0]
        topo: List[int] = []
        head = 0
        rem = indeg[:]
        while head < len(q):
            u = q[head]
            head += 1
            topo.append(u)
            for v in succs[u]:
                rem[v] -= 1
                if rem[v] == 0:
                    q.append(v)
        if len(topo) != N:
            raise ValueError(f"DAGInstance {self.instance_id} contains a cycle in precedence edges.")
        return preds, succs, topo


@dataclass
class DAGScheduleResult:
    feasible: bool
    makespan: float
    total_cost: float
    start_times: np.ndarray
    finish_times: np.ndarray
    assigned_resource: np.ndarray
    critical_path: List[int]
    draft_makespan: float = 0.0
    draft_time_ms: float = 0.0
    verify_time_ms: float = 0.0
    repair_time_ms: float = 0.0
    repair_iters: int = 0
    hasse_locked_ratio: float = 0.0


def compute_dag_lower_bound(inst: DAGInstance, preds: List[List[int]], succs: List[List[int]], topo: List[int]) -> float:
    """Label-free topological + resource-capacity lower bound C_LB."""
    N = inst.num_tasks
    min_dur = np.array([min(inst.durations[u].values()) for u in range(N)], dtype=np.float64)
    est = inst.release_times.astype(np.float64).copy()
    for u in topo:
        fin = est[u] + min_dur[u]
        for v in succs[u]:
            if fin > est[v]:
                est[v] = fin
    cp_lb = float(np.max(est + min_dur))

    # Resource load lower bound (considering tasks with single eligible resource and secondary resources)
    res_load = np.zeros(inst.num_resources, dtype=np.float64)
    for u in range(N):
        el = inst.eligible_resources[u]
        if len(el) == 1:
            m = el[0]
            res_load[m] += inst.durations[u][m]
        if inst.secondary_req is not None and inst.secondary_req[u] is not None:
            sm = int(inst.secondary_req[u])
            res_load[sm] += min_dur[u]
    res_lb = float(np.max(res_load / np.maximum(inst.resource_capacities.astype(np.float64), 1.0)))
    return max(cp_lb, res_lb)


def compute_dag_11d_features(
    inst: DAGInstance, preds: List[List[int]], succs: List[List[int]], topo: List[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 11-D scale-invariant topological features for general Resource-Constrained DAGs.
    Returns (x_feat, default_res, est_dag, rem_dag).
    """
    N = inst.num_tasks
    M = inst.num_resources
    tau = np.array([min(inst.durations[u].values()) for u in range(N)], dtype=np.float32)
    default_res = np.array(
        [min(inst.eligible_resources[u], key=lambda m: inst.durations[u][m]) for u in range(N)],
        dtype=np.int64,
    )

    est = inst.release_times.astype(np.float32).copy()
    depth = np.zeros(N, dtype=np.float32)
    for u in topo:
        fin = est[u] + tau[u]
        du = depth[u] + 1.0
        for v in succs[u]:
            if fin > est[v]:
                est[v] = fin
            if du > depth[v]:
                depth[v] = du

    rem = tau.copy()
    rev_depth = np.zeros(N, dtype=np.float32)
    for u in reversed(topo):
        best_s = 0.0
        best_rd = 0.0
        for v in succs[u]:
            if rem[v] > best_s:
                best_s = float(rem[v])
            if rev_depth[v] + 1.0 > best_rd:
                best_rd = float(rev_depth[v]) + 1.0
        rem[u] = tau[u] + best_s
        rev_depth[u] = best_rd

    total_span = est + rem
    span_max = max(float(np.max(total_span)), 1e-6)
    tau_bar = max(float(np.mean(tau)), 1e-6)
    tau_max = max(float(np.max(tau)), 1e-6)
    rem_bar = max(float(np.mean(rem)), 1e-6)

    res_load = np.zeros(M, dtype=np.float32)
    for u in range(N):
        res_load[default_res[u]] += tau[u] / max(float(inst.resource_capacities[default_res[u]]), 1.0)
    res_max = max(float(np.max(res_load)), 1e-6)

    x = np.zeros((N, 11), dtype=np.float32)
    x[:, 0] = tau / (2.0 * tau_bar)
    x[:, 1] = tau / tau_max
    x[:, 2] = rem / span_max
    x[:, 3] = est / span_max
    x[:, 4] = total_span / span_max
    x[:, 5] = res_load[default_res] / res_max
    x[:, 6] = 1.0 - rem / np.maximum(total_span, 1e-6)
    denom_d = np.maximum(depth + rev_depth, 1.0)
    x[:, 7] = depth / denom_d
    x[:, 8] = 1.0 - depth / denom_d
    x[:, 9] = rem / (2.0 * rem_bar)
    x[:, 10] = np.minimum(est / np.maximum(rem, 1.0), 2.0)
    return x, default_res, est, rem


def _earliest_slot_cap1_sorted(
    intervals: List[Tuple[float, float]],
    max_end: float,
    ready: float,
    dur: float,
) -> float:
    """O(1) fast-path + O(log k) bisect scan on pre-sorted intervals for cap == 1."""
    if not intervals or ready >= max_end - 1e-9:
        return ready
    eps = 1e-9
    idx = bisect.bisect_right(intervals, (ready + eps, 1e18))
    if idx > 0 and intervals[idx - 1][1] > ready + eps:
        idx -= 1
    t = ready
    n_int = len(intervals)
    while idx < n_int:
        s, e = intervals[idx]
        if s >= t + dur - eps:
            return t
        if e > t:
            t = e
        idx += 1
    return t


def _earliest_slot_events_sorted(
    events: List[Tuple[float, int]],
    count: int,
    max_end: float,
    cap: int,
    ready: float,
    dur: float,
) -> float:
    """O(1) fast-path + zero-sort O(k) sweep over pre-sorted (time, delta) events for cap > 1."""
    if count < cap or ready >= max_end - 1e-9:
        return ready
    eps = 1e-9
    cur_load = 0
    n_ev = len(events)
    i = 0
    ready_lim = ready + eps
    while i < n_ev and events[i][0] <= ready_lim:
        cur_load += events[i][1]
        i += 1
    if i == n_ev:
        return ready
    window_start = ready if cur_load < cap else -1.0
    while i < n_ev:
        t_ev = events[i][0]
        if window_start >= 0.0 and t_ev - window_start >= dur - eps:
            return window_start
        t_lim = t_ev + eps
        while i < n_ev and events[i][0] <= t_lim:
            cur_load += events[i][1]
            i += 1
        if cur_load < cap:
            if window_start < 0.0:
                window_start = t_ev
        else:
            window_start = -1.0
    return window_start if window_start >= 0.0 else max_end


def _earliest_slot(intervals: List[Tuple[float, float]], cap: int, ready: float, dur: float) -> float:
    """Find earliest start >= ready where < cap intervals overlap [t, t + dur). O(k log k) single-pass sweep-line."""
    if cap <= 0 or not intervals:
        return ready
    eps = 1e-9
    if cap == 1:
        rel = [(s, e) for s, e in intervals if e > ready + eps]
        if not rel:
            return ready
        rel.sort()
        t = ready
        for s, e in rel:
            if s >= t + dur - eps:
                return t
            if e > t:
                t = e
        return t

    # Cap > 1: single-pass O(k log k) sweep-line with native C tuple sort (-1 < +1) and early exit
    rel = [(s, e) for s, e in intervals if e > ready + eps]
    if len(rel) < cap:
        return ready
    events: List[Tuple[float, int]] = []
    cur_load = 0
    max_end = ready
    for s, e in rel:
        if e > max_end:
            max_end = e
        if s <= ready + eps:
            cur_load += 1
        else:
            events.append((s, 1))
        events.append((e, -1))
    events.sort()  # Native tuple sort: (time, -1) naturally precedes (time, +1)

    window_start = ready if cur_load < cap else -1.0
    n_ev = len(events)
    i = 0
    while i < n_ev:
        t_ev = events[i][0]
        if window_start >= 0.0 and t_ev - window_start >= dur - eps:
            return window_start
        while i < n_ev and events[i][0] <= t_ev + eps:
            cur_load += events[i][1]
            i += 1
        if t_ev >= ready - eps:
            if cur_load < cap:
                if window_start < 0.0:
                    window_start = t_ev
            else:
                window_start = -1.0
    return window_start if window_start >= 0.0 else max_end


def verify_and_schedule_rc_dag(
    inst: DAGInstance,
    task_order: Sequence[int],
    assigned_res: Sequence[int],
    preds: List[List[int]],
    succs: List[List[int]],
    compute_cp: bool = True,
) -> Tuple[bool, float, float, np.ndarray, np.ndarray, List[int]]:
    """
    Exact Resource-Constrained DAG Verifier:
    Decodes (task_order, assigned_res) into earliest feasible start times respecting:
      1) Precedence DAG arcs (u -> v)
      2) Release times r_u^min
      3) Resource capacity profiles C_m >= 1 (and optional secondary resource capacity)
    Returns (feasible, makespan, total_cost, starts, finishes, critical_path).
    """
    N = inst.num_tasks
    M = inst.num_resources
    if len(task_order) != N:
        return False, 1e18, 1e18, np.zeros(N), np.zeros(N), []

    pos = [0] * N
    for idx, u in enumerate(task_order):
        pos[u] = idx
    for u, v in inst.edges:
        if pos[u] >= pos[v]:
            return False, 1e18, 1e18, np.zeros(N), np.zeros(N), []

    starts = np.zeros(N, dtype=np.float64)
    finishes = np.zeros(N, dtype=np.float64)
    res_intervals: List[List[Tuple[float, float]]] = [[] for _ in range(M)]
    res_events: List[List[Tuple[float, int]]] = [[] for _ in range(M)]
    res_counts = [0] * M
    res_max_end = [0.0] * M
    caps = [int(c) for c in inst.resource_capacities]
    durs = inst.durations
    costs = inst.costs
    rel_times = inst.release_times
    sec_reqs = inst.secondary_req
    total_cost = 0.0

    for u in task_order:
        m = int(assigned_res[u])
        du = durs[u]
        if m not in du:
            return False, 1e18, 1e18, np.zeros(N), np.zeros(N), []
        dur = float(du[m])
        total_cost += float(costs[u][m])
        ready = float(rel_times[u])
        for p in preds[u]:
            fp = finishes[p]
            if fp > ready:
                ready = fp

        cap_m = caps[m]
        sec_m = sec_reqs[u] if sec_reqs is not None else None
        if sec_m is None or sec_m == m:
            if cap_m == 1:
                st = _earliest_slot_cap1_sorted(res_intervals[m], res_max_end[m], ready, dur)
            elif cap_m > 1:
                st = _earliest_slot_events_sorted(res_events[m], res_counts[m], res_max_end[m], cap_m, ready, dur)
            else:
                st = ready
        else:
            cap_sec = caps[sec_m]
            st = ready
            while True:
                if cap_m == 1:
                    st1 = _earliest_slot_cap1_sorted(res_intervals[m], res_max_end[m], st, dur)
                elif cap_m > 1:
                    st1 = _earliest_slot_events_sorted(res_events[m], res_counts[m], res_max_end[m], cap_m, st, dur)
                else:
                    st1 = st
                if cap_sec == 1:
                    st2 = _earliest_slot_cap1_sorted(res_intervals[sec_m], res_max_end[sec_m], st1, dur)
                elif cap_sec > 1:
                    st2 = _earliest_slot_events_sorted(res_events[sec_m], res_counts[sec_m], res_max_end[sec_m], cap_sec, st1, dur)
                else:
                    st2 = st1
                if abs(st2 - st1) <= 1e-9:
                    st = st2
                    break
                st = st2
            end_sec = st + dur
            if cap_sec == 1:
                bisect.insort(res_intervals[sec_m], (st, end_sec))
            elif cap_sec > 1:
                bisect.insort(res_events[sec_m], (st, 1))
                bisect.insort(res_events[sec_m], (end_sec, -1))
            res_counts[sec_m] += 1
            if end_sec > res_max_end[sec_m]:
                res_max_end[sec_m] = end_sec

        end = st + dur
        if cap_m == 1:
            bisect.insort(res_intervals[m], (st, end))
        elif cap_m > 1:
            bisect.insort(res_events[m], (st, 1))
            bisect.insort(res_events[m], (end, -1))
        res_counts[m] += 1
        if end > res_max_end[m]:
            res_max_end[m] = end
        starts[u] = st
        finishes[u] = end

    cmax = float(np.max(finishes)) if N > 0 else 0.0

    # Extract critical path (backward from makespan-achieving node)
    crit_path: List[int] = []
    if compute_cp and N > 0:
        cur = int(np.argmax(finishes))
        crit_path.append(cur)
        visited = {cur}
        while True:
            best_p = -1
            best_gap = 1e18
            for p in preds[cur]:
                gap = starts[cur] - finishes[p]
                if gap < best_gap and p not in visited:
                    best_gap = gap
                    best_p = p
            # Also check tight resource predecessor on same resource
            m_cur = int(assigned_res[cur])
            for v in task_order:
                if v == cur or v in visited:
                    continue
                if int(assigned_res[v]) == m_cur and finishes[v] <= starts[cur] + 1e-7:
                    gap = starts[cur] - finishes[v]
                    if gap < best_gap:
                        best_gap = gap
                        best_p = v
            if best_p < 0 or best_gap > 1e-5:
                break
            crit_path.append(best_p)
            visited.add(best_p)
            cur = best_p
        crit_path.reverse()

    return True, cmax, total_cost, starts, finishes, crit_path


def double_justification_dag(
    inst: DAGInstance,
    task_order: Sequence[int],
    assigned_res: Sequence[int],
    preds: List[List[int]],
    succs: List[List[int]],
) -> Tuple[float, float, List[int], np.ndarray, np.ndarray, List[int]]:
    """
    Bidirectional Double Justification (Valls et al., 2005) generalized to RC-DAGs:
      1. Forward pass -> (starts, finishes, cmax)
      2. Right-shift in reverse finish-time order -> new priority order
      3. Left-shift in forward right-shifted start-time order -> compacted semi-active schedule
    Guarantees Cmax^DJ <= Cmax^init and 100% DAG & capacity feasibility.
    """
    f0, c0, cost0, st0, fin0, cp0 = verify_and_schedule_rc_dag(inst, task_order, assigned_res, preds, succs)
    if not f0:
        return c0, cost0, list(task_order), st0, fin0, cp0

    # Right-justification order: sort by descending finish time
    rev_order = sorted(range(inst.num_tasks), key=lambda u: (-fin0[u], -st0[u]))
    N = inst.num_tasks
    M = inst.num_resources
    caps = [int(c) for c in inst.resource_capacities]
    mirrored_intervals: List[List[Tuple[float, float]]] = [[] for _ in range(M)]
    mirrored_events: List[List[Tuple[float, int]]] = [[] for _ in range(M)]
    mirrored_counts = [0] * M
    mirrored_max_end = [0.0] * M
    r_fin = np.zeros(N, dtype=np.float64)
    r_st = np.zeros(N, dtype=np.float64)

    for u in rev_order:
        m = int(assigned_res[u])
        dur = float(inst.durations[u][m])
        # Mirror time: t' = c0 - t
        min_mirror_start = 0.0
        for v in succs[u]:
            mv = c0 - r_st[v]
            if mv > min_mirror_start:
                min_mirror_start = mv
        cap_m = caps[m]
        if cap_m == 1:
            m_st = _earliest_slot_cap1_sorted(mirrored_intervals[m], mirrored_max_end[m], min_mirror_start, dur)
        elif cap_m > 1:
            m_st = _earliest_slot_events_sorted(mirrored_events[m], mirrored_counts[m], mirrored_max_end[m], cap_m, min_mirror_start, dur)
        else:
            m_st = min_mirror_start
        # Respect release time: c0 - (m_st + dur) >= release_times[u] -> m_st <= c0 - release_times[u] - dur
        max_m_st = c0 - float(inst.release_times[u]) - dur
        if m_st > max_m_st + 1e-7:
            # Fallback to original schedule if secondary/release constraints prevent tight mirror
            return c0, cost0, list(task_order), st0, fin0, cp0
        m_end = m_st + dur
        if cap_m == 1:
            bisect.insort(mirrored_intervals[m], (m_st, m_end))
        elif cap_m > 1:
            bisect.insort(mirrored_events[m], (m_st, 1))
            bisect.insort(mirrored_events[m], (m_end, -1))
        mirrored_counts[m] += 1
        if m_end > mirrored_max_end[m]:
            mirrored_max_end[m] = m_end
        r_fin[u] = c0 - m_st
        r_st[u] = r_fin[u] - dur

    # Left-justify in ascending right-shifted start-time order
    dj_order = sorted(range(N), key=lambda u: (r_st[u], r_fin[u]))
    f1, c1, cost1, st1, fin1, cp1 = verify_and_schedule_rc_dag(inst, dj_order, assigned_res, preds, succs)
    if f1 and c1 <= c0 + 1e-9:
        return c1, cost1, dj_order, st1, fin1, cp1
    return c0, cost0, list(task_order), st0, fin0, cp0


def sgs_active_dispatch(
    inst: DAGInstance,
    scores: np.ndarray,
    preds: List[List[int]],
    succs: List[List[int]],
    theta: float = 0.0,
    cost_weight: float = 0.0,
    load_balance_weight: float = 0.0,
) -> Tuple[float, float, List[int], np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Generalized Serial Schedule Generation Scheme (SGS) with lookahead window theta in [0, 1]
    for Resource-Constrained DAGs with eligible resource modes.
    Lower score[u] = higher dispatch priority.
    """
    N = inst.num_tasks
    M = inst.num_resources
    caps = [int(c) for c in inst.resource_capacities]
    rem_preds = [len(preds[u]) for u in range(N)]
    ready_set = [u for u in range(N) if rem_preds[u] == 0]
    task_ready = inst.release_times.astype(np.float64).copy()
    res_intervals: List[List[Tuple[float, float]]] = [[] for _ in range(M)]
    res_events: List[List[Tuple[float, int]]] = [[] for _ in range(M)]
    res_max_end = [0.0] * M
    res_ver = [0] * M
    slot_cache: Dict[Tuple[int, int], Tuple[float, int, int, float]] = {}
    res_busy = np.zeros(M, dtype=np.float64)
    finishes = np.zeros(N, dtype=np.float64)
    starts = np.zeros(N, dtype=np.float64)
    assigned = np.zeros(N, dtype=np.int64)
    order: List[int] = []
    total_cost = 0.0

    for _ in range(N):
        # Compute earliest feasible (start, finish, best_res) for each ready task
        cand_info = []
        min_est = 1e18
        min_ect = 1e18
        for u in ready_set:
            p_ready = float(task_ready[u])
            best_m = inst.eligible_resources[u][0]
            best_ect = 1e18
            best_st = 1e18
            best_obj = 1e18
            sec_m = inst.secondary_req[u] if inst.secondary_req is not None else None
            sec_ver = res_ver[sec_m] if (sec_m is not None and sec_m != -1) else -1
            for m in inst.eligible_resources[u]:
                dur = float(inst.durations[u][m])
                ck = (u, m)
                cv = slot_cache.get(ck)
                if cv is not None and cv[0] == p_ready and cv[1] == res_ver[m] and cv[2] == sec_ver:
                    st = cv[3]
                else:
                    cap_m = caps[m]
                    if sec_m is None or sec_m == m:
                        if cap_m == 1:
                            st = _earliest_slot_cap1_sorted(res_intervals[m], res_max_end[m], p_ready, dur)
                        elif cap_m > 1:
                            st = _earliest_slot_events_sorted(res_events[m], res_ver[m], res_max_end[m], cap_m, p_ready, dur)
                        else:
                            st = p_ready
                    else:
                        cap_sec = caps[sec_m]
                        st = p_ready
                        while True:
                            if cap_m == 1:
                                st1 = _earliest_slot_cap1_sorted(res_intervals[m], res_max_end[m], st, dur)
                            elif cap_m > 1:
                                st1 = _earliest_slot_events_sorted(res_events[m], res_ver[m], res_max_end[m], cap_m, st, dur)
                            else:
                                st1 = st
                            if cap_sec == 1:
                                st2 = _earliest_slot_cap1_sorted(res_intervals[sec_m], res_max_end[sec_m], st1, dur)
                            elif cap_sec > 1:
                                st2 = _earliest_slot_events_sorted(res_events[sec_m], res_ver[sec_m], res_max_end[sec_m], cap_sec, st1, dur)
                            else:
                                st2 = st1
                            if abs(st2 - st1) <= 1e-9:
                                st = st2
                                break
                            st = st2
                    slot_cache[ck] = (p_ready, res_ver[m], sec_ver, st)
                ect = st + dur
                lb_pen = load_balance_weight * (res_busy[m] / max(float(caps[m]), 1.0)) if load_balance_weight > 0.0 else 0.0
                obj = ect + cost_weight * float(inst.costs[u][m]) + lb_pen
                if obj < best_obj - 1e-9:
                    best_obj = obj
                    best_ect = ect
                    best_st = st
                    best_m = m
            if best_st < min_est:
                min_est = best_st
            if best_ect < min_ect:
                min_ect = best_ect
            cand_info.append((u, best_st, best_ect, best_m))

        cutoff = min_est + theta * (min_ect - min_est) + 1e-9
        best_u = -1
        best_sc = 1e18
        best_st_sel = 0.0
        best_m_sel = 0
        for u, st, ect, m in cand_info:
            if st <= cutoff:
                sc = float(scores[u])
                if sc < best_sc:
                    best_sc = sc
                    best_u = u
                    best_st_sel = st
                    best_m_sel = m

        if best_u < 0:
            best_u, best_st_sel, _, best_m_sel = min(cand_info, key=lambda t: t[2])

        dur_sel = float(inst.durations[best_u][best_m_sel])
        fin_sel = best_st_sel + dur_sel
        cap_sel = caps[best_m_sel]
        if cap_sel == 1:
            bisect.insort(res_intervals[best_m_sel], (best_st_sel, fin_sel))
        elif cap_sel > 1:
            bisect.insort(res_events[best_m_sel], (best_st_sel, 1))
            bisect.insort(res_events[best_m_sel], (fin_sel, -1))
        if fin_sel > res_max_end[best_m_sel]:
            res_max_end[best_m_sel] = fin_sel
        res_ver[best_m_sel] += 1
        res_busy[best_m_sel] += dur_sel
        sec_m = inst.secondary_req[best_u] if inst.secondary_req is not None else None
        if sec_m is not None and sec_m != best_m_sel:
            cap_sec = caps[sec_m]
            if cap_sec == 1:
                bisect.insort(res_intervals[sec_m], (best_st_sel, fin_sel))
            elif cap_sec > 1:
                bisect.insort(res_events[sec_m], (best_st_sel, 1))
                bisect.insort(res_events[sec_m], (fin_sel, -1))
            if fin_sel > res_max_end[sec_m]:
                res_max_end[sec_m] = fin_sel
            res_ver[sec_m] += 1
        starts[best_u] = best_st_sel
        finishes[best_u] = fin_sel
        assigned[best_u] = best_m_sel
        total_cost += float(inst.costs[best_u][best_m_sel])
        order.append(best_u)
        ready_set.remove(best_u)
        for v in succs[best_u]:
            if fin_sel > task_ready[v]:
                task_ready[v] = fin_sel
            rem_preds[v] -= 1
            if rem_preds[v] == 0:
                ready_set.append(v)

    cmax = float(np.max(finishes)) if N > 0 else 0.0
    return cmax, total_cost, order, assigned, starts, finishes, []


def list_schedule_dag(
    inst: DAGInstance,
    rule: str = "mwkr",
    preds: Optional[List[List[int]]] = None,
    succs: Optional[List[List[int]]] = None,
    topo: Optional[List[int]] = None,
) -> DAGScheduleResult:
    """Classical list-scheduling baselines for RC-DAGs: 'spt', 'mwkr', 'heft', 'fcfs'."""
    t0 = time.perf_counter()
    if preds is None or succs is None or topo is None:
        preds, succs, topo = inst.build_adjacency()
    _, _, est, rem = compute_dag_11d_features(inst, preds, succs, topo)
    tau = np.array([min(inst.durations[u].values()) for u in range(inst.num_tasks)], dtype=np.float32)

    if rule == "spt":
        prio = tau
        theta = 0.0
    elif rule == "mwkr":
        prio = -rem
        theta = 0.0
    elif rule == "heft":
        prio = -(rem + 0.5 * tau)
        theta = 0.25
    elif rule == "fcfs":
        prio = inst.release_times.astype(np.float32) + 0.01 * est
        theta = 0.0
    else:
        raise ValueError(f"Unknown rule: {rule}")

    cmax, cost, order, assigned, starts, finishes, _ = sgs_active_dispatch(inst, prio, preds, succs, theta=theta)
    _, cmax, cost, starts, finishes, cp = verify_and_schedule_rc_dag(inst, order, assigned, preds, succs)
    dt = (time.perf_counter() - t0) * 1000.0
    return DAGScheduleResult(
        feasible=True, makespan=cmax, total_cost=cost, start_times=starts,
        finish_times=finishes, assigned_resource=assigned, critical_path=cp,
        draft_makespan=cmax, verify_time_ms=dt,
    )


def solve_sdv_dggf_dag(
    inst: DAGInstance,
    model: Any,
    k_budget: int = 12,
    n_starts: int = 3,
    max_iters: int = 35,
    priority_mode: str = "hybrid",
    use_consensus: bool = True,
    delta_conf: float = 0.10,
    alpha_gnn: float = 0.025,
    seed: int = 42,
    precomputed_fac: Optional[Dict[str, np.ndarray]] = None,
) -> DAGScheduleResult:
    """
    Generalized 3-Stage SDV-DGGF for Resource-Constrained DAG Scheduling:
      Stage 1: Single-pass linear-memory DAG-GNN with exact Copeland centroid readout
      Stage 2: Multi-window SGS active verification + bidirectional double justification
      Stage 3: Hasse-adjacent consensus locking + Critical-Path Tabu Search (order swaps + resource reassignment)
    """
    N = inst.num_tasks
    preds, succs, topo = inst.build_adjacency()
    c_lb = compute_dag_lower_bound(inst, preds, succs, topo)

    t_d0 = time.perf_counter()
    x, default_res, est_dag, rem_dag = compute_dag_11d_features(inst, preds, succs, topo)
    if precomputed_fac is not None:
        fac = precomputed_fac
    else:
        fac = model.forward_dag_factors(x, preds, succs, default_res, inst.num_resources)
    draft_ms = (time.perf_counter() - t_d0) * 1000.0

    t_v0 = time.perf_counter()
    q_f = fac["q"].astype(np.float64)
    k_f = fac["k"].astype(np.float64)
    s_f = fac["s"].astype(np.float64)
    inv_sq = 1.0 / math.sqrt(float(getattr(model, "pair_dim", q_f.shape[-1])))

    def _get_margin(u: int, v: int) -> float:
        return float((np.dot(q_f[u], k_f[v]) - np.dot(q_f[v], k_f[u])) * inv_sq + (s_f[v] - s_f[u]))

    tau = np.array([min(inst.durations[u].values()) for u in range(N)], dtype=np.float32)
    tau_bar = max(float(np.mean(tau)), 1.0)
    s_tilde = _norm_prio(fac["s_hat"])
    spt_p = _norm_prio(tau)
    mwkr_p = _norm_prio(-rem_dag)
    heft_p = _norm_prio(-(rem_dag + 0.5 * tau))
    est_p = _norm_prio(est_dag + inst.release_times.astype(np.float32))
    outdeg_p = _norm_prio(-np.array([len(succs[u]) for u in range(N)], dtype=np.float32))

    has_flex = any(len(inst.eligible_resources[u]) > 1 for u in range(N))
    lb_w = 0.25 if has_flex else 0.05
    if priority_mode == "random":
        rng = np.random.default_rng(seed + N)
        specs = [(rng.standard_normal(N).astype(np.float32), th, 0.0, 0.0) for th in (1.0, 0.7, 0.4, 0.15, 0.0, 0.5, 0.85, 0.3, 0.6, 0.2, 0.9, 0.1)]
    elif priority_mode == "classical":
        specs = [
            (mwkr_p, 0.0, 0.0, 0.0), (mwkr_p, 0.4, 0.0, lb_w), (mwkr_p, 1.0, 0.0, 0.0),
            (spt_p, 0.0, 0.0, 0.0), (spt_p, 0.4, 0.0, 0.0), (spt_p, 1.0, 0.0, 0.0),
            (heft_p, 0.0, 0.0, 0.0), (heft_p, 0.25, 0.0, lb_w), (heft_p, 0.7, 0.0, 0.0),
            (est_p, 0.0, 0.0, 0.0), (est_p, 0.4, 0.0, 0.0), (est_p, 0.8, 0.0, 0.0),
        ]
    else:
        rng_div = np.random.default_rng(seed)
        specs = [
            (s_tilde, 0.0, 0.0, 0.0), (s_tilde, 0.35, 0.0, lb_w), (s_tilde, 0.7, 0.0, 0.05), (s_tilde, 1.0, 0.0, 0.0),
            (mwkr_p, 0.0, 0.0, 0.0), (mwkr_p, 0.4, 0.0, lb_w),
            (heft_p, 0.25, 0.0, 0.0), (spt_p, 0.0, 0.0, 0.0),
            (_norm_prio(0.55 * s_tilde + 0.35 * mwkr_p + 0.10 * outdeg_p), 0.25, 0.0, lb_w),
            (_norm_prio(0.55 * s_tilde + 0.35 * heft_p + 0.10 * est_p), 0.5, 0.0, 0.0),
            (est_p, 0.0, 0.0, 0.0),
            (s_tilde + 0.18 * rng_div.standard_normal(N).astype(np.float32), 0.3, 0.0, 0.0),
        ]
    specs = specs[:k_budget]

    trajs = []
    for prio, th, cw, lbw in specs:
        c0, cost0, ord0, res0, st0, fin0, _ = sgs_active_dispatch(
            inst, prio, preds, succs, theta=th, cost_weight=cw, load_balance_weight=lbw
        )
        c_dj, cost_dj, ord_dj, st_dj, fin_dj, cp_dj = double_justification_dag(inst, ord0, res0, preds, succs)
        trajs.append((c_dj, cost_dj, ord_dj, res0.copy(), st_dj, fin_dj, cp_dj))

    trajs.sort(key=lambda t: (t[0], t[1]))
    verify_ms = (time.perf_counter() - t_v0) * 1000.0

    t_r0 = time.perf_counter()
    # Select unique top-K trajectories for consensus
    unique_trajs = []
    seen_sigs = set()
    for tr in trajs:
        sig = (round(tr[0], 4), tuple(tr[3].tolist()))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            unique_trajs.append(tr)
        if len(unique_trajs) >= max(n_starts, 4):
            break
    if not unique_trajs:
        unique_trajs = trajs[:1]

    # Consensus Hasse locking on resource-sharing adjacent transitions
    locked_edges: set = set()
    if use_consensus and len(unique_trajs) >= 2:
        k_top = min(4, len(unique_trajs))
        edge_sets = []
        for idx_t in range(k_top):
            ord_t = unique_trajs[idx_t][2]
            res_t = unique_trajs[idx_t][3]
            last_on_m: Dict[int, int] = {}
            es = set()
            for u in ord_t:
                m = int(res_t[u])
                if m in last_on_m:
                    es.add((last_on_m[m], u))
                last_on_m[m] = u
            edge_sets.append(es)
        common = set.intersection(*edge_sets)
        for u, v in common:
            if abs(_get_margin(u, v)) >= delta_conf:
                locked_edges.add((u, v))
    h_ratio = float(len(locked_edges)) / max(float(N), 1.0)

    best_c, best_cost, best_ord, best_res, best_st, best_fin, best_cp = unique_trajs[0]
    draft_cmax = best_c
    use_gnn = priority_mode not in ("random", "classical")
    total_iters = 0
    base_tenure = max(5, min(14, int(5 + 0.12 * math.sqrt(float(N)))))

    # Stage 3: Critical-Path Tabu Search (Resource Reassignment + Reinsertion + Order Swaps)
    for start_idx in range(min(n_starts, len(unique_trajs))):
        if best_c <= c_lb + 1e-6 or max_iters <= 0:
            break
        curr_c, curr_cost, curr_ord, curr_res, curr_st, curr_fin, curr_cp = unique_trajs[start_idx]
        curr_ord = list(curr_ord)
        curr_res = curr_res.copy()
        tabu: Dict[Tuple[str, int, int], int] = {}
        c_stag = 0
        tau_stag = max(3, max_iters // 5)

        stag_limit = max(12, max_iters // 2)
        for it in range(max_iters):
            if best_c <= c_lb + 1e-6 or not curr_cp or c_stag >= stag_limit:
                break
            total_iters += 1

            pos_map = [0] * N
            for idx_p, u in enumerate(curr_ord):
                pos_map[u] = idx_p

            cands = []

            # Move type A: Resource/mode reassignment + earliest valid reinsertion for critical tasks
            flex_cp = [u for u in curr_cp if len(inst.eligible_resources[u]) > 1]
            if len(flex_cp) > 8:
                flex_cp = sorted(flex_cp, key=lambda u: -inst.durations[u][int(curr_res[u])])[:8]
            for u in flex_cp:
                m_cur = int(curr_res[u])
                pu = pos_map[u]
                min_p = max([pos_map[p] + 1 for p in preds[u]], default=0)
                est_u = max([curr_fin[p] for p in preds[u]], default=float(inst.release_times[u]))
                for m_alt in inst.eligible_resources[u]:
                    if m_alt == m_cur:
                        continue
                    if est_u + inst.durations[u][m_alt] > curr_c + 1e-6:
                        continue
                    sig = ("res", u, m_alt)
                    new_res = curr_res.copy()
                    new_res[u] = m_alt
                    f_ok, nc, ncost, nst, nfin, _ = verify_and_schedule_rc_dag(
                        inst, curr_ord, new_res, preds, succs, compute_cp=False
                    )
                    if f_ok:
                        j_sc = nc + (alpha_gnn * (inst.durations[u][m_alt] - inst.durations[u][m_cur]) if use_gnn else 0.0)
                        cands.append((j_sc, nc, ncost, curr_ord, new_res, nst, nfin, sig))
                    # Try earliest DAG-valid reinsertion only when precedence exists or it could improve nc
                    if min_p < pu and (preds[u] or nc >= curr_c - 1e-6):
                        ins_ord = curr_ord[:]
                        node = ins_ord.pop(pu)
                        ins_ord.insert(min_p, node)
                        f_ok2, nc2, ncost2, nst2, nfin2, _ = verify_and_schedule_rc_dag(
                            inst, ins_ord, new_res, preds, succs, compute_cp=False
                        )
                        if f_ok2 and nc2 < nc:
                            j_sc2 = nc2 + (alpha_gnn * (inst.durations[u][m_alt] - inst.durations[u][m_cur]) if use_gnn else 0.0)
                            cands.append((j_sc2, nc2, ncost2, ins_ord, new_res, nst2, nfin2, ("res_ins", u, m_alt)))

            # Move type B: Swap two critical-path tasks sharing the same resource (if no direct DAG edge)
            if inst.edges or np.any(inst.release_times > 0):
                b_evals = 0
                for idx_a in range(len(curr_cp) - 1):
                    if b_evals >= 12:
                        break
                    u = curr_cp[idx_a]
                    for idx_b in range(idx_a + 1, min(idx_a + 4, len(curr_cp))):
                        v = curr_cp[idx_b]
                        if int(curr_res[u]) != int(curr_res[v]):
                            continue
                        pu, pv = pos_map[u], pos_map[v]
                        if pu > pv:
                            u, v = v, u
                            pu, pv = pv, pu
                        if v in succs[u]:
                            continue
                        b_evals += 1
                        new_ord = curr_ord[:]
                        new_ord[pu], new_ord[pv] = new_ord[pv], new_ord[pu]
                        f_ok, nc, ncost, nst, nfin, _ = verify_and_schedule_rc_dag(
                            inst, new_ord, curr_res, preds, succs, compute_cp=False
                        )
                        if not f_ok:
                            continue
                        is_locked = (u, v) in locked_edges
                        ell_uv = _get_margin(v, u) if use_gnn else 0.0
                        lock_pen = (0.25 * tau_bar if c_stag >= tau_stag else 2.0 * tau_bar) if (is_locked and nc >= best_c - 1e-6) else 0.0
                        j_sc = nc + (alpha_gnn * tau_bar * math.tanh(ell_uv) if use_gnn else 0.0) + lock_pen
                        sig = ("swap", u, v)
                        cands.append((j_sc, nc, ncost, new_ord, curr_res, nst, nfin, sig))

                # Move type C: Critical-path task shift (move u earlier/later within DAG bounds)
                for u in curr_cp[:min(4, len(curr_cp))]:
                    pu = pos_map[u]
                    min_p = max([pos_map[p] + 1 for p in preds[u]], default=0)
                    max_p = min([pos_map[s] - 1 for s in succs[u]], default=N - 1)
                    for target_p in (min_p, max_p):
                        if target_p == pu or not (0 <= target_p < N):
                            continue
                        new_ord = curr_ord[:]
                        node = new_ord.pop(pu)
                        new_ord.insert(target_p, node)
                        f_ok, nc, ncost, nst, nfin, _ = verify_and_schedule_rc_dag(
                            inst, new_ord, curr_res, preds, succs, compute_cp=False
                        )
                        if f_ok:
                            sig = ("shift", u, target_p)
                            cands.append((nc, nc, ncost, new_ord, curr_res, nst, nfin, sig))

            # Move type D: 2-Opt Bottleneck Resource Exchange (swap u on bottleneck m_bot with v on m_alt)
            if has_flex and curr_cp:
                m_bot = int(curr_res[curr_cp[-1]])
                bot_tasks = [u for u in curr_cp if int(curr_res[u]) == m_bot and len(inst.eligible_resources[u]) > 1]
                if not bot_tasks:
                    bot_tasks = [u for u in range(N) if int(curr_res[u]) == m_bot and len(inst.eligible_resources[u]) > 1]
                if bot_tasks:
                    bot_tasks = sorted(bot_tasks, key=lambda u: -inst.durations[u][m_bot])[:5]
                    res_fin_max = np.zeros(inst.num_resources, dtype=np.float64)
                    for task_i in range(N):
                        rm = int(curr_res[task_i])
                        if curr_fin[task_i] > res_fin_max[rm]:
                            res_fin_max[rm] = curr_fin[task_i]
                    d_evals = 0
                    d_lim = 14 if not inst.edges else 10
                    v_lim = 3 if not inst.edges else 2
                    for u in bot_tasks:
                        if d_evals >= d_lim:
                            break
                        du_bot = inst.durations[u][m_bot]
                        for m_alt in inst.eligible_resources[u]:
                            if m_alt == m_bot or d_evals >= d_lim:
                                continue
                            du_alt = inst.durations[u][m_alt]
                            # Find tasks v on m_alt that can move to m_bot and shrink bottleneck
                            cands_v = []
                            for v in range(N):
                                if int(curr_res[v]) == m_alt and m_bot in inst.eligible_resources[v]:
                                    dv_bot = inst.durations[v][m_bot]
                                    dv_alt = inst.durations[v][m_alt]
                                    # Heuristic gain: bottleneck load drops if dv_bot < du_bot
                                    net_bot_drop = du_bot - dv_bot
                                    if net_bot_drop > 1e-6 or (res_fin_max[m_alt] + du_alt - dv_alt < curr_c - 1e-6):
                                        cands_v.append((-(net_bot_drop + (dv_alt - du_alt) * 0.25), v))
                            cands_v.sort()
                            for _, v in cands_v[:v_lim]:
                                d_evals += 1
                                new_res = curr_res.copy()
                                new_res[u] = m_alt
                                new_res[v] = m_bot
                                f_ok, nc, ncost, nst, nfin, _ = verify_and_schedule_rc_dag(
                                    inst, curr_ord, new_res, preds, succs, compute_cp=False
                                )
                                if f_ok:
                                    sig = ("exch", min(u, v), max(u, v))
                                    cands.append((nc, nc, ncost, curr_ord, new_res, nst, nfin, sig))

            if not cands:
                break

            cands.sort(key=lambda c: (c[0], c[1], c[2]))
            non_tabu = [c for c in cands if tabu.get(c[7], -1) <= it or c[1] < best_c - 1e-6]
            chosen = non_tabu[0] if non_tabu else cands[0]
            _, nc, ncost, new_ord, new_res, nst, nfin, sig = chosen
            tabu[sig] = it + base_tenure + (it % 3)

            # Extract critical path only for the accepted move (+ double justification when promising)
            if nc < best_c - 1e-6:
                dj_c, dj_cost, dj_ord, dj_st, dj_fin, ncp = double_justification_dag(inst, new_ord, new_res, preds, succs)
                if dj_c <= nc:
                    nc, ncost, new_ord, nst, nfin = dj_c, dj_cost, dj_ord, dj_st, dj_fin
            else:
                _, nc, ncost, nst, nfin, ncp = verify_and_schedule_rc_dag(
                    inst, new_ord, new_res, preds, succs, compute_cp=True
                )

            curr_c, curr_cost, curr_ord, curr_res, curr_st, curr_fin, curr_cp = nc, ncost, list(new_ord), new_res.copy(), nst, nfin, ncp
            if curr_c < best_c - 1e-6 or (abs(curr_c - best_c) <= 1e-6 and curr_cost < best_cost - 1e-6):
                best_c, best_cost, best_ord, best_res, best_st, best_fin, best_cp = (
                    curr_c, curr_cost, list(curr_ord), curr_res.copy(), curr_st.copy(), curr_fin.copy(), list(curr_cp)
                )
                c_stag = 0
            else:
                c_stag += 1

    repair_ms = (time.perf_counter() - t_r0) * 1000.0
    return DAGScheduleResult(
        feasible=True,
        makespan=float(best_c),
        total_cost=float(best_cost),
        start_times=best_st,
        finish_times=best_fin,
        assigned_resource=best_res,
        critical_path=best_cp,
        draft_makespan=float(draft_cmax),
        draft_time_ms=draft_ms,
        verify_time_ms=verify_ms,
        repair_time_ms=repair_ms,
        repair_iters=total_iters,
        hasse_locked_ratio=h_ratio,
    )


def solve_ortools_dag(
    inst: DAGInstance,
    time_limit_s: float = 1.0,
    num_workers: int = 1,
) -> Tuple[Optional[DAGScheduleResult], str, float]:
    """
    Exact OR-Tools CP-SAT baseline for Resource-Constrained DAG Scheduling
    with flexible eligible resources, resource capacities C_m >= 1, release times,
    and optional secondary resources.
    Returns (DAGScheduleResult or None, status_str, runtime_ms).
    """
    from ortools.sat.python import cp_model

    t0 = time.perf_counter()
    SCALE = 10  # 0.1 unit precision for float durations/release times
    N = inst.num_tasks
    M = inst.num_resources

    model = cp_model.CpModel()
    max_dur_sum = int(sum(max(inst.durations[u].values()) for u in range(N)) * SCALE)
    max_rel = int(max(inst.release_times) * SCALE) if N > 0 else 0
    horizon = max_dur_sum + max_rel + 100

    starts = []
    ends = []
    res_intervals: List[List[Any]] = [[] for _ in range(M)]
    mode_vars: List[Dict[int, Any]] = []

    for u in range(N):
        rel_u = int(round(float(inst.release_times[u]) * SCALE))
        el = inst.eligible_resources[u]
        min_d = int(round(min(inst.durations[u][m] for m in el) * SCALE))
        max_d = int(round(max(inst.durations[u][m] for m in el) * SCALE))

        s_u = model.NewIntVar(rel_u, horizon, f"s_{u}")
        e_u = model.NewIntVar(rel_u + min_d, horizon, f"e_{u}")
        starts.append(s_u)
        ends.append(e_u)

        mv: Dict[int, Any] = {}
        if len(el) == 1:
            m = el[0]
            d_m = int(round(inst.durations[u][m] * SCALE))
            iv = model.NewIntervalVar(s_u, d_m, e_u, f"iv_{u}_{m}")
            res_intervals[m].append(iv)
            sec_m = inst.secondary_req[u] if inst.secondary_req is not None else None
            if sec_m is not None and sec_m != m:
                res_intervals[sec_m].append(iv)
        else:
            b_list = []
            for m in el:
                b = model.NewBoolVar(f"x_{u}_{m}")
                mv[m] = b
                b_list.append(b)
                d_m = int(round(inst.durations[u][m] * SCALE))
                iv = model.NewOptionalIntervalVar(s_u, d_m, e_u, b, f"oiv_{u}_{m}")
                res_intervals[m].append(iv)
                sec_m = inst.secondary_req[u] if inst.secondary_req is not None else None
                if sec_m is not None and sec_m != m:
                    res_intervals[sec_m].append(iv)
            model.AddExactlyOne(b_list)
        mode_vars.append(mv)

    for u, v in inst.edges:
        model.Add(ends[u] <= starts[v])

    for m in range(M):
        ivs = res_intervals[m]
        if not ivs:
            continue
        cap = int(inst.resource_capacities[m])
        if cap <= 1:
            model.AddNoOverlap(ivs)
        else:
            model.AddCumulative(ivs, [1] * len(ivs), cap)

    cmax_var = model.NewIntVar(0, horizon, "cmax")
    model.AddMaxEquality(cmax_var, ends)
    model.Minimize(cmax_var)

    solver = cp_model.CpSolver()
    build_s = time.perf_counter() - t0
    rem_s = max(float(time_limit_s) - build_s, 0.005)
    solver.parameters.max_time_in_seconds = rem_s
    solver.parameters.num_search_workers = int(num_workers)
    status = solver.Solve(model)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    status_name = solver.StatusName(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, status_name, dt_ms

    st_arr = np.array([solver.Value(starts[u]) / SCALE for u in range(N)], dtype=np.float64)
    fin_arr = np.array([solver.Value(ends[u]) / SCALE for u in range(N)], dtype=np.float64)
    assigned = np.zeros(N, dtype=np.int64)
    total_cost = 0.0
    for u in range(N):
        el = inst.eligible_resources[u]
        if len(el) == 1:
            m_sel = el[0]
        else:
            m_sel = el[0]
            for m, b in mode_vars[u].items():
                if solver.Value(b) == 1:
                    m_sel = m
                    break
        assigned[u] = m_sel
        total_cost += float(inst.costs[u][m_sel])

    cmax = float(np.max(fin_arr)) if N > 0 else 0.0
    return (
        DAGScheduleResult(
            feasible=True,
            makespan=cmax,
            total_cost=total_cost,
            start_times=st_arr,
            finish_times=fin_arr,
            assigned_resource=assigned,
            critical_path=[],
            draft_makespan=cmax,
            verify_time_ms=dt_ms,
        ),
        status_name,
        dt_ms,
    )

