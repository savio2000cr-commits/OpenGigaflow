"""Coefficient-binned crash attribution (Sisask et al. §5.4) from the per-agent frame export."""

import numpy as np

from opengigaflow.ocean.drive import binding


DEFAULT_COEF_THRESHOLDS = (0.1, 0.25, 0.5, 1.0, 2.0)
NO_PARTNER_IDX = -1
AGENT_I32_ACTIVE_IDX = 3


class CrashEventTracker:
    """Collects one coefficient pair per policy-policy collision and the coefficients of each off-road entry."""

    def __init__(self, env_count, agent_capacity):
        self.previous_partner_idx = np.full((env_count, agent_capacity), NO_PARTNER_IDX, dtype=np.int32)
        self.previous_offroad = np.zeros((env_count, agent_capacity), dtype=bool)
        self.pair_coefs = []
        self.offroad_coefs = []
        self.non_policy_partner_count = 0
        self.population_coefs = []

    def observe_frame(self, agent_i32, metrics_f32, coefs_f32):
        """Record the collisions and off-road entries that first appear in this (env, agent, field) frame."""
        partner_idx = agent_i32[..., binding.AGENT_I32_COLLISION_PARTNER_IDX]
        is_active = agent_i32[..., AGENT_I32_ACTIVE_IDX] == 1
        self.population_coefs.append(coefs_f32[is_active])
        is_offroad = (metrics_f32[..., binding.METRIC_OFFROAD_IDX] > 0.0) & is_active
        self.offroad_coefs.append(coefs_f32[is_offroad & ~self.previous_offroad])
        self.previous_offroad = is_offroad
        is_new = (partner_idx != NO_PARTNER_IDX) & (partner_idx != self.previous_partner_idx) & is_active
        for env_idx, agent_idx in zip(*np.nonzero(is_new)):
            other_idx = partner_idx[env_idx, agent_idx]
            if not is_active[env_idx, other_idx]:
                self.non_policy_partner_count += 1
                continue
            mutual = partner_idx[env_idx, other_idx] == agent_idx
            # a mutual pair is recorded once: by the lower index when both are new, else by whichever came first
            already_recorded = self.previous_partner_idx[env_idx, other_idx] == agent_idx or (
                is_new[env_idx, other_idx] and other_idx < agent_idx
            )
            if mutual and already_recorded:
                continue
            self.pair_coefs.append((coefs_f32[env_idx, agent_idx], coefs_f32[env_idx, other_idx]))
        self.previous_partner_idx[...] = partner_idx


def _share_below(values, threshold):
    return float(np.mean(values < threshold)) if values.size else float("nan")


def attribute_collisions(tracker, coef_idx, thresholds=DEFAULT_COEF_THRESHOLDS):
    """Per threshold: share of collisions with at least one / both agents below it, and the random-pair baseline."""
    pair_values = np.array([(first[coef_idx], second[coef_idx]) for first, second in tracker.pair_coefs])
    pair_values = pair_values.reshape(-1, 2)
    population = np.concatenate(tracker.population_coefs)[:, coef_idx]
    bins = []
    for threshold in thresholds:
        population_share = _share_below(population, threshold)
        bins.append(
            {
                "threshold": float(threshold),
                "collision_share_any_below": _share_below(pair_values.min(axis=1), threshold),
                "collision_share_both_below": _share_below(pair_values.max(axis=1), threshold),
                "random_pair_share_any_below": 1.0 - (1.0 - population_share) ** 2,
                "random_pair_share_both_below": population_share**2,
            }
        )
    return {
        "coef_idx": int(coef_idx),
        "collision_pair_count": len(pair_values),
        "non_policy_partner_collision_count": tracker.non_policy_partner_count,
        "bins": bins,
    }


def attribute_offroad(tracker, coef_idx, thresholds=DEFAULT_COEF_THRESHOLDS):
    """Per threshold: share of off-road entries by agents below it, and the share of agent-steps below it."""
    offroad_values = np.concatenate(tracker.offroad_coefs)[:, coef_idx]
    population = np.concatenate(tracker.population_coefs)[:, coef_idx]
    bins = [
        {
            "threshold": float(threshold),
            "offroad_share_below": _share_below(offroad_values, threshold),
            "population_share_below": _share_below(population, threshold),
        }
        for threshold in thresholds
    ]
    return {"coef_idx": int(coef_idx), "offroad_event_count": int(offroad_values.size), "bins": bins}
