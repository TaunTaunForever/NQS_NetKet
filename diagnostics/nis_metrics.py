from __future__ import annotations
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from samplers.importance_weights import effective_sample_size


def weighted_variational_statistics(local_estimators, weights_normalized):
    """NetKet-style expectation statistics for independent SNIS samples.

    ``Mean``, ``Variance`` and ``ErrorOfMean`` mirror the fields exposed by
    ``nk.stats.Stats``. The error is the self-normalized ratio-estimator
    influence estimate for the real part of the expectation. The weighted
    local-energy variance is a separate physical diagnostic. Neither quantity
    accounts for finite-pool bias or missing modes of the proposal.
    """
    estimators = jnp.asarray(local_estimators)
    weights = jnp.asarray(weights_normalized, dtype=jnp.float64)
    mean = jnp.sum(weights * estimators)
    variance = jnp.real(jnp.sum(weights * jnp.abs(estimators - mean) ** 2))
    ess = effective_sample_size(weights)
    n = weights.size
    influence_variance = jnp.sum(
        jnp.square(weights) * jnp.square(jnp.real(estimators - mean))
    )
    error = jnp.sqrt(influence_variance * (n / (n - 1))) if n > 1 else jnp.nan
    return {
        "Mean": mean,
        "Variance": variance,
        "ErrorOfMean": error,
        "ESS": ess,
    }


def paired_weighted_energy_difference(
    before_local_energies,
    before_weights,
    after_local_energies,
    after_weights,
    *,
    global_sum=jnp.sum,
    n_samples=None,
):
    """Difference and uncertainty for two SNIS energies on the same pool.

    The difference of the two self-normalized ratio influences retains the
    covariance between the estimates. This estimates Monte Carlo uncertainty,
    not finite-pool bias. ``global_sum`` supports a sharded proposal axis.
    """
    before = jnp.real(jnp.asarray(before_local_energies))
    after = jnp.real(jnp.asarray(after_local_energies))
    weights_before = jnp.asarray(before_weights, dtype=jnp.float64)
    weights_after = jnp.asarray(after_weights, dtype=jnp.float64)
    if not (before.shape == after.shape == weights_before.shape == weights_after.shape):
        raise ValueError("paired energy arrays and weights must have matching shapes")
    if n_samples is None:
        n_samples = before.size
    if n_samples < 2:
        raise ValueError("paired energy uncertainty requires at least two proposal draws")

    weights_before = weights_before / global_sum(weights_before)
    weights_after = weights_after / global_sum(weights_after)
    mean_before = global_sum(weights_before * before)
    mean_after = global_sum(weights_after * after)
    influence = (
        weights_after * (after - mean_after)
        - weights_before * (before - mean_before)
    )
    variance = (n_samples / (n_samples - 1)) * global_sum(influence**2)
    return mean_after - mean_before, jnp.sqrt(jnp.maximum(variance, 0.0))

def compare_distributions_smallN(logp_exact, logq_exact):
    lp, lq = (jnp.asarray(x, dtype=jnp.float64) for x in (logp_exact, logq_exact))
    p, q = jnp.exp(lp-logsumexp(lp)), jnp.exp(lq-logsumexp(lq))
    m = .5*(p+q)
    klpq, klqp = jnp.sum(p*(jnp.log(p)-jnp.log(q))), jnp.sum(q*(jnp.log(q)-jnp.log(p)))
    return {"KL_pq": klpq, "KL_qp": klqp, "JS": .5*jnp.sum(p*(jnp.log(p)-jnp.log(m)))+.5*jnp.sum(q*(jnp.log(q)-jnp.log(m))),
            "TV": .5*jnp.sum(jnp.abs(p-q)), "exact_ESS_from_q_to_p": 1/jnp.sum(q*(p/q)**2)}

def summarize_weight_batch(logw_raw, weights_normalized, *, target_logp_exact=None, proposal_logq_exact=None):
    lw, w = jnp.asarray(logw_raw), jnp.asarray(weights_normalized)
    out = {"ESS": effective_sample_size(w), "ESS_frac": effective_sample_size(w)/w.size,
           "logw_min": jnp.min(lw), "logw_max": jnp.max(lw), "logw_mean": jnp.mean(lw), "logw_var": jnp.var(lw),
           "entropy_of_weights": -jnp.sum(w*jnp.log(jnp.maximum(w, jnp.finfo(w.dtype).tiny))),
           "participation_ratio": effective_sample_size(w), "top1_weight": jnp.max(w),
           "top5_weight_sum": jnp.sum(jnp.sort(w)[-min(5,w.size):]),
           "max_weight_ratio": jnp.exp(jnp.minimum(jnp.max(lw)-jnp.min(lw), 700.))}
    if target_logp_exact is not None and proposal_logq_exact is not None: out.update(compare_distributions_smallN(target_logp_exact, proposal_logq_exact))
    return out
