"""Host-galaxy dust for core-collapse events (opt-in; the simulator applies none by default).

The planned V19 core-collapse templates are dust-corrected (de-reddened), so the
survey-simulation standard pairs them with a separately simulated host-extinction
distribution. The priors below come from Vincenzi et al. 2021 (DES, arXiv:2012.07180),
Sec. 6.2 "Host galaxy extinction": the A_V distribution is "the sum of an exponential
distribution, exp(-A_V/tau), and a normal distribution N(mu, sigma)", with the CCM89
law at R_V = 3.1 (Sec. 3). The paper gives the parameters and the median simulated A_V
but NOT the relative weight of the two components, so the mixture weight ``w_exp`` here
is DERIVED (``'w_exp_derived': True``):

    pdf(A_V) = w * Exp(tau) + (1 - w) * N(mu, sigma),  both normalised on A_V >= 0,

with w solved so the mixture median equals the paper's quoted median A_V. The mixture
CDF is linear in w, so the solution is closed-form (no root-finder needed).

* ``r14_vincenzi21``: Rodney+2014 form, tau = 1.7, mu = 0, sigma = 0.6, median A_V = 0.49
  (Sec. 6.2, "Dust (R14)"). The paper has no per-subtype split.
* ``h98_vincenzi21``: Hatano+1998 form, tau = 0.05, mu = 0.45, sigma = 0.5, median
  A_V = 0.35 (Sec. 6.2, "Dust (H98)"). A systematics option.
"""
import numpy as np
from scipy.special import ndtr, ndtri

R_V = 3.1


def _solve_w(tau, mu, sigma, median):
    """Exponential weight w such that the mixture median equals ``median``."""
    a = ndtr(-mu / sigma)
    e_cdf = 1.0 - np.exp(-median / tau)
    g_cdf = (ndtr((median - mu) / sigma) - a) / (1.0 - a)
    w = (0.5 - g_cdf) / (e_cdf - g_cdf)
    if not 0.0 < w < 1.0:
        raise ValueError('median %g is not bracketed by the components' % median)
    return float(w)


def _prior(tau, mu, sigma, median_av):
    return {'dist': 'exponential + normal (truncated to A_V >= 0)',
            'tau': tau, 'mu': mu, 'sigma': sigma, 'median_av': median_av,
            'r_v': R_V, 'w_exp': _solve_w(tau, mu, sigma, median_av),
            'w_exp_derived': True}


HOST_DUST_PRIORS = {
    'r14_vincenzi21': _prior(1.7, 0.0, 0.6, 0.49),
    'h98_vincenzi21': _prior(0.05, 0.45, 0.5, 0.35),
}


def _get(prior):
    try:
        return HOST_DUST_PRIORS[prior]
    except KeyError:
        raise ValueError('unknown host-dust prior %r; known: %s'
                         % (prior, sorted(HOST_DUST_PRIORS)))


def mean_av(prior):
    """Analytic mean A_V of the named prior's mixture."""
    p = _get(prior)
    a = -p['mu'] / p['sigma']
    pdf_a = np.exp(-0.5 * a * a) / np.sqrt(2.0 * np.pi)
    tn_mean = p['mu'] + p['sigma'] * pdf_a / (1.0 - ndtr(a))
    return p['w_exp'] * p['tau'] + (1.0 - p['w_exp']) * tn_mean


def draw_host_av(prior, size=None):
    """Draw A_V [mag] from the prior's mixture using the global ``np.random`` stream
    (two uniforms per draw: component choice, then the inverse-CDF variate)."""
    p = _get(prior)
    pick = np.random.uniform(size=size)
    u = np.random.uniform(size=size)
    exp_av = -p['tau'] * np.log1p(-u)
    a = ndtr(-p['mu'] / p['sigma'])
    norm_av = p['mu'] + p['sigma'] * ndtri(a + u * (1.0 - a))
    out = np.where(pick < p['w_exp'], exp_av, norm_av)
    return float(out) if size is None else out


def draw_host_ebv(prior, size=None):
    """Draw E(B-V) = A_V / R_V from the named prior."""
    return draw_host_av(prior, size) / _get(prior)['r_v']


def add_host_dust(model, ebv, r_v=R_V):
    """Add rest-frame CCM89 host dust to an sncosmo model. Call AFTER the peak-magnitude
    normalisation so that stays intrinsic."""
    import sncosmo
    model.add_effect(sncosmo.CCM89Dust(), 'host', 'rest')
    model.set(hostebv=ebv, hostr_v=r_v)
