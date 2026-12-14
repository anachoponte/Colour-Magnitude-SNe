"""Intergalactic-medium (IGM) absorption for sncosmo models.

Implements the Inoue, Shimizu, Iwata & Tanaka (2014, MNRAS 442, 1805; "Inoue14")
mean IGM transmission: Lyman-alpha forest (LAF) and damped Lyman-alpha (DLA)
absorption in the Lyman series and the Lyman continuum. The line coefficients
below are the Table 2 values of that paper; the continuum expressions are its
Eqs. 25-29 (Lyman series: Eqs. 21-23 and 26-27).

The transcription was cross-checked against the public reference implementation
in eazy-py (``eazy/igm.py``, class ``Inoue14``, with its ``LAFcoeff.txt`` and
``DLAcoeff.txt``): ``tests/test_zrange_igm.py`` compares against stored eazy values
spanning every branch (script: ``tests/make_igm_reference.py``). The paper itself
was not consulted directly.

The effect acts in the OBSERVER frame and depends on the source redshift::

    model.add_effect(IGMAbsorption(), 'igm', 'obs')
    model.set(igmz=z)
"""
import numpy as np
import sncosmo

# Rows: (j, lambda_j [Angstrom], A_LAF_1, A_LAF_2, A_LAF_3); j is the upper level
# of the Lyman line (2 = Lyman-alpha ... 40).
_LAF_TABLE = np.array([
    (2, 1215.670, 1.68976e-02, 2.35379e-03, 1.02611e-04),
    (3, 1025.720, 4.69229e-03, 6.53625e-04, 2.84940e-05),
    (4, 972.537, 2.23898e-03, 3.11884e-04, 1.35962e-05),
    (5, 949.743, 1.31901e-03, 1.83735e-04, 8.00974e-06),
    (6, 937.803, 8.70656e-04, 1.21280e-04, 5.28707e-06),
    (7, 930.748, 6.17843e-04, 8.60640e-05, 3.75186e-06),
    (8, 926.226, 4.60924e-04, 6.42055e-05, 2.79897e-06),
    (9, 923.150, 3.56887e-04, 4.97135e-05, 2.16720e-06),
    (10, 920.963, 2.84278e-04, 3.95992e-05, 1.72628e-06),
    (11, 919.352, 2.31771e-04, 3.22851e-05, 1.40743e-06),
    (12, 918.129, 1.92348e-04, 2.67936e-05, 1.16804e-06),
    (13, 917.181, 1.62155e-04, 2.25878e-05, 9.84689e-07),
    (14, 916.429, 1.38498e-04, 1.92925e-05, 8.41033e-07),
    (15, 915.824, 1.19611e-04, 1.66615e-05, 7.26340e-07),
    (16, 915.329, 1.04314e-04, 1.45306e-05, 6.33446e-07),
    (17, 914.919, 9.17397e-05, 1.27791e-05, 5.57091e-07),
    (18, 914.576, 8.12784e-05, 1.13219e-05, 4.93564e-07),
    (19, 914.286, 7.25069e-05, 1.01000e-05, 4.40299e-07),
    (20, 914.039, 6.50549e-05, 9.06198e-06, 3.95047e-07),
    (21, 913.826, 5.86816e-05, 8.17421e-06, 3.56345e-07),
    (22, 913.641, 5.31918e-05, 7.40949e-06, 3.23008e-07),
    (23, 913.480, 4.84261e-05, 6.74563e-06, 2.94068e-07),
    (24, 913.339, 4.42740e-05, 6.16726e-06, 2.68854e-07),
    (25, 913.215, 4.06311e-05, 5.65981e-06, 2.46733e-07),
    (26, 913.104, 3.73821e-05, 5.20723e-06, 2.27003e-07),
    (27, 913.006, 3.45377e-05, 4.81102e-06, 2.09731e-07),
    (28, 912.918, 3.19891e-05, 4.45601e-06, 1.94255e-07),
    (29, 912.839, 2.97110e-05, 4.13867e-06, 1.80421e-07),
    (30, 912.768, 2.76635e-05, 3.85346e-06, 1.67987e-07),
    (31, 912.703, 2.58178e-05, 3.59636e-06, 1.56779e-07),
    (32, 912.645, 2.41479e-05, 3.36374e-06, 1.46638e-07),
    (33, 912.592, 2.26347e-05, 3.15296e-06, 1.37450e-07),
    (34, 912.543, 2.12567e-05, 2.96100e-06, 1.29081e-07),
    (35, 912.499, 1.99967e-05, 2.78549e-06, 1.21430e-07),
    (36, 912.458, 1.88476e-05, 2.62543e-06, 1.14452e-07),
    (37, 912.420, 1.77928e-05, 2.47850e-06, 1.08047e-07),
    (38, 912.385, 1.68222e-05, 2.34330e-06, 1.02153e-07),
    (39, 912.353, 1.59286e-05, 2.21882e-06, 9.67268e-08),
    (40, 912.324, 1.50996e-05, 2.10334e-06, 9.16925e-08),
])

# Rows: (j, lambda_j [Angstrom], A_DLA_1, A_DLA_2).
_DLA_TABLE = np.array([
    (2, 1215.670, 1.61698e-04, 5.38995e-05),
    (3, 1025.720, 1.54539e-04, 5.15129e-05),
    (4, 972.537, 1.49767e-04, 4.99222e-05),
    (5, 949.743, 1.46031e-04, 4.86769e-05),
    (6, 937.803, 1.42893e-04, 4.76312e-05),
    (7, 930.748, 1.40159e-04, 4.67196e-05),
    (8, 926.226, 1.37714e-04, 4.59048e-05),
    (9, 923.150, 1.35495e-04, 4.51650e-05),
    (10, 920.963, 1.33452e-04, 4.44841e-05),
    (11, 919.352, 1.31561e-04, 4.38536e-05),
    (12, 918.129, 1.29785e-04, 4.32617e-05),
    (13, 917.181, 1.28117e-04, 4.27056e-05),
    (14, 916.429, 1.26540e-04, 4.21799e-05),
    (15, 915.824, 1.25041e-04, 4.16804e-05),
    (16, 915.329, 1.23614e-04, 4.12046e-05),
    (17, 914.919, 1.22248e-04, 4.07494e-05),
    (18, 914.576, 1.20938e-04, 4.03127e-05),
    (19, 914.286, 1.19681e-04, 3.98938e-05),
    (20, 914.039, 1.18469e-04, 3.94896e-05),
    (21, 913.826, 1.17298e-04, 3.90995e-05),
    (22, 913.641, 1.16167e-04, 3.87225e-05),
    (23, 913.480, 1.15071e-04, 3.83572e-05),
    (24, 913.339, 1.14011e-04, 3.80037e-05),
    (25, 913.215, 1.12983e-04, 3.76609e-05),
    (26, 913.104, 1.11972e-04, 3.73241e-05),
    (27, 913.006, 1.11002e-04, 3.70005e-05),
    (28, 912.918, 1.10051e-04, 3.66836e-05),
    (29, 912.839, 1.09125e-04, 3.63749e-05),
    (30, 912.768, 1.08220e-04, 3.60734e-05),
    (31, 912.703, 1.07337e-04, 3.57789e-05),
    (32, 912.645, 1.06473e-04, 3.54909e-05),
    (33, 912.592, 1.05629e-04, 3.52096e-05),
    (34, 912.543, 1.04802e-04, 3.49340e-05),
    (35, 912.499, 1.03991e-04, 3.46636e-05),
    (36, 912.458, 1.03198e-04, 3.43994e-05),
    (37, 912.420, 1.02420e-04, 3.41402e-05),
    (38, 912.385, 1.01657e-04, 3.38856e-05),
    (39, 912.353, 1.00908e-04, 3.36359e-05),
    (40, 912.324, 1.00168e-04, 3.33895e-05),
])

_LAM = _LAF_TABLE[:, 1][:, None]          # (n_lines, 1)
_ALAF = [_LAF_TABLE[:, k][:, None] for k in (2, 3, 4)]
_ADLA = [_DLA_TABLE[:, k][:, None] for k in (2, 3)]
_LAM_L = 911.8                             # Lyman limit [Angstrom]
_Z1_LAF, _Z2_LAF = 1.2, 4.7
_Z1_DLA = 2.0


def _tau_series(z_s, lobs):
    """Lyman-series optical depth (LAF + DLA) at observed wavelengths ``lobs``."""
    lobs = lobs[None, :]
    absorbing = lobs < _LAM * (1.0 + z_s)
    # LAF: three redshift regimes of the line-of-sight number density.
    r = lobs / _LAM
    laf = np.where(lobs < _LAM * (1.0 + _Z1_LAF), _ALAF[0] * r ** 1.2,
                   np.where(lobs < _LAM * (1.0 + _Z2_LAF),
                            _ALAF[1] * r ** 3.7, _ALAF[2] * r ** 5.5))
    dla = np.where(lobs < _LAM * (1.0 + _Z1_DLA), _ADLA[0] * r ** 2,
                   _ADLA[1] * r ** 3)
    return np.where(absorbing, laf + dla, 0.0).sum(axis=0)


def _tau_continuum_laf(z_s, lobs):
    x = lobs / _LAM_L
    tau = np.zeros_like(lobs)
    a = lobs < _LAM_L * (1.0 + z_s)
    hi1 = lobs >= _LAM_L * (1.0 + _Z1_LAF)
    if z_s < _Z1_LAF:
        tau[a] = 0.3248 * (x[a] ** 1.2 - (1.0 + z_s) ** -0.9 * x[a] ** 2.1)
    elif z_s < _Z2_LAF:
        m = a & hi1
        tau[m] = 2.545e-2 * ((1.0 + z_s) ** 1.6 * x[m] ** 2.1 - x[m] ** 3.7)
        m = a & ~hi1
        tau[m] = (2.545e-2 * (1.0 + z_s) ** 1.6 * x[m] ** 2.1
                  + 0.3248 * x[m] ** 1.2 - 0.2496 * x[m] ** 2.1)
    else:
        top = lobs > _LAM_L * (1.0 + _Z2_LAF)
        mid = hi1 & (lobs < _LAM_L * (1.0 + _Z2_LAF))
        low = lobs < _LAM_L * (1.0 + _Z1_LAF)
        m = a & top
        tau[m] = 5.221e-4 * ((1.0 + z_s) ** 3.4 * x[m] ** 2.1 - x[m] ** 5.5)
        m = a & mid
        tau[m] = (5.221e-4 * (1.0 + z_s) ** 3.4 * x[m] ** 2.1
                  + 0.2182 * x[m] ** 2.1 - 2.545e-2 * x[m] ** 3.7)
        m = a & low
        tau[m] = (5.221e-4 * (1.0 + z_s) ** 3.4 * x[m] ** 2.1
                  + 0.3248 * x[m] ** 1.2 - 3.140e-2 * x[m] ** 2.1)
    return tau


def _tau_continuum_dla(z_s, lobs):
    x = lobs / _LAM_L
    tau = np.zeros_like(lobs)
    a = lobs < _LAM_L * (1.0 + z_s)
    if z_s < _Z1_DLA:
        tau[a] = (0.2113 * (1.0 + z_s) ** 2.0
                  - 0.07661 * (1.0 + z_s) ** 2.3 * x[a] ** -0.3
                  - 0.1347 * x[a] ** 2.0)
    else:
        hi = lobs >= _LAM_L * (1.0 + _Z1_DLA)
        m = a & hi
        tau[m] = (0.04696 * (1.0 + z_s) ** 3.0
                  - 0.01779 * (1.0 + z_s) ** 3.3 * x[m] ** -0.3
                  - 0.02916 * x[m] ** 3.0)
        m = a & ~hi
        tau[m] = (0.6340 + 0.04696 * (1.0 + z_s) ** 3.0
                  - 0.01779 * (1.0 + z_s) ** 3.3 * x[m] ** -0.3
                  - 0.1347 * x[m] ** 2.0 - 0.2905 * x[m] ** -0.3)
    return tau


def igm_transmission(z_s, lobs):
    """Mean IGM transmission ``exp(-tau)`` (Inoue+2014) for a source at ``z_s``.

    :param z_s: source redshift
    :param lobs: observed-frame wavelengths [Angstrom]
    :return: array of transmission, 1 redward of Lyman-alpha (rest frame)
    """
    lobs = np.atleast_1d(np.asarray(lobs, dtype=float))
    if z_s <= 0.0:
        return np.ones_like(lobs)
    tau = (_tau_series(z_s, lobs) + _tau_continuum_laf(z_s, lobs)
           + _tau_continuum_dla(z_s, lobs))
    return np.exp(-tau)


class IGMAbsorption(sncosmo.PropagationEffect):
    """Inoue+2014 IGM absorption as an observer-frame propagation effect."""
    _param_names = ['z']
    param_names_latex = ['z_{IGM}']
    _minwave = 0.0
    _maxwave = 1.0e6

    def __init__(self):
        self._parameters = np.array([0.0])

    def propagate(self, wave, flux, phase=None):
        """Multiply ``flux`` by the transmission at observed ``wave`` [Angstrom]."""
        return flux * igm_transmission(float(self._parameters[0]), wave)
