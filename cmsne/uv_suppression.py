"""Rest-frame UV suppression of a template SED, for the Type IIn blackbody bracket.

Type IIn supernovae dominate the lensed core-collapse rate in this simulation and their
UV output is poorly known. The Nugent IIn template (``nugent-sn2n``) is exactly a
blackbody in the UV; this module adds the suppressed counterpart, so that the two bracket
the treatment of Ponte Perez et al. (2025, MNRAS 546; arXiv:2504.14433).

The law (DECIDE-4: the user's own paper's prescription)
-------------------------------------------------------
Ponte Perez et al. 2025, Sec. 2.4, Eq. 10 multiply the blackbody flux density by a
broken power law (introduced by Yan et al. 2018, ApJ 858, 91, arXiv:1710.04155, building
on Nicholl et al. 2017, for superluminous supernovae)::

    f_lambda = f_lambda,BB * (lambda / lambda0)**beta     for lambda <  lambda0
    f_lambda = f_lambda,BB                                for lambda >= lambda0

``lambda0`` is "the wavelength below which the suppression occurs" and ``beta`` "the
power law index governing the strength of the suppression". The paper's template grid
spans 2600 <= lambda0 <= 3600 A and 0.5 <= beta <= 4.0 (Yan+2018 used 2800-3500 A and
0.6-3.0). The factor has no time dependence (Sec. 4.4) and is applied to the rest-frame
template before k-correction (the template is a rest-frame sncosmo source; Sec. 2.4/2.6;
the paper does not state "rest frame" in words, this is the reading of its method).

Which parameters are fiducial: the paper names no single default. Its baseline in the
parameter scans (Figs. 3, 5-10) is beta = 1.0 at lambda0 = 2800 A, the SLSN-like value
of lambda0 (Sec. 3.1); that is :data:`FIDUCIAL_LAW`. Its headline "60-80 per cent of the
blackbody detections recovered" is lambda0 = 2800 A with beta spanning ~1.0-3.0
(Abstract, Sec. 4.5; Sec. 3.1 quotes 0.8-3.0). The other named presets in :data:`LAWS`
are points the paper states explicitly.
"""
import copy
import numpy as np
import sncosmo

CITATION = ('Ponte Perez et al. 2025, MNRAS 546 (arXiv:2504.14433) Sec. 2.4 Eq. 10, '
            'after Yan et al. 2018, ApJ 858, 91 (arXiv:1710.04155)')

#: Named (beta, lambda0 [Angstrom]) presets of the paper's power-law law.
LAWS = {
    'yan18_b1.0_l2800': {'beta': 1.0, 'lam0': 2800.0},   # FIDUCIAL: paper's scan baseline
    'yan18_b0.8_l2800': {'beta': 0.8, 'lam0': 2800.0},   # Sec. 3.1 lower end, SLSN-like
    'yan18_b3.0_l2800': {'beta': 3.0, 'lam0': 2800.0},   # strong end of the 60-80% range
    'yan18_b0.5_l2600': {'beta': 0.5, 'lam0': 2600.0},   # mildest grid point (~10% drop)
    'yan18_b3.0_l3400': {'beta': 3.0, 'lam0': 3400.0},   # Fig. 3 high-suppression example
    'yan18_b4.0_l3600': {'beta': 4.0, 'lam0': 3600.0},   # extreme, "likely unphysical"
}
FIDUCIAL_LAW = 'yan18_b1.0_l2800'


def power_law_suppression(wave, beta, lam0):
    """Paper Eq. 10 factor S(lambda): (lambda/lam0)**beta below ``lam0`` (Angstrom,
    rest frame), exactly 1 at and above it. 0 < S <= 1 for beta >= 0."""
    wave = np.asarray(wave, dtype=float)
    return np.where(wave < lam0, (np.clip(wave, 1e-9, None) / lam0) ** beta, 1.0)


class UVSuppressedSource(sncosmo.Source):
    """``base`` template with its rest-frame flux multiplied by S(lambda) (<= 1).

    :param base: an sncosmo source (instance or registered name); must have a single
        ``amplitude`` parameter.
    :param law: a key of :data:`LAWS` (its parameters are used), or ``'power_law'`` with
        explicit ``beta`` and ``lam0`` keywords.
    The phase/wave grid is the base's. The name is ``'<base>-uvsupp-<law>'`` (distinct
    from the base, so per-source caches never collide); ``param_names == ['amplitude']``.
    """
    _param_names = ['amplitude']
    param_names_latex = ['A']

    def __init__(self, base, law=FIDUCIAL_LAW, name=None, **params):
        if isinstance(base, str):
            base = sncosmo.get_source(base)
        if list(base.param_names) != ['amplitude']:
            raise ValueError('base source must have only an amplitude parameter, got %r'
                             % (base.param_names,))
        if law in LAWS:
            if params:
                raise ValueError('law %r takes no extra parameters' % law)
            params = dict(LAWS[law])
            tag = law
        elif law == 'power_law':
            if set(params) != {'beta', 'lam0'}:
                raise ValueError("law 'power_law' needs exactly beta= and lam0=")
            tag = 'power_law_b%g_l%g' % (params['beta'], params['lam0'])
        else:
            raise ValueError('unknown UV-suppression law %r; known: %s'
                             % (law, sorted(LAWS) + ['power_law']))
        if params['beta'] < 0 or params['lam0'] <= 0:
            raise ValueError('need beta >= 0 and lam0 > 0')
        self.law, self.beta, self.lam0 = law, float(params['beta']), float(params['lam0'])
        base_name = getattr(base, 'name', None) or 'source'
        self.name = name or '%s-uvsupp-%s' % (base_name, tag)
        self.version = getattr(base, 'version', None)
        self._phase = base._phase
        self._wave = base._wave
        self._parameters = np.array([1.])
        self._base = copy.copy(base)            # private copy, pinned at unit amplitude
        self._base._parameters = np.array([1.])

    def suppression(self, wave):
        """S(lambda) at rest-frame ``wave`` [Angstrom]."""
        return power_law_suppression(wave, self.beta, self.lam0)

    def _flux(self, phase, wave):
        return (self._parameters[0] * self._base._flux(phase, wave)
                * self.suppression(wave)[None, :])


def get_uvsupp_source(name):
    """Build the source for a registered name ``'<base>-uvsupp-<preset>'``."""
    base, sep, law = name.partition('-uvsupp-')
    if not sep or law not in LAWS:
        raise ValueError('not a registered UV-suppressed source name: %r' % name)
    return UVSuppressedSource(base, law)
