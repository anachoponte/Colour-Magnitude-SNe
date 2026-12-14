"""Per-event SED template libraries for the core-collapse classes.

By default each core-collapse class uses one Nugent template (``'nugent'`` set). The
``'v19'`` set instead draws each event's SED from the Vincenzi et al. (2019, MNRAS
489, 5802; arXiv:1908.05228) multi-object library, the survey-simulation standard:

* ``'v19'``     -- the host-dust-corrected ``v19-<sn>-corr`` templates (the default V19
  set; pair with an explicit host-dust prior, see :mod:`cmsne.dust`).
* ``'v19_raw'`` -- the same SNe, non-corrected ``v19-<sn>`` templates (the DES
  baseline, for the ``v19_raw`` preset).

The template lists are read from sncosmo's registry metadata
(``sncosmo.models._SOURCES.get_loaders_metadata()``, field ``'type'``), never
hard-coded. Expected counts per set: SN II 23, IIb 12, Ib 12, Ic 7, Ic-BL 6, IIn 6.

Class mapping (cmsne class key -> V19 subtypes):

* ``sn1bc`` -> SN IIb + Ib + Ic + Ic-BL, subtype probabilities from Shivvers et al.
  (2017) Table 3 (see :data:`SHIVVERS17_SE_FRACTIONS`), uniform within a subtype.
* ``sn2l``  -> the SN II fast decliners, Delta V_50 > :data:`SN2L_DV50_CUT` = 1.0 mag
  (DECIDE-1; see :data:`V19_SN2L`).
* ``sn2p``  -> the remaining SN II templates (:data:`V19_SN2P`), except SN 1987A,
  which is excluded from both (:data:`V19_SNII_EXCLUDED`).

Why 1.0 mag and not Faran et al.'s 0.5 mag (user decision, 14 Dec 2026): the literal
0.5-mag cut put 15 of the 23 V19 SN II into II-L, because V19 samples the continuous
II-P/II-L decline-rate distribution (Anderson et al. 2014, ApJ 786, 67) rather than two
distinct classes. The stricter cut keeps sn2p's light-curve-shape distribution
representative of the bulk of SNe II, and sn2p carries 55% of the CC rate
(:data:`cmsne.lsst.CC_FRACTIONS`). Faran's 0.5 mag is kept as
:data:`FARAN14_DV50_CUT` for reference only.
* ``sn2n``  -> selected by ``iin_model`` (Task 6): ``'bb'`` (default) = ``nugent-sn2n``,
  exactly a blackbody in the UV; ``'bb_supp'`` = that blackbody with the Ponte Perez+2025
  UV suppression (:mod:`cmsne.uv_suppression`, fiducial law); ``'v19'`` = the six V19 SN
  IIn templates (the comparison variant). The two blackbody variants bracket the paper.
  Under ``'nugent'`` ``iin_model`` must be the default ``'bb'`` (anything else is rejected,
  not silently ignored).
* ``Ia``    -> ``salt3`` in every set.

Luminosity functions are unchanged (DECIDE-3): each class keeps its (M, sigma) from
:data:`cmsne.lsst.contaminant_info`, because ``set_source_peakabsmag`` renormalises
every template; V19 supplies only the SED and the light-curve shape.

**Rate weights need no change.** The template is drawn from the same distribution
(:meth:`TemplateLibrary.probs`) under both the proposal and the target population, so
its density cancels in the importance weight; the weight still depends only on
(z, magnification) and the class's Nugent ``source`` key, which stays the key of
:data:`cmsne.lsst.CC_FRACTIONS`.

**Draw order.** The template is drawn inside ``MultiColourGenerator.generate_one``
(so the importance-sampling boost path, which calls ``generate_one`` directly, also
draws it): after all existing per-attempt latents and before the host-dust E(B-V).
The ``'nugent'`` set draws nothing, so the legacy RNG stream is unchanged.
"""
import os
import numpy as np
import sncosmo

# ---- DECIDE-1: SN II-L vs II-P -----------------------------------------------------------
#: Faran et al. (2014, MNRAS 445, 554) define SNe II-L as declining by more than 0.5 mag
#: in V over the first 50 days after V-band maximum.
FARAN14_DV50_CUT = 0.5   # reference only; not the cut used

#: The II-L cut actually used: Delta V_50 > 1.0 mag (user decision, 14 Dec 2026; see the
#: module docstring for why it replaces :data:`FARAN14_DV50_CUT`).
SN2L_DV50_CUT = 1.0

#: SN II templates excluded from BOTH sn2l and sn2p, with the reason.
V19_SNII_EXCLUDED = {
    '1987a': 'peculiar blue-supergiant-progenitor event (slow rise to a ~85-d maximum); '
             'neither a II-L nor a II-P, so it is not used for either class',
}

#: Rest-frame (z=0) V-band decline ``Delta V_50`` [mag] of each V19 SN II ``-corr``
#: template, computed by :func:`delta_v50` (sncosmo ``bessellv``, AB, 0.1-day grid).
#: "Maximum" is the EARLIEST epoch within 0.05 mag of the brightest V point: on a flat
#: plateau the global brightest point is noise (ASASSN-14jb's is at +49 d, which would
#: give 1.24 mag by measuring into the plateau drop; with the tolerance it is -0.05,
#: the well-known plateau). The tolerance changes no other classification. All 23
#: templates cover V-max + 50 d (shortest: 2009kr to +77.6 d), so none is excluded.
#: The same SN -> class labels are used for the raw (``v19_raw``) templates: the
#: classification is a property of the SN, and the raw 2009N template has a 0.4-mag
#: one-epoch V spike at +50 d that would otherwise flip it (raw dV50 1.70 vs 0.02).
#: SN 1987A's value is recorded but it is excluded (:data:`V19_SNII_EXCLUDED`).
V19_SNII_DV50 = {
    '1987a': 1.221, '1999em': 0.157, '2004et': 0.326, '2007od': 0.739,
    '2008bj': 0.631, '2008in': 0.359, '2009bw': 0.812, '2009dd': 0.804,
    '2009ib': 0.267, '2009kr': 1.140, '2009n': 0.018, '2012a': 0.534,
    '2012aw': 0.178, '2013ab': 0.624, '2013am': 0.197, '2013by': 1.092,
    '2013ej': 0.944, '2013fs': 0.846, '2014g': 1.340, '2016bkv': 1.208,
    '2016x': 0.683, 'asassn14jb': -0.049, 'asassn15oz': 0.749,
}
#: Fast decliners (dV50 > SN2L_DV50_CUT): the ``sn2l`` templates.
#: = ['2009kr', '2013by', '2014g', '2016bkv'].
V19_SN2L = sorted(k for k, v in V19_SNII_DV50.items()
                  if v > SN2L_DV50_CUT and k not in V19_SNII_EXCLUDED)
#: The remaining SN II (18 templates): the ``sn2p`` templates.
V19_SN2P = sorted(k for k, v in V19_SNII_DV50.items()
                  if v <= SN2L_DV50_CUT and k not in V19_SNII_EXCLUDED)

# ---- DECIDE-3: stripped-envelope subtype probabilities -------------------------------------
#: Relative fractions of the stripped-envelope subtypes, Shivvers et al. (2017, PASP 129,
#: 054201; arXiv:1609.02922), Table 3 "This Work" column, in per cent of stripped-envelope
#: SNe: IIb 34.0, IIb-pec 2.0, Ib 35.6, Ic 21.5, Ic-pec 3.2, Ic-BL 3.7 (sum 100.0). Peculiar
#: labels are grouped with their normal subtype, as in their Figure 21.
SHIVVERS17_SE_FRACTIONS = {
    'SN IIb':   (34.0 + 2.0) / 100.0,
    'SN Ib':    35.6 / 100.0,
    'SN Ic':    (21.5 + 3.2) / 100.0,
    'SN Ic-BL': 3.7 / 100.0,
}

#: cmsne class key -> {V19 subtype ('type' metadata): probability of that subtype}.
#: ``'SN II-L'`` / ``'SN II-P'`` are the DECIDE-1 split of ``'SN II'``.
V19_CLASS_SUBTYPES = {
    'sn1bc': dict(SHIVVERS17_SE_FRACTIONS),
    'sn2l':  {'SN II-L': 1.0},
    'sn2p':  {'SN II-P': 1.0},
    'sn2n':  {'SN IIn': 1.0},
}

#: Known template sets. ``None`` corr flag = the single-Nugent default.
TEMPLATE_SETS = {
    'nugent':  {'corr': None, 'description': 'one Nugent template per class (default)'},
    'v19':     {'corr': True, 'description': 'Vincenzi+2019 host-dust-corrected (-corr)'},
    'v19_raw': {'corr': False, 'description': 'Vincenzi+2019 non-corrected (DES baseline)'},
}


#: Selectable SN IIn models for the V19 template sets (see the module docstring).
IIN_MODELS = {
    'bb':      'nugent-sn2n, exactly a blackbody in the UV (default)',
    'bb_supp': 'nugent-sn2n with the Ponte Perez+2025 Eq. 10 UV suppression (fiducial law)',
    'v19':     'the six Vincenzi+2019 SN IIn templates',
}


def load_source(name):
    """``sncosmo.get_source(name)`` (or, for a ``'<base>-uvsupp-<law>'`` name, the
    :class:`cmsne.uv_suppression.UVSuppressedSource`), raising :class:`RuntimeError` naming the source and
    ``SNCOSMO_DATA_DIR`` if it is neither cached nor downloadable. Never falls back."""
    try:
        if '-uvsupp-' in name:
            from .uv_suppression import get_uvsupp_source
            return get_uvsupp_source(name)
        return sncosmo.get_source(name)
    except Exception as e:
        raise RuntimeError(
            'could not load sncosmo source %r (not cached locally and could not be '
            'downloaded; SNCOSMO_DATA_DIR=%r): %r'
            % (name, os.environ.get('SNCOSMO_DATA_DIR'), e)) from e


def delta_v50(source, tol=0.05, step=0.1):
    """Rest-frame (z=0) V-band decline over the 50 days after V maximum [mag], the
    Faran et al. (2014) II-L diagnostic. Maximum is the earliest epoch within ``tol`` mag
    of the brightest point (see :data:`V19_SNII_DV50`). NaN if the template does not
    cover maximum + 50 d."""
    src = load_source(source) if isinstance(source, str) else source
    model = sncosmo.Model(source=src)
    t = np.arange(src.minphase(), src.maxphase() + 1e-9, step)
    v = model.bandmag('bessellv', 'ab', t)
    i_max = int(np.nanargmin(v))
    j = int(np.where(v <= v[i_max] + tol)[0][0])
    if t[j] + 50.0 > src.maxphase():
        return float('nan')
    return float(model.bandmag('bessellv', 'ab', t[j] + 50.0) - v[j])


def _v19_registry(corr):
    """{V19 'type' metadata: sorted source names} from sncosmo's registry."""
    from sncosmo.models import _SOURCES
    out = {}
    for m in _SOURCES.get_loaders_metadata():
        name = m['name']
        if not name.startswith('v19-') or name.endswith('-corr') != corr:
            continue
        out.setdefault(m['type'], []).append(name)
    return {k: sorted(v) for k, v in out.items()}


def _class_key(cls):
    """'nugent-sn2p' / 'sn2p' -> 'sn2p'; 'salt3' / 'Ia' -> 'Ia'."""
    if cls in ('salt3', 'Ia', 'ia'):
        return 'Ia'
    return cls.replace('nugent-', '')


class TemplateLibrary:
    """The per-class template pool and draw probabilities of one template set.

    :param name: a key of :data:`TEMPLATE_SETS` (``'nugent'``, ``'v19'``, ``'v19_raw'``).
    :param iin_model: a key of :data:`IIN_MODELS`: what ``sn2n`` draws under a V19 set.
        Default ``'bb'`` (``nugent-sn2n``). Must be ``'bb'`` for the ``'nugent'`` set.
    """

    def __init__(self, name='nugent', iin_model='bb'):
        if name not in TEMPLATE_SETS:
            raise ValueError('unknown template set %r; known: %s' % (name, sorted(TEMPLATE_SETS)))
        if iin_model not in IIN_MODELS:
            raise ValueError('unknown iin_model %r; known: %s' % (iin_model, sorted(IIN_MODELS)))
        if TEMPLATE_SETS[name]['corr'] is None and iin_model != 'bb':
            raise ValueError("iin_model=%r needs a V19 template set; template set %r keeps "
                             "nugent-sn2n" % (iin_model, name))
        self.name = name
        self.iin_model = iin_model
        corr = TEMPLATE_SETS[name]['corr']
        self.subtypes = {} if corr is None else _v19_registry(corr)
        self._pool = {}
        if corr is not None:
            suf = '-corr' if corr else ''
            split = {'SN II-L': ['v19-%s%s' % (s, suf) for s in V19_SN2L],
                     'SN II-P': ['v19-%s%s' % (s, suf) for s in V19_SN2P]}
            excl = {'v19-%s%s' % (s, suf) for s in V19_SNII_EXCLUDED}
            missing = (set(split['SN II-L'] + split['SN II-P'])
                       ^ (set(self.subtypes.get('SN II', [])) - excl))
            if missing:
                raise RuntimeError('V19 SN II registry disagrees with the recorded dV50 '
                                   'table: %s' % sorted(missing))
            for cls, subs in V19_CLASS_SUBTYPES.items():
                names, probs = [], []
                for st, f in subs.items():
                    srcs = split[st] if st in split else self.subtypes[st]
                    names += srcs
                    probs += [f / len(srcs)] * len(srcs)
                p = np.asarray(probs, dtype=float)
                self._pool[cls] = (names, p / p.sum())
            if iin_model == 'bb':
                del self._pool['sn2n']
            elif iin_model == 'bb_supp':
                from .uv_suppression import FIDUCIAL_LAW
                self._pool['sn2n'] = (['nugent-sn2n-uvsupp-%s' % FIDUCIAL_LAW], np.ones(1))

    def subtype_counts(self):
        """{V19 subtype: number of templates} (empty for ``'nugent'``)."""
        return {k: len(v) for k, v in self.subtypes.items()}

    def sources(self, cls):
        """Template source names for class ``cls`` (``'sn2p'`` or ``'nugent-sn2p'``)."""
        key = _class_key(cls)
        if key == 'Ia':
            return ['salt3']
        if key in self._pool:
            return list(self._pool[key][0])
        return ['nugent-%s' % key]

    def probs(self, cls):
        """Draw probabilities aligned with :meth:`sources`."""
        key = _class_key(cls)
        if key in self._pool:
            return self._pool[key][1].copy()
        return np.ones(1)

    def is_multi(self, cls):
        """True when class ``cls`` draws its template per event (one RNG draw)."""
        return _class_key(cls) in self._pool

    def draw(self, cls):
        """One template name for class ``cls``. Consumes one ``np.random.choice`` draw
        for a multi-template class and nothing otherwise."""
        key = _class_key(cls)
        if key not in self._pool:
            return self.sources(cls)[0]
        names, p = self._pool[key]
        if len(names) == 1:                      # fixed template: no RNG draw
            return names[0]
        return names[int(np.random.choice(len(names), p=p))]
