"""All-band (ugrizy) photometry for the colour-only lensed-SN identifier.

The colour-magnitude study uses one colour at one matched epoch. This module
records the **full colour vector** a real cadence delivers: the nearest detected
magnitude in every LSST band around the trigger (first-detection) epoch, plus the
same 15 observer-days later so the colour *evolution* is captured. No redshift is
used anywhere -- these are pure photometric colours.

:class:`MultiColourGenerator` runs any SN source (SN Ia or a core-collapse
template), lensed or not, through a real OpSim cadence and returns that vector, so
signal (lensed SN Ia) and every contaminant class get identical, cadence-realistic
treatment.
"""

import numpy as np
import sncosmo
from scipy.stats import skewnorm
from astropy.cosmology import WMAP9 as _WMAP9
from . import lightcurve as _lc

from .config import survey_dates
from .opsim import initialise_opsim_summary, create_sky_pointings
from .lightcurve import Transient, get_observations, fitted_peak_magnitude
from .lsst import bands as LSST_BANDS, CC_FRACTIONS, CC_TO_IA_RATE
from .colour_magnitude import ul_weight, cc_ul_weight, l_weight, cc_l_weight

# Adjacent-band colours across the ugrizy set.
ADJ_COLOURS = [('lsstu', 'lsstg'), ('lsstg', 'lsstr'), ('lsstr', 'lssti'),
               ('lssti', 'lsstz'), ('lsstz', 'lssty')]


def _nearest_detection_indices(lightcurve, epoch_obs, window=5.0):
    """Index of the nearest detected observation in each LSST band within
    ``window`` observer-days of ``epoch_obs``, or ``None`` where no
    detection falls in that window. Shared by :func:`band_photometry` and
    :func:`band_photometry_errors` so both pick exactly the same
    observation per band."""
    days = np.asarray(lightcurve.obs_days, dtype=float)
    filt = np.asarray(lightcurve.obs_filters)
    mag = np.asarray(lightcurve.obs_mag, dtype=float)
    det = np.isfinite(mag)

    idx = {}
    for b in LSST_BANDS:
        m = det & (filt == b[4:]) & (np.abs(days - epoch_obs) <= window)
        if not np.any(m):
            idx[b] = None
            continue
        candidates = np.where(m)[0]
        idx[b] = candidates[np.argmin(np.abs(days[candidates] - epoch_obs))]
    return idx


def band_photometry(lightcurve, epoch_obs, window=5.0):
    """Nearest detected magnitude in each LSST band within ``window`` observer-days
    of ``epoch_obs``.

    ``lightcurve.obs_days`` are observer-frame days since this image's t0, and
    ``obs_mag`` is inf below the single-visit depth / nan outside the model's
    wavelength range, so ``finite`` == detected.

    :return: dict ``{band: magnitude or nan}`` over all six LSST bands.
    """
    mag = np.asarray(lightcurve.obs_mag, dtype=float)
    idx = _nearest_detection_indices(lightcurve, epoch_obs, window)
    return {b: (float(mag[i]) if i is not None else np.nan) for b, i in idx.items()}


def band_photometry_errors(lightcurve, epoch_obs, window=5.0):
    """Magnitude error at the SAME nearest-detection index
    :func:`band_photometry` would pick for the same arguments -- used to
    propagate measurement uncertainty into colour features (see
    docs/superpowers/specs/2026-10-26-uncertainty-aware-noise-injection-design.md).

    :return: dict ``{band: magnitude error or nan}`` over all six LSST bands.
    """
    err = np.asarray(lightcurve.obs_mag_error, dtype=float)
    idx = _nearest_detection_indices(lightcurve, epoch_obs, window)
    return {b: (float(err[i]) if i is not None else np.nan) for b, i in idx.items()}


def _colours(mags, suffix=''):
    return {f'{a[-1]}{b[-1]}{suffix}': (mags[a] - mags[b]) for a, b in ADJ_COLOURS}


def _colours_errors(errs, suffix=''):
    """Quadrature-sum colour error for every pair :func:`_colours` forms,
    matching its key naming exactly (e.g. ``gr`` -> ``gr_err``,\
    ``gr_d`` -> ``gr_d_err``)."""
    return {f'{a[-1]}{b[-1]}{suffix}_err': np.sqrt(errs[a] ** 2 + errs[b] ** 2) for a, b in ADJ_COLOURS}


def first_detection_per_band(lightcurve, trigger):
    """For each LSST band, the earliest detection: its day relative to ``trigger``
    and its magnitude. Lets a colour vector be reconstructed as a function of how
    long one waits after the trigger to accumulate bands.

    :return: dicts ``(fd_day, fd_mag)`` keyed by band; NaN where a band is never
        detected. ``fd_day`` is observer-days after the trigger (>= 0).
    """
    days = np.asarray(lightcurve.obs_days, dtype=float)
    filt = np.asarray(lightcurve.obs_filters)
    mag = np.asarray(lightcurve.obs_mag, dtype=float)
    det = np.isfinite(mag)
    fd_day, fd_mag = {}, {}
    for b in LSST_BANDS:
        m = det & (filt == b[4:])
        if not np.any(m):
            fd_day[b] = np.nan; fd_mag[b] = np.nan; continue
        idx = np.where(m)[0]
        j = idx[np.argmin(days[idx])]          # earliest detection in this band
        fd_day[b] = float(days[j] - trigger)
        fd_mag[b] = float(mag[j])
    return fd_day, fd_mag


def event_multicolour(lightcurve, evolution_days=15.0, window=5.0, min_detections=5):
    """Colour feature vector for one light curve.

    The trigger epoch is the **first detection** in any band. Colours are formed at
    the trigger and ``evolution_days`` observer-days later; a colour is NaN when
    either band was not observed within ``window`` of that epoch.

    :param min_detections: minimum number of detected epochs (finite magnitude,
        i.e. SNR > 5) required across all bands. Defaults to 5, matching the
        detection threshold in Ponte Pérez et al. (2025).
    :return: dict of colours (``gr``, ``ri``, ...), their later-epoch counterparts
        (``gr_d``, ...), individual band magnitudes and errors, the brightest
        observed magnitude ``peakmag``, the trigger epoch, and how many bands
        were seen at trigger (``n_bands``); or ``None`` if fewer than
        ``min_detections`` visits were detected.
    """
    days = np.asarray(lightcurve.obs_days, dtype=float)
    mag = np.asarray(lightcurve.obs_mag, dtype=float)
    det = np.isfinite(mag)
    if np.sum(det) < min_detections:
        return None

    trigger = float(days[det].min())
    m0 = band_photometry(lightcurve, trigger, window)
    m1 = band_photometry(lightcurve, trigger + evolution_days, window)
    err0 = band_photometry_errors(lightcurve, trigger, window)
    err1 = band_photometry_errors(lightcurve, trigger + evolution_days, window)

    feat = {**_colours(m0), **_colours(m1, '_d'), **_colours_errors(err0), **_colours_errors(err1, '_d')}

    # Per-band trigger and evolution magnitudes and errors for band-matched CMD features
    for b in LSST_BANDS:
        b_name = b[-1]
        feat[b_name] = m0[b]
        feat[f'{b_name}_err'] = err0[b]
        feat[f'{b_name}_d'] = m1[b]
        feat[f'{b_name}_d_err'] = err1[b]

    # Three brightness features, so the classifier's magnitude input can be chosen
    # and compared (see docs/methods_and_results.md):
    #   peakmag          -- brightest observed sample across all bands (nanmin);
    #   peakmag_firstdet -- magnitude of the earliest detection (the trigger point),
    #                       the noisiest/faintest-biased option;
    #   peakmag_fit      -- parabola-fitted light-curve peak in the best-sampled
    #                       band, which interpolates the true peak between visits.
    # peakmag_fit has NO uncertainty companion -- it's a parabola-fit quantity, not
    # a single observation, and proper error propagation there is out of scope (see
    # docs/superpowers/specs/2026-10-26-uncertainty-aware-noise-injection-design.md).
    mag_err = np.asarray(lightcurve.obs_mag_error, dtype=float)
    det_idx = np.where(det)[0]
    first_idx = det_idx[np.argmin(days[det_idx])]
    peak_idx = det_idx[np.argmin(mag[det_idx])]
    feat['peakmag'] = float(mag[peak_idx])
    feat['peakmag_err'] = float(mag_err[peak_idx])
    feat['peakmag_firstdet'] = float(mag[first_idx])
    feat['peakmag_firstdet_err'] = float(mag_err[first_idx])
    filt = np.asarray(lightcurve.obs_filters)
    det_filters = filt[det]
    vals, counts = np.unique(det_filters, return_counts=True)
    best_band = 'lsst' + str(vals[int(np.argmax(counts))])
    feat['peakmag_fit'] = fitted_peak_magnitude(lightcurve, band=best_band)
    feat['trigger_day'] = trigger
    feat['n_bands'] = int(sum(np.isfinite(v) for v in m0.values()))

    # Per-band first-detection day (relative to trigger) and magnitude, for the
    # recovery-vs-waiting-time analysis.
    fd_day, fd_mag = first_detection_per_band(lightcurve, trigger)
    for b in LSST_BANDS:
        feat[f'fdday_{b[-1]}'] = fd_day[b]
        feat[f'fdmag_{b[-1]}'] = fd_mag[b]
    return feat


class MultiColourGenerator:
    """Run one SN source through the OpSim cadence and extract its colour vector.

    :param source: sncosmo source name (``'salt3'`` for SN Ia, or a Nugent
        core-collapse template such as ``'nugent-sn2p'``).
    :param min_detections: minimum detected visits required (default 5, matching
        Ponte Pérez et al. 2025).
    :param igm: if True, attenuate every event by Inoue+2014 intergalactic-medium
        absorption (:class:`cmsne.igm.IGMAbsorption`). The peak-magnitude
        normalisation stays intrinsic: the effect is added after it.
    :param host_dust: name of a prior in :data:`cmsne.dust.HOST_DUST_PRIORS` (or None,
        the default: no host dust, and no extra RNG draws). If set, every non-Ia event
        draws a host E(B-V) from it (the LAST per-attempt draw, after all existing
        latents), applies rest-frame CCM89 dust after the peak normalisation, and records
        ``host_ebv``. SN Ia never get host dust (SALT3's colour term already carries it).
    :param template_set: a key of :data:`cmsne.templates.TEMPLATE_SETS`. ``'nugent'``
        (default) uses ``source`` for every event and draws nothing extra. ``'v19'`` /
        ``'v19_raw'`` draw each non-Ia event's template from
        :class:`cmsne.templates.TemplateLibrary` inside :meth:`generate_one` (after the
        existing latents, before ``host_ebv``) and record it as ``template``. ``source``
        stays the class key (the Nugent name) used by the rate weight.
    :param iin_model: ``'bb'`` (default), ``'bb_supp'`` or ``'v19'``: the SN IIn template
        under a V19 ``template_set`` (:data:`cmsne.templates.IIN_MODELS`); must be
        ``'bb'`` with ``template_set='nugent'``. ``'bb_supp'`` is a fixed template
        (:class:`cmsne.uv_suppression.UVSuppressedSource`), drawn without consuming RNG.
    """

    def __init__(self, source='salt3', min_detections=5, igm=False, host_dust=None,
                 template_set='nugent', iin_model='bb'):
        self.source = source
        self.min_detections = min_detections
        self.igm = igm
        if host_dust is not None:
            from .dust import HOST_DUST_PRIORS
            if host_dust not in HOST_DUST_PRIORS:
                raise ValueError('unknown host-dust prior %r; known: %s'
                                 % (host_dust, sorted(HOST_DUST_PRIORS)))
        self.host_dust = host_dust
        self.is_ia = (source == 'salt3')
        from .templates import TemplateLibrary, load_source
        self.template_set = template_set
        self.iin_model = iin_model
        lib = TemplateLibrary(template_set, iin_model=iin_model)
        self.library = lib if (lib.is_multi(source) and not self.is_ia) else None
        # Loaded once (fail fast: no silent fallback) and reused by generate_one.
        # sncosmo.Model(source=<instance>) takes a shallow copy with its own parameter
        # array, so per-event amplitude/z/effects never touch these instances.
        self._sources = {}
        if self.library is not None:
            self._sources = {name: load_source(name) for name in self.library.sources(source)}

    _PEAK0_CACHE = {}

    def _set_cached_peakabsmag(self, model, lensed_abs):
        """``model.set_source_peakabsmag(lensed_abs, 'lsstr', 'ab')`` without re-running
        sncosmo's peak search each event, for sources whose only parameter is
        ``amplitude`` (fixed shape; others fall back to sncosmo). The rest-frame peak magnitude of a
        non-Ia template at unit amplitude is a constant, so cache it per source and
        apply sncosmo's own amplitude rescaling (``Source.set_peakmag``).

        The cache is keyed on the MODEL's source name and version (not ``self.source``),
        so per-event templates never reuse another template's peak."""
        if list(model.source.param_names) != ['amplitude']:
            # Shape depends on other parameters (salt2/salt3 x1, c, ...): the
            # unit-amplitude peak is not a constant, so use sncosmo's own call.
            model.set_source_peakabsmag(lensed_abs, 'lsstr', 'ab')
            return
        z = model.parameters[0]
        if z <= 0.:
            raise ValueError('absolute magnitude undefined when z<=0.')
        name = getattr(model.source, 'name', None) or self.source
        key = (name, getattr(model.source, 'version', None))
        peak0 = self._PEAK0_CACHE.get(key)
        if peak0 is None:
            if '-uvsupp-' in name:               # built, not in sncosmo's registry
                from .templates import load_source
                src = load_source(name)
            else:
                src = sncosmo.get_source(name, version=key[1])
            peak0 = self._PEAK0_CACHE[key] = (
                src.peakmag('lsstr', 'ab'), float(src.parameters[0]))
        m = lensed_abs + _WMAP9.distmod(z).value
        model.set(amplitude=peak0[1] * 10. ** (0.4 * (peak0[0] - m)))

    def _attach_host_dust(self, model, ebv):
        """Add rest-frame CCM89 host dust (before the IGM effect) unless this is an Ia or
        dust is off. Called AFTER the peak-magnitude normalisation so that stays intrinsic."""
        if self.host_dust is None or self.is_ia or ebv is None:
            return
        from .dust import HOST_DUST_PRIORS, add_host_dust
        add_host_dust(model, ebv, HOST_DUST_PRIORS[self.host_dust]['r_v'])

    def _attach_igm(self, model, z):
        """Add Inoue+2014 IGM absorption to ``model`` (observer frame) if enabled.
        Called AFTER the peak-magnitude normalisation so that stays intrinsic."""
        if not self.igm:
            return
        from .igm import IGMAbsorption
        model.add_effect(IGMAbsorption(), 'igm', 'obs')
        model.set(igmz=z)

    def generate_one(self, z, abs_mag, magnification, times, ra, dec,
                     mjd_high=None, evolution_days=15.0, window=5.0,
                     min_detections=None, verbose=False, source=None):
        """One event through the cadence. ``magnification`` = 1 for an unlensed
        event. Returns the colour feature dict (with ``z``, ``magnification``
        attached) or ``None`` if the event is never detected.

        :param source: this event's sncosmo template. ``None`` (default) means
            ``self.source``, or, with a multi-template ``template_set``, one template
            drawn here from the library (recorded as ``template``)."""
        if min_detections is None:
            min_detections = self.min_detections
        if mjd_high is None:
            mjd_high = survey_dates[3]

        if source is None and self.library is not None:
            # After the caller's latents, before host_ebv (see cmsne.templates).
            source = self.library.draw(self.source)
        if source is None:
            model = sncosmo.Model(source=self.source)
        else:
            src = self._sources.get(source)
            if src is None:                      # explicit source= outside the library
                from .templates import load_source
                src = self._sources[source] = load_source(source)
            model = sncosmo.Model(source=src)
        host_ebv = None
        if self.is_ia:
            x1 = skewnorm.rvs(-8.24, 1.23, 1.67)
            c = skewnorm.rvs(2.48, -0.089, 0.12)
            model.set(z=z, x1=x1, c=c)
        else:
            model.set(z=z)
            if self.host_dust is not None:
                # Last per-attempt draw (after generate_many's latents); nothing is
                # drawn when dust is off, so the legacy RNG stream is unchanged.
                from .dust import draw_host_ebv
                host_ebv = draw_host_ebv(self.host_dust)

        lensed_abs = abs_mag - 2.5 * np.log10(magnification)
        try:
            # Normalise in lsstr; if the model doesn't cover lsstr at this z the
            # event is not usable for a colour trigger anyway.
            if _lc._VECTORISED:
                self._set_cached_peakabsmag(model, lensed_abs)
            else:
                model.set_source_peakabsmag(lensed_abs, 'lsstr', 'ab')
        except Exception:
            return None
        self._attach_host_dust(model, host_ebv)
        self._attach_igm(model, z)

        gen = initialise_opsim_summary([ra], [dec], verbose=verbose)
        lc = get_observations(Transient(model, times), gen, model, time_delay_=0.0,
                              mjd_high=mjd_high, Show=False, use_previous=False,
                              Verbose=verbose)
        if lc is None:
            return None

        feat = self._event_features(lc, evolution_days, window, min_detections=min_detections)
        if feat is None:
            return None
        feat['z'] = z
        feat['magnification'] = magnification
        if host_ebv is not None:
            feat['host_ebv'] = host_ebv
        if source is not None:
            feat['template'] = source
        return feat

    def _event_features(self, lc, evolution_days, window, min_detections=5):
        """Hook for the feature dict extracted from one light curve.

        Overridden by :class:`cmsne.trajectory.TrajectoryGenerator` to extract
        an N-point trajectory instead of the two-point (trigger,
        trigger+evolution_days) vector. Kept as a method (not a free function
        call) so subclasses can swap the extraction logic without duplicating
        :meth:`generate_one`'s OpSim/model plumbing."""
        return event_multicolour(lc, evolution_days, window, min_detections=min_detections)

    def generate_many(self, n, kind, z_range, abs_mag_avg, abs_mag_sig,
                      magnification_range=(2.0, 50.0),
                      mjd_range=(survey_dates[0], survey_dates[3]),
                      mjd_high=None, min_detections=None, verbose=False,
                      mu_sampler=None):
        """Draw ``n`` events of one class and keep the detected ones.

        :param kind: ``'lensed'`` applies a magnification drawn from
            ``magnification_range``; anything else is unlensed (magnification 1).
        :param z_range: redshift sampling range for this source/class.
        :param abs_mag_avg, abs_mag_sig: peak absolute-magnitude distribution.
        :param mu_sampler: optional zero-argument callable returning one
            magnification (e.g. :func:`cmsne.importance_sampling.make_mu_sampler`),
            called in place of ``np.random.uniform(*magnification_range)`` for
            lensed events only. ``None`` (default) keeps the uniform draw.
        """
        if min_detections is None:
            min_detections = self.min_detections
        lensed = (kind == 'lensed')
        pop = []
        for _ in range(n):
            z = np.random.uniform(*z_range)
            if lensed:
                mu = mu_sampler() if mu_sampler is not None else np.random.uniform(*magnification_range)
            else:
                mu = 1.0
            abs_mag = np.random.normal(abs_mag_avg, abs_mag_sig)
            times = np.random.uniform(*mjd_range)
            ra, dec = create_sky_pointings(10)
            if len(ra) == 0:
                continue
            r = self.generate_one(z, abs_mag, mu, times, ra[0], dec[0],
                                  mjd_high=mjd_high, min_detections=min_detections,
                                  verbose=verbose)
            if r is not None:
                pop.append(r)
        return pop


def rate_weight(kind_source, z, magnification, source=None,
                z_range=None, magnification_range=None, n_attempted=None):
    """Per-event rate weight, matching the population it belongs to.

    ``kind_source`` is one of ``'sig'`` (lensed Ia), ``'uIa'`` (unlensed Ia),
    ``'uCC'`` (unlensed core-collapse), ``'lCC'`` (lensed core-collapse). For the
    core-collapse kinds, pass the sncosmo ``source`` so the weight is scaled by that
    sub-type's volumetric fraction (:data:`cmsne.lsst.CC_FRACTIONS`).

    If ``z_range`` and ``n_attempted`` are provided, returns the exact Monte Carlo
    weight contributing directly to the annual detection rate [events/year] in LSST WFD:
        w_i = (V_sample / N_attempted) * differential_rate_density
    """
    from .rates import absolute_rate_weight
    return absolute_rate_weight(
        kind_source, z, magnification=magnification, source=source,
        z_range=z_range, magnification_range=magnification_range,
        n_attempted=n_attempted
    )
