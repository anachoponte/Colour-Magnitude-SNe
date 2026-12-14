# Population-Model Upgrade (templates, z frontier, IGM, dust) + mu^-1 Production Run — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:subagent-driven-development (recommended) or superpowers-extended-cc:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single-Nugent-template, r-band-truncated, dust-free, IGM-free population with the survey-simulation standard (V19 `-corr` library + host dust + IGM, z range set by detectability), keep Nugent as a systematics variant, then run the mu^-1-tilted production generation and ranking on the new baseline.

**Architecture:** Four independent physics switches added to the generator (`template_set`, `z_range_mode`, `igm`, `host_dust`), plus an IIn UV-suppression wrapper source and the mu-tilt in `generate_with_boosting`. Every switch defaults to current behaviour, so the existing esstarget/brute15 results stay reproducible bit-for-bit, and the old run can be reproduced as the "Nugent legacy" systematics variant. A measurement job and a 1x-N sensitivity run come before the expensive production run.

**Tech Stack:** Python, sncosmo (sources, `PropagationEffect`, `CCM89Dust`), numpy, pytest in `cmsne-env`, SLURM on BlueBEAR.

**Spec:** No separate spec file. The design is the literature review in this conversation (14 Dec 2026), summarised in "Background" below. Write it into `docs/session_writeup.md` as part of Task 12.

## Background (why this plan exists)

- **The redshift frontier is an artefact of template coverage.** `scripts/run_dual_schema.py:58` samples `z_range = redshift_limits(source, 'lsstr', 'lsstr')`. That is the redshift at which the template stops covering observed r, not the redshift at which events stop being detectable.
  - Measured: `nugent-*` stops at z = 4.37 and salt3 at 1.68.
  - lensed_sn2n detections pile up against the 4.37 edge (51 of 1419 events lie in z 3.5–4.37), so the population is truncated there.
- **Survey-simulation consensus** (DES Vincenzi+2021, PLAsTiCC, SCOTCH, skysurvey):
  - Use the V19 multi-object library with dust-corrected (`-corr`) templates, plus a separately simulated host-extinction distribution.
  - Treat template choice as a systematic by comparing libraries.
  - Model IIn parametrically, as PLAsTiCC does with MOSFiT CSM.
  - The lensed-SN literature (Goldstein+2019, the DESI retrospective) still uses Nugent. The user's own paper (Ponte Pérez+2025) uses a blackbody ± UV suppression for IIn.
- **Gaps in cmsne.** There is no dust of any kind and no IGM absorption (a grep for `CCM89Dust|F99Dust|add_effect` finds nothing).
- **UV below about 1600–2000 Å is unconstrained in every library.** Bands outside a template's coverage are therefore left as non-detections (SNANA practice), not extrapolated. The one exception is the IIn blackbody bracket.

## Global Constraints

- **Defaults:** every new switch defaults to current behaviour. With all switches at their defaults, `generate_with_boosting` output for a fixed seed must be identical to HEAD `00c4e42`. Each task that touches the generator carries a test for this.
- **Weights:** rate weights stay `(v_sample / n_attempted) * density` with `v_sample = Δz·Δμ`. Δz is the range actually sampled, so widening z changes `v_sample` consistently.
- **Template draws need no weight correction:** the template draw is part of the target population, so proposal and target are identical in that dimension.
- **Rate-weighted statistics:** any rate-weighted median, share or percentile uses the `cmsne.importance_sampling` `weighted_*` helpers.
- **BlueBEAR:** never run Python on the login node; `sbatch` everything. Ranking jobs on esstarget-sized data use `--mem=240G`. Check the `run_dual_schema.py` `CLASSES` index mapping (0 lensed_Ia, 1 unlensed_Ia, 2 unlensed_sn1bc, 3 lensed_sn1bc, 4 unlensed_sn2l, 5 lensed_sn2l, 6 unlensed_sn2n, 7 lensed_sn2n, 8 unlensed_sn2p, 9 lensed_sn2p) before writing any `--class-index` table.
- **OpSim DB:** the default in `run_dual_schema_bluebear.sh` (v5.3.2) no longer exists. Every new job sets `CMSNE_OPSIM_DB` explicitly to the DB recorded in the esstarget manifest (read it in Task 1), and the manifest of each new run records it.
- **Tests:** run in `cmsne-env` (`conda run -n cmsne-env pytest ...`), not bare `python`.
- **Figures and results:** figures and result JSONs go in `docs/figures/population_model/` and are committed. Per-event pickles and CSVs stay on BlueBEAR.
- **Off limits:** do not touch `code_final/` or `newresults*`.
- **Git:** commit only when the user OKs it, and never push unless asked. A "commit" step below means stage the files and ask.

**User decisions (already made):**
- "No renormalisation" to the resolvable multiply-imaged population. mu ∈ [2, 50] stays the target population.
- Keep all six targets, including lensed_sn2l (reported as a null result if necessary).
- 0.1% FPR is the target tier; 0.01% is out of scope.
- Boosting stays at `pilot_frac=0.85`. Do not add `--no-boost`.
- mu^-1 is the tilt to use, chosen from the spike: worst gain 0.75x, and 6 of the 12 thin points reach ESS 13.
- The vectorised bandflux and cached peakabsmag speed-ups are approved ("your suggestions are good").
- Extending IIn with a blackbody, with and without UV suppression, is the user's suggestion and is in scope.

**Deferred decisions — ANSWERED by the user on 14 Dec 2026:** DECIDE-1 = A (V19 fast-decliner subset); DECIDE-2 = REVISED: Vincenzi+2021 §6.2 shows the DES baseline uses raw host-extincted V19 with no added dust; the user chose `-corr` V19 + the R14 host prior (A_V: exp τ=1.7 + N(0, 0.6), R_V=3.1, median 0.49; the mixing weight is fitted to that median and flagged as derived). Raw V19 with no dust (the DES baseline) becomes the `v19_raw` systematics preset; DECIDE-3 = A (keep cmsne M, σ; templates ∝ subtype fraction); DECIDE-4 = the user's paper (Ponte Pérez+2025, arXiv:2504.14433), which uses the Yan+2018 suppression model; DECIDE-5 = A (no lens dust, stated as a limitation). The original option text follows for reference.

**Deferred decisions (original text):**
- **DECIDE-1 — II-L templates.**
  - Why it is open: V19 has no II-L class, and skysurvey merges IIL into SN II, which would collapse lensed_sn2l into sn2p and conflict with "keep all six targets".
  - Option A (recommended): a V19 SN II fast-decliner subset (selection rule to be defined in Task 5 from the template light curves, e.g. a decline rate over 50 days above a threshold), with Nugent sn2l as the variant.
  - Option B: keep `nugent-sn2l` in every configuration.
  - Not affected under either option: CC_FRACTIONS, the class count, and the class order.
- **DECIDE-2 — host-dust prior.**
  - Why it is open: no recorded choice, and the numbers must come from a primary paper.
  - Option A (recommended): the DES 5-yr core-collapse prior from Vincenzi+2021 (arXiv:2012.07180).
  - Option B: Goldstein+2019 (arXiv:1809.10147), which also includes lens dust.
  - The chosen paper's distribution and R_V are copied into `cmsne/dust.py` with the citation.
  - Not affected: Ia colour (salt3 `c` already carries host reddening for Ia, so **Ia gets no extra host dust under either option**).
- **DECIDE-3 — luminosity functions with V19.**
  - Option A (recommended): keep the cmsne `contaminant_info` (M, σ) per class and `CC_FRACTIONS`. V19 supplies only the SED and light-curve shape (`set_source_peakabsmag` renormalises anyway). Within a class, templates are drawn with probability ∝ the subtype's volumetric fraction (sn1bc: IIb/Ib/Ic/Ic-BL), uniform within a subtype.
  - Option B: per-subtype V19 luminosity functions. This changes absolute rates and breaks comparability with every number so far.
- **DECIDE-4 — IIn UV-suppression law.**
  - Option A (recommended): the prescription in the user's paper (Ponte Pérez+2025). The user supplies its form and parameters.
  - Option B: MOSFiT linear suppression below 3000 Å.
  - Option C: the Yan+2018 power law (λ0 in 2600–3600 Å).
  - Not affected: the unsuppressed blackbody variant, which is `nugent-sn2n` itself (it is exactly a blackbody in the UV).
- **DECIDE-5 — lens-galaxy dust.**
  - Why it is open: it needs a lens redshift, which cmsne does not draw.
  - Option A (recommended): defer, and state it as a limitation.
  - Option B: draw z_lens and add lens dust in the observer frame at z_lens (a new latent, out of scope for this plan).

## Review Focus

1. **Bands the template does not cover at high z.** `get_app_magnitude` must return NaN, never raise and never crash `_event_features`, when observed u/g/r fall below the template's blue edge, and the event must still be detectable in i/z/y. Pinned in Task 3.
2. **Rate density beyond the old z cap.** The Ia DTD interpolator (`rates.py:275`) uses `fill_value='extrapolate'` with cubic interpolation. Beyond its grid it can go negative or blow up. `f_z` and `dtau_dmu_dz` must be finite and ≥ 0 on the whole new range. Pinned in Task 3.
3. **sncosmo V19 data on compute nodes.** V19 sources download on first use, and compute nodes may have no internet. A job must fail fast with a clear message rather than generating with a fallback template. Pinned in Task 5 (the loader raises if a source is unavailable) and handled operationally in Task 10 (sync the cache before submitting).
4. **IGM applied twice or to the normalisation.** `set_source_peakabsmag` must stay intrinsic (rest-frame, pre-IGM, pre-dust), and IGM must not be double-counted when the model is rebuilt. Pinned in Task 3.
5. **mu-tilt applied to the boost draws as well as the pilot.** Only the pilot draw is tilted. The boost draws (KDE/box) and `p_boost_total` are unchanged, and the pilot term of the mixture density is `f_pilot·p_tilt/p_uniform`. Pinned in Task 8.

---

### Task 1: Measure the z-edge pile-up and the OpSim DB of the esstarget run

**Goal:** Quantify, per class, how much rate-weighted detected population sits near the current z cap. This produces the before-numbers that justify Task 3 and that Task 10 is compared against.

**Files:**
- Create: `scripts/diag_z_edge_share.py`
- Create: `scripts/run_diag_z_edge_bluebear.sh`
- Output: `docs/figures/population_model/z_edge/z_edge_<class>.json`

**Acceptance Criteria:**
- [ ] Each of the 10 classes in `results/esstarget_62886623` gets these fields:
  - `z_cap`
  - rate-weighted share of detected weight with z > 0.9·z_cap and with z > 0.75·z_cap, with a bootstrap 68% interval
  - weighted z quantiles 0.5 / 0.9 / 0.99 (via `weighted_quantile`)
  - `n` and ESS in each slice
- [ ] The JSON records the OpSim DB path read from the run's `manifest.json`.
- [ ] Runs via sbatch only. The JSONs are copied back into the repo.

**Verify:** `conda run -n cmsne-env python scripts/diag_z_edge_share.py --help` exits 0 locally, and the sbatch job writes 10 JSONs with `share_top10pct` keys.

**Steps:**
- [ ] Implement `main()`:
  - Load each class pickle.
  - Take `e['z']` and `e['weight']`.
  - `z_cap = manifest z_range[1]` if recorded, else `redshift_limits(source,'lsstr','lsstr')[1]`.
  - Bootstrap over events with 1000 resamples, seed 0.
- [ ] Wrapper: 32G, 2h, `CMSNE_OPSIM_DB` unused (no generation).
- [ ] Run it. Record in the Task 12 notes the classes whose top-10% share exceeds 1%: those are truncated.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["scripts/diag_z_edge_share.py", "scripts/run_diag_z_edge_bluebear.sh"], "verifyCommand": "conda run -n cmsne-env python scripts/diag_z_edge_share.py --help", "acceptanceCriteria": ["10 JSONs with weighted top-10%/top-25% z-edge shares + bootstrap CI", "OpSim DB from manifest recorded", "run via sbatch"], "modelTier": "mechanical"}
```

---

### Task 2: Generator speed-ups (vectorised bandflux, cached peak normalisation)

**Goal:** Cut cost per attempt by about 1.8x with output identical to HEAD.

**Files:**
- Modify: `cmsne/lightcurve.py` (`get_observations`, `get_app_magnitude`)
- Modify: `cmsne/multicolour.py:213-228` (`generate_one`)
- Test: `tests/test_cmsne.py`

**Acceptance Criteria:**
- [ ] For each of salt3 and nugent-sn2p, 200 attempts with seed 1 produce feature dicts equal to HEAD.
  - NaN-aware equality, with float fields within `rtol=1e-12`.
  - The same set of detected events, with the same RNG state at the end.
- [ ] Measured attempts/hr on the local profile (`prof_gen.py` setup, local OpSim v5.3.5) is at least 1.6x HEAD's. Report both numbers.

**Verify:** `conda run -n cmsne-env pytest tests/test_cmsne.py -k "speedup_equivalence" -v` → PASS

**Steps:**
- [ ] **Write the failing test** `test_speedup_equivalence_salt3` and `test_speedup_equivalence_nugent`:
  - Run `MultiColourGenerator(source).generate_many(200, 'lensed', z_range, am, sd)` under `np.random.seed(1)` with a module flag `cmsne.lightcurve._VECTORISED = False` (the legacy path), then again with it `True`.
  - Assert equal lengths and per-key `np.testing.assert_allclose(..., rtol=1e-12, equal_nan=True)`.
  - Assert `np.random.get_state()[1]` is identical after both runs.
  - Mark both tests `@pytest.mark.slow`, using the local OpSim DB.
- [ ] **Vectorised flux.**
  - Call `model.bandflux(bands_array, times_array, zp=zp_array, zpsys='ab')` once per light curve, inside a try. On `ValueError`, fall back per band so an uncovered band yields NaN exactly as now.
  - Keep the per-visit loop for noise. It must call `np.random.normal` in the same order and only on the same visits as before (skipped when flux ≤ 0 or NaN).
  - The flag `_VECTORISED = True` is the default after the test passes.
- [ ] **Cached peak normalisation** (non-Ia only, `self.is_ia == False`):
  - Cache `model.source.peakmag('lsstr','ab')` (the rest-frame intrinsic peak at amplitude 1) per source name.
  - Set `amplitude = 10**(-0.4*(lensed_abs + distmod(z) - peak0))`, reproducing `set_source_peakabsmag`.
  - Assert in a unit test, `test_cached_peakabsmag_matches_sncosmo`, that the amplitude agrees with sncosmo's to `rtol=1e-10` for 5 (z, M) pairs.
- [ ] Run the tests, then profile and record attempts/hr.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["cmsne/lightcurve.py", "cmsne/multicolour.py", "tests/test_cmsne.py"], "verifyCommand": "conda run -n cmsne-env pytest tests/test_cmsne.py -k speedup_equivalence -v", "acceptanceCriteria": ["feature dicts equal to legacy path rtol 1e-12 for salt3 and nugent-sn2p, same RNG end state", "cached amplitude matches set_source_peakabsmag rtol 1e-10", ">=1.6x attempts/hr measured"], "modelTier": "standard"}
```

---

### Task 3: Detectability-set z range and IGM absorption

**Goal:** Sample z over the range in which an event can be detected in *any* LSST band, and attenuate every model with IGM transmission.

**Files:**
- Modify: `cmsne/supernovae.py` (add `detectable_redshift_range`)
- Create: `cmsne/igm.py` (`IGMAbsorption`)
- Modify: `cmsne/multicolour.py` (`generate_one`, `MultiColourGenerator.__init__`)
- Test: `tests/test_cmsne.py`

**Acceptance Criteria:**
- [ ] `detectable_redshift_range('nugent-sn2p')` returns about `(0, lssty_min/1000 - 1)`, capped at `z_cap`. salt3's upper limit uses lssty, not lsstr.
- [ ] `IGMAbsorption` implements Inoue+2014 (LAF + DLA, Lyman series and continuum).
  - T = 1 at rest λ > 1216 Å.
  - T < 0.01 at rest 800 Å for z ≥ 4.
  - Mean Lyα-forest transmission at rest 1100 Å, z = 3, is in [0.6, 0.8] (Faucher-Giguère+2008: τ_eff(3) ≈ 0.36).
- [ ] With `igm=True`, the model peak *absolute* magnitude in rest lsstr equals the requested value (the normalisation is intrinsic).
- [ ] At z = 3 with nugent-sn2p, the lsstu flux is less than the no-IGM flux, and the lssti flux is equal.
- [ ] An event at z above the r-coverage limit runs through `generate_one` without raising. Its u/g/r photometry is NaN.
- [ ] `f_z` (Ia and CC calculators) and `dtau_dmu_dz` are finite and ≥ 0 on a 200-point grid over each class's new range. If the Ia DTD grid ends below the new cap, the Ia range is capped at the grid maximum, and the test asserts that cap.
- [ ] With defaults (`z_range_mode='rband'`, `igm=False`), output is identical to HEAD (reuse the Task 2 equivalence harness).

**Verify:** `conda run -n cmsne-env pytest tests/test_cmsne.py -k "detectable_redshift or igm or rate_density_extended" -v` → PASS

**Steps:**
- [ ] **Tests first:**
  - `test_detectable_redshift_range_uses_reddest_band`
  - `test_igm_transmission_limits` (the three T assertions above)
  - `test_igm_does_not_touch_normalisation`
  - `test_igm_attenuates_blue_only`
  - `test_uncovered_bands_are_nan_not_error`
  - `test_rate_density_finite_on_extended_range`
- [ ] **Implement** `detectable_redshift_range(source, bands=('lsstu','lsstg','lsstr','lssti','lsstz','lssty'), z_cap=None) -> (float, float)`.
  - `z_max = max_b(b.minwave)/src.minwave - 1` (the band that survives longest).
  - `z_min = 0` unless the source misses every band at low z.
  - Apply `min(z_max, z_cap)`.
- [ ] **Implement `IGMAbsorption(sncosmo.PropagationEffect)`** in the observer frame, with parameter `z`.
  - `propagate(wave, flux)` multiplies by T(λ_obs; z).
  - The Inoue+2014 Table 2 coefficients go in the module as constants, with the citation.
- [ ] **Generator changes.**
  - `MultiColourGenerator(source, min_detections=5, igm=False)`.
  - When `igm`, `generate_one` adds the effect after `set_source_peakabsmag`: `model.add_effect(IGMAbsorption(), 'igm', 'obs')` and `model.set(igmz=z)`.
- [ ] **CLI.** `run_dual_schema.py` gets `--z-range-mode {rband,detectable}` (default `rband`), `--z-cap` (default `None`) and `--igm`. These are threaded into `run_class`, and the manifest records them.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["cmsne/supernovae.py", "cmsne/igm.py", "cmsne/multicolour.py", "scripts/run_dual_schema.py", "tests/test_cmsne.py"], "verifyCommand": "conda run -n cmsne-env pytest tests/test_cmsne.py -k \"detectable_redshift or igm or rate_density_extended\" -v", "acceptanceCriteria": ["detectable range uses reddest band", "Inoue14 IGM: T=1 redward of Lya, <0.01 at 800A z>=4, 0.6-0.8 at 1100A z=3", "normalisation intrinsic under IGM", "uncovered bands NaN not error", "f_z and dtau finite >=0 on new range", "defaults identical to HEAD"], "modelTier": "standard"}
```

---

### Task 4: Host-dust model

**Goal:** Apply a host-extinction draw to every core-collapse event (rest frame, CCM89), with the prior chosen in DECIDE-2.

**Files:**
- Create: `cmsne/dust.py` (`HOST_DUST_PRIORS`, `draw_host_ebv`, `add_host_dust`)
- Modify: `cmsne/multicolour.py` (`generate_one`, `__init__`)
- Test: `tests/test_cmsne.py`

**Acceptance Criteria:**
- [ ] DECIDE-2 has been asked and answered.
- [ ] `HOST_DUST_PRIORS[<name>]` holds the chosen paper's E(B−V) distribution and R_V, with a citation comment.
- [ ] A draw of 1e5 from `draw_host_ebv` matches the prior's mean to 1%.
- [ ] Ia events are never given host dust.
- [ ] The event dict records `host_ebv`.
- [ ] At E(B−V) = 0.1 and z = 0.5, the lsstg−lssti colour reddens by the CCM89 expectation to 1e-3 mag.
- [ ] With the default `host_dust=None`, output is identical to HEAD.

**Verify:** `conda run -n cmsne-env pytest tests/test_cmsne.py -k host_dust -v` → PASS

**Steps:**
- [ ] Ask DECIDE-2 (AskUserQuestion, with the options as written in the header). Read the chosen paper's dust section and copy the distribution form, parameters and R_V.
- [ ] Tests:
  - `test_host_dust_prior_mean`
  - `test_host_dust_not_applied_to_ia`
  - `test_host_dust_reddening_matches_ccm89`
  - `test_host_dust_default_off_identical`
- [ ] Implement `draw_host_ebv(prior: str, size=None) -> float | ndarray` using `np.random` (the generator's global RNG, like the existing draws).
- [ ] Implement `add_host_dust(model, ebv, r_v)`, which calls `model.add_effect(sncosmo.CCM89Dust(), 'host', 'rest')` and `model.set(hostebv=ebv, hostr_v=r_v)`.
- [ ] Generator: `MultiColourGenerator(..., host_dust=None)`. The draw happens *after* all existing draws, so the RNG stream for existing latents is unchanged when it is off.
- [ ] CLI: `--host-dust <prior name>`, recorded in the manifest.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["cmsne/dust.py", "cmsne/multicolour.py", "scripts/run_dual_schema.py", "tests/test_cmsne.py"], "verifyCommand": "conda run -n cmsne-env pytest tests/test_cmsne.py -k host_dust -v", "acceptanceCriteria": ["DECIDE-2 answered and prior cited in code", "prior mean reproduced to 1%", "no host dust on Ia", "CCM89 reddening to 1e-3 mag", "default off identical to HEAD"], "modelTier": "standard"}
```

---

### Task 5: V19 template library with per-event template draw

**Goal:** Let each class draw its SED per event from a V19 `-corr` template set, with the mapping and weights set by DECIDE-1 and DECIDE-3.

**Files:**
- Create: `cmsne/templates.py` (`TEMPLATE_SETS`, `TemplateLibrary`)
- Modify: `cmsne/multicolour.py` (`MultiColourGenerator` accepts a `TemplateLibrary`; `generate_one` takes `source` per event)
- Modify: `scripts/run_dual_schema.py` (`--template-set {nugent,v19}`)
- Test: `tests/test_cmsne.py`

**Acceptance Criteria:**
- [ ] DECIDE-1 and DECIDE-3 have been asked and answered.
- [ ] `TemplateLibrary('v19')` is built from sncosmo registry metadata (`from sncosmo.models import _SOURCES; _SOURCES.get_loaders_metadata()`), taking `-corr` by default, with a `raw` option that takes the non-corrected templates for the `v19_raw` preset. It reports these counts: II 23, IIb 12, Ib 12, Ic 7, Ic-BL 6, IIn 6.
- [ ] Mapping:
  - `sn1bc` → {IIb, Ib, Ic, Ic-BL}
  - `sn2p` → II (minus the fast-decliner subset if DECIDE-1 is A)
  - `sn2l` → per DECIDE-1
  - `sn2n` → V19 IIn (the comparison variant; the baseline IIn is Task 6)
  - Ia stays salt3 in every set.
- [ ] Draw probabilities follow DECIDE-3. Over 1e5 draws, subtype shares match the target within 3σ.
- [ ] Each event dict records `template`.
- [ ] Loading a V19 source that is not cached locally and cannot be downloaded raises `RuntimeError` naming the source and `SNCOSMO_DATA_DIR`. It never falls back silently.
- [ ] `--template-set nugent` (the default) is identical to HEAD.
- [ ] `detectable_redshift_range` for a multi-template class uses the bluest-covering template, so no template is truncated by the range of another.

**Verify:** `conda run -n cmsne-env pytest tests/test_cmsne.py -k template_library -v` → PASS

**Steps:**
- [ ] Ask DECIDE-1 and DECIDE-3. If DECIDE-1 is A, define the fast-decliner rule here:
  - Compute the rest-frame B decline over 0–50 d for each V19 SN II template, using the Faran+2014 II-L definition (decline of more than 0.5 mag in V over the first 50 days after peak). Record the cut, its citation and the resulting template list in `templates.py`.
- [ ] Tests:
  - `test_template_library_counts`
  - `test_template_library_mapping`
  - `test_template_draw_shares`
  - `test_template_missing_raises`
  - `test_template_set_nugent_identical`
- [ ] Implement `TemplateLibrary(name: str)` with `.sources(cls_short) -> list[str]`, `.probs(cls_short) -> ndarray` and `.draw(cls_short) -> str` (using `np.random.choice`, drawn after all existing latents).
- [ ] `generate_many` draws the template per attempt and passes it to `generate_one(..., source=...)`.
- [ ] Record in the module docstring that weights need no change: the template draw is identical under proposal and target.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["cmsne/templates.py", "cmsne/multicolour.py", "scripts/run_dual_schema.py", "tests/test_cmsne.py"], "verifyCommand": "conda run -n cmsne-env pytest tests/test_cmsne.py -k template_library -v", "acceptanceCriteria": ["DECIDE-1/3 answered", "V19 -corr counts II23 IIb12 Ib12 Ic7 IcBL6 IIn6", "mapping per class and draw shares within 3 sigma", "template recorded per event", "missing source raises RuntimeError", "nugent default identical to HEAD"], "modelTier": "frontier"}
```

---

### Task 6: IIn blackbody bracket (with and without UV suppression)

**Goal:** Provide the IIn baseline as a blackbody (`nugent-sn2n`, which is exactly a blackbody in the UV) and a UV-suppressed variant using the law from DECIDE-4. Together these bracket the user's paper.

**Files:**
- Create: `cmsne/uv_suppression.py` (`UVSuppressedSource`)
- Modify: `cmsne/templates.py` (sets `iin_bb`, `iin_bb_supp`)
- Test: `tests/test_cmsne.py`

**Acceptance Criteria:**
- [ ] DECIDE-4 has been asked and answered. The law's parameters are in code with a citation.
- [ ] `UVSuppressedSource(base, law, **params)` is an `sncosmo.Source` with the base's phase/wave grid. Its flux equals the base × S(λ_rest) with S ≤ 1, and S = 1 above the law's cutoff.
- [ ] The peak absolute mag in rest lsstr is unchanged by the suppression (lsstr lies redward of the cutoff), checked to 1e-6 mag.
- [ ] The ratio of suppressed to unsuppressed lensed_sn2n annual rates over a 2000-attempt local smoke run is in [0.4, 1.0]. This is a sanity check against the paper's 60–80%, not a gate.

**Verify:** `conda run -n cmsne-env pytest tests/test_cmsne.py -k uv_suppress -v` → PASS

**Steps:**
- [ ] Ask DECIDE-4.
- [ ] Tests: `test_uv_suppressed_source_flux_ratio`, `test_uv_suppression_preserves_r_normalisation`.
- [ ] Implement `UVSuppressedSource` by subclassing `sncosmo.Source`.
  - `_flux(phase, wave) = base._flux(phase, wave) * S(wave)`.
  - Expose `minwave`/`maxwave` from the base.
- [ ] Register the `sn2n` mappings `iin_bb` → `nugent-sn2n` and `iin_bb_supp` → `UVSuppressedSource('nugent-sn2n', ...)`. `--iin-model {v19,bb,bb_supp}`, with default `bb` under `--template-set v19`.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["cmsne/uv_suppression.py", "cmsne/templates.py", "tests/test_cmsne.py"], "verifyCommand": "conda run -n cmsne-env pytest tests/test_cmsne.py -k uv_suppress -v", "acceptanceCriteria": ["DECIDE-4 answered and cited", "flux = base*S with S<=1, S=1 redward of cutoff", "r-band normalisation unchanged to 1e-6 mag", "suppressed/unsuppressed rate ratio in [0.4,1.0] on smoke run"], "modelTier": "standard"}
```

---

### Task 7: Configuration presets and manifest

**Goal:** Name the configurations so runs are reproducible from a single flag.

**Files:**
- Modify: `scripts/run_dual_schema.py` (`--preset`)
- Test: `tests/test_cmsne.py`

**Acceptance Criteria:**
- [ ] The preset table is in the code, with these values:

  | Preset | template | z mode | igm | host dust | IIn |
  |---|---|---|---|---|---|
  | `legacy` | nugent | rband | off | off | — |
  | `nugent_ext` | nugent | detectable | on | DECIDE-2 | — |
  | `v19_base` | v19 | detectable | on | DECIDE-2 | `bb` |
  | `v19_base_supp` | v19 | detectable | on | DECIDE-2 | `bb_supp` |
  | `v19_iin` | v19 | detectable | on | DECIDE-2 | `v19` |
  | `v19_raw` | v19 raw (not `-corr`) | detectable | on | off | `bb` |

- [ ] Individual flags override the preset.
- [ ] The manifest records the resolved config, the git commit, the OpSim DB and the sncosmo version.
- [ ] `--preset legacy` is identical to HEAD.

**Verify:** `conda run -n cmsne-env pytest tests/test_cmsne.py -k preset -v` → PASS

**Steps:**
- [ ] Tests: `test_preset_resolution`, `test_preset_legacy_identical`.
- [ ] Implement `resolve_config(args) -> dict`.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["scripts/run_dual_schema.py", "tests/test_cmsne.py"], "verifyCommand": "conda run -n cmsne-env pytest tests/test_cmsne.py -k preset -v", "acceptanceCriteria": ["five presets with stated values", "flags override presets", "manifest records resolved config, commit, OpSim DB, sncosmo version", "legacy identical to HEAD"], "modelTier": "mechanical"}
```

---

### Task 8: mu^-α tilt of the pilot draw in `generate_with_boosting`

**Goal:** Draw pilot magnifications from p_tilt ∝ μ^-α on [2, 50] (production uses α = 1) with exact importance-weight correction.

**Files:**
- Modify: `cmsne/importance_sampling.py` (`generate_with_boosting`, new `sample_mu_tilted`, `mu_tilt_ratio`)
- Modify: `cmsne/multicolour.py:270` (`generate_many` accepts an injected mu sampler; the default is uniform)
- Modify: `scripts/run_dual_schema.py` (`--mu-tilt ALPHA`, default 0)
- Test: `tests/test_cmsne.py` (uses `_FakeGen`, around line 1172)

**Acceptance Criteria:**
- [ ] `sample_mu_tilted(u, alpha, lo=2, hi=50)`:
  - α = 1 gives μ = lo·(hi/lo)^u.
  - α ≠ 1 gives μ = (lo^(1−α) + u·(hi^(1−α) − lo^(1−α)))^(1/(1−α)).
  - α = 0 gives a uniform draw.
- [ ] `mu_tilt_ratio(mu, alpha)` = p_uniform/p_tilt. At α = 1 this is μ·ln(25)/48.
- [ ] Pilot event weights are multiplied by `mu_tilt_ratio`. The weights passed to `diagnose_sparse_cells` and `fit_boost_proposal` include it.
- [ ] The mixture pilot term is `f_pilot·p_tilt/p_uniform`. The boost draws and `p_boost_total` are unchanged. The uniform top-up branch (no flagged cells) is tilted and corrected exactly as the pilot is.
- [ ] α = 0 output is identical to HEAD.
- [ ] With `_FakeGen` and a known detection probability, the α = 1 weighted rate sum over 20 seeds agrees with the analytic value within 3 standard errors.
- [ ] Its variance for a low-μ-selected subset is lower than α = 0's.

**Verify:** `conda run -n cmsne-env pytest tests/test_cmsne.py -k mu_tilt -v` → PASS

**Steps:**
- [ ] Tests:
  - `test_mu_tilt_sampler_inverse_cdf` (KS against the analytic CDF, n = 1e5)
  - `test_mu_tilt_ratio_alpha1`
  - `test_mu_tilt_alpha0_identical`
  - `test_mu_tilt_unbiased_fakegen`
  - `test_mu_tilt_boost_density_unchanged`
- [ ] Implement as specified. Use a single `u = np.random.uniform()` per pilot draw, so α = 0 consumes the RNG exactly as `np.random.uniform(*magnification_range)` does: `lo + u·(hi−lo)` reproduces it bit-for-bit. Verify this in `test_mu_tilt_alpha0_identical`.
- [ ] Record `mu_tilt_alpha` in `boost_info` and the manifest.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["cmsne/importance_sampling.py", "cmsne/multicolour.py", "scripts/run_dual_schema.py", "tests/test_cmsne.py"], "verifyCommand": "conda run -n cmsne-env pytest tests/test_cmsne.py -k mu_tilt -v", "acceptanceCriteria": ["inverse-CDF sampler correct (KS)", "ratio = mu ln25/48 at alpha=1", "pilot weights and diagnose/fit weights corrected; boost density unchanged", "alpha=0 identical to HEAD", "alpha=1 unbiased on _FakeGen within 3 SE"], "modelTier": "frontier"}
```

---

### Task 9: Full test suite and local smoke run of every preset

**Goal:** Confirm the integrated generator runs every preset end to end before spending cluster hours.

**Files:**
- Create: `scripts/smoke_presets.py`

**Acceptance Criteria:**
- [ ] `conda run -n cmsne-env pytest tests/ -q` is all green, including slow tests. Paste the output.
- [ ] For each preset and class, 2000 local attempts complete without exceptions and give a nonzero detected count (except possibly sn2l).
- [ ] Under `detectable` mode, the max detected z per lensed class lies below 0.9·z_cap. If a class reaches the cap, raise `z_cap` or note it.
- [ ] The smoke summary JSON is in `docs/figures/population_model/smoke/`.

**Verify:** `conda run -n cmsne-env python scripts/smoke_presets.py --n 2000 --out docs/figures/population_model/smoke/` → writes `smoke_summary.json` with 5 presets × 10 classes.

**Steps:**
- [ ] Write the script, run it, and inspect the results.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["scripts/smoke_presets.py"], "verifyCommand": "conda run -n cmsne-env pytest tests/ -q && conda run -n cmsne-env python scripts/smoke_presets.py --n 2000 --out docs/figures/population_model/smoke/", "acceptanceCriteria": ["full suite green incl slow", "5 presets x 10 classes run, nonzero detections", "max detected z < 0.9 z_cap", "smoke JSON committed"], "modelTier": "mechanical"}
```

---

### Task 10: Template-sensitivity run on BlueBEAR (1x N, all presets)

**Goal:** Measure how annual rates, z distributions and classifier TPR/purity move across presets, at brute15-scale N per class. This settles the baseline before production. It includes reconciling lensed_sn2n's 271.6/yr against the paper's ~70/yr.

**Files:**
- Create: `scripts/run_sensitivity_bluebear.sh` (array over preset × class)
- Create: `scripts/compare_presets.py`
- Output: `docs/figures/population_model/sensitivity/`

**Acceptance Criteria:**
- [ ] Before submitting, the V19 sncosmo data is present in the cluster's `SNCOSMO_DATA_DIR`, synced from the local cache by rsync, not downloaded via Python on the login node. A 1-attempt sbatch probe loads every V19 `-corr` source.
- [ ] All 5 presets × 10 classes complete. Each manifest records the OpSim DB, the same one as the esstarget run (from Task 1).
- [ ] `legacy` reproduces brute15's annual rates within MC error (a consistency check of the new code on the cluster).
- [ ] `compare_presets.py` reports, per preset:
  - the annual detection rate per class, with the bootstrap interval
  - weighted z quantiles
  - the top-10% z-edge share
  - TPR at 10/1/0.1% FPR and purity per target, through `rank_candidates.py`, at 240G
- [ ] lensed_sn2n rates under `v19_base` (bb) and `v19_base_supp` are tabulated next to the paper's ~70/yr, with a written explanation of the remaining difference (μ range, rate normalisation, cadence, detection rule).

**Verify:** `ls docs/figures/population_model/sensitivity/*.json | wc -l` is at least 5, and `compare_presets.py` prints a table with all presets.

**Steps:**
- [ ] Sync the V19 data and run the probe job.
- [ ] Submit the array (size `--time` from the measured Task 2 attempts/hr × N per class × 1.5; recall `scontrol` cannot extend it).
- [ ] Rank each preset, at 240G, 6 targets each.
- [ ] Compare, then write the comparison and the reconciliation notes.
- [ ] **Checkpoint with the user:** present the table and confirm the production preset (expected: `v19_base`) before Task 11.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["scripts/run_sensitivity_bluebear.sh", "scripts/compare_presets.py"], "verifyCommand": "ls docs/figures/population_model/sensitivity/*.json | wc -l", "acceptanceCriteria": ["V19 data synced and probe loads all -corr sources", "5 presets x 10 classes complete with OpSim DB in manifest", "legacy matches brute15 rates within MC error", "comparison table of rates, z quantiles, edge share, TPR/purity per preset", "sn2n rate reconciled against paper ~70/yr in writing", "user confirms production preset"], "modelTier": "standard"}
```

---

### Task 11: Production run — chosen preset + mu^-1 + speed-ups, then ranking

**Goal:** Generate the production dataset with the ESS-targeted per-class budgets, re-derived for the new preset, and rank all six targets.

**Files:**
- Modify: `scripts/run_dual_schema_bluebear.sh` (explicit `CMSNE_OPSIM_DB`, `--preset`, `--mu-tilt 1`)
- Output: `results/<preset>_mutilt_<jobid>/` (BlueBEAR); `docs/figures/purity_investigation/<preset>_mutilt/`

**Acceptance Criteria:**
- [ ] Per-class budgets are recomputed as `max(1, 13/worst_ESS)` from Task 10's ranking of the chosen preset, with the mu^-1 gain from the spike applied only to lensed_sn2n and lensed_sn2l. The budget table uses the verified `CLASSES` index mapping.
- [ ] Classes projected above about 30 h are chunked. Chunks are merged by dividing each chunk's weights by k, and the merge is tested on two small local chunks against one run of the combined size: the weighted rate sum agrees within MC error.
- [ ] Ranking for all six targets completes at 240G.
- [ ] At the 0.1% budget, ESS is reported per target and epoch. Points still below 10 are marked unresolved; nothing is rescued by renormalising.

**Verify:** On BlueBEAR, `sacct -j <jobid> --format=JobID,State,Elapsed` shows all COMPLETED, and `docs/figures/purity_investigation/<preset>_mutilt/` has the 6 target JSONs.

**Steps:**
- [ ] Compute and record the budget table.
- [ ] Submit the generation array and watch it with short local-side ssh polls, not a long-lived watcher.
- [ ] Merge chunks, then submit ranking.
- [ ] Copy the figures and JSONs back.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["scripts/run_dual_schema_bluebear.sh"], "verifyCommand": "ssh bluebear sacct -j <jobid> --format=JobID,State,Elapsed", "acceptanceCriteria": ["budgets recomputed from Task 10 with verified class mapping", "chunk merge tested", "6 targets ranked at 240G", "0.1% ESS reported, <10 marked unresolved"], "modelTier": "standard"}
```

---

### Task 12: Write-up

**Goal:** Record the population-model change, the sensitivity results and the new production numbers in `docs/session_writeup.md`.

**Files:**
- Modify: `docs/session_writeup.md` (new Finding "Population model: templates, z frontier, dust, IGM"; update the Executive Summary and Finding 7)

**Acceptance Criteria:**
- [ ] The new Finding covers:
  - the r-band z-truncation evidence (Task 1 numbers)
  - the literature consensus, with links
  - the preset table
  - the sensitivity table (Task 10)
  - the sn2n reconciliation
  - the stated limitations: no lens dust (if DECIDE-5 is A), UV below about 1600 Å unconstrained, V19 biased toward bright CC SNe
- [ ] Finding 7 / Exec point 9 numbers are replaced by the Task 11 production numbers, with the old numbers kept as the `legacy` row.
- [ ] Every number in the text traces to a committed JSON in `docs/figures/`.

**Verify:** `grep -n "Population model" docs/session_writeup.md` finds the new Finding. Every figure path cited in it exists (`ls`).

**Steps:**
- [ ] Write the Finding, then update the summary.
- [ ] Commit, with the user's OK.

```json:metadata
{"files": ["docs/session_writeup.md"], "verifyCommand": "grep -n \"Population model\" docs/session_writeup.md", "acceptanceCriteria": ["new Finding with truncation evidence, literature, presets, sensitivity, sn2n reconciliation, limitations", "Finding 7/Exec 9 updated with legacy row kept", "every number traces to a committed JSON"], "modelTier": "standard"}
```

---

## Dependencies

| Task | Depends on |
|---|---|
| 1 | — |
| 2 | — |
| 3 | 2 (reuses the equivalence harness) |
| 4 | 3 |
| 5 | 3 |
| 6 | 5 |
| 7 | 4, 5, 6 |
| 8 | 2 |
| 9 | 7, 8 |
| 10 | 1, 9 |
| 11 | 10 |
| 12 | 11 |

Tasks 1, 2 and 8 can start immediately and in parallel. Task 1 runs on the cluster while the code work proceeds.
