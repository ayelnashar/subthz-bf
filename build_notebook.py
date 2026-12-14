"""Build SubTHz_Crossover_SelfContained_v11.ipynb: library cells inlined from the
package (relative imports removed) followed by one cell per figure/table.
Every number quoted in the paper is stored in R and written to results.json."""
import json, re

MODS = ["physics", "itu", "channel", "precoders", "distortion", "hardware", "arrays",
        "evaluate", "availability", "studies"]


def inline(name):
    lines = open(f"subthz_bf/{name}.py").read().splitlines()
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"\s*from \.\S* import", ln):
            payload = ln.split("#")[0]
            while payload.count("(") > payload.count(")"):
                i += 1; payload += lines[i]
            i += 1; continue
        out.append(ln); i += 1
    return "\n".join(out)


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)}

cells = [md("""# Sub-THz Transmit Beamforming Crossover: Self-Contained Simulator (v11)
Companion notebook of the manuscript. Runs in Google Colab or locally with numpy, scipy and matplotlib only (**Runtime → Run all**, about 3.3 hours on a two-core machine, including the clustered-channel check; set `FAST = True` for a 15-minute check).
Every figure and table of the paper is produced here; the numbers quoted in the text, the configuration, seeds and per-draw thresholds are written to `results.json`.

All models are first-order and not measurement-validated. Hardware constants are anchored where a source is named (DAC power: ETSI GR THz 004; 300 GHz PA: Nakasha et al.) and are otherwise explicit assumptions, swept in the sensitivity study."""),
         code("""import numpy as np, matplotlib.pyplot as plt, json, os, time, platform, scipy, matplotlib
from scipy.integrate import quad
os.makedirs('figs', exist_ok=True)
plt.rcParams.update({'figure.dpi': 100, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
                     'font.size': 8, 'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 6.5, 'lines.linewidth': 1.0, 'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
                     'hatch.linewidth': 0.4, 'patch.linewidth': 0.4})
W_COL = 3.5   # one IEEE column [in]; figures are drawn at print size, two-panel figures stacked
R = {}
COL = {'analog': '#2E75B6', 'subarray': '#ED7D31', 'hybrid': '#7030A0', 'digital': '#C00000'}
MK = {'analog': 'o', 'subarray': 's', 'hybrid': '^', 'digital': 'D'}   # distinct markers for print
MKR = {4: 'o', 8: 's', 16: '^'}
MS = dict(markersize=3.5, markerfacecolor='white', markeredgewidth=0.9)
MK_OFF = {'analog': 0, 'subarray': 2, 'hybrid': 4, 'digital': 6}   # staggered so overlapping curves stay distinguishable
T0_RUN = time.time()
# FAST = True gives a quick check (~10 min) with fewer channel draws; the paper uses FAST = False.
FAST = False
D_NB, D_BAND, D_WB = (10, 8, 5) if FAST else (50, 30, 20)""")]
for m in MODS:
    cells += [md(f"## Library · `{m}.py`"), code(inline(m))]

STUDY = []
STUDY.append(("Validation anchors", """
assert abs(fspl_scalar(300e9, 100) - 121.99) < 0.05
H = channel_tensor(pop_arrays(user_population(8, seed=1)), 8, 256, [300e9], 300e9)[0]
for a in make_architectures(256, 300e9, n_rf=8).values():
    F, B, s = a.precode(H); m = np.abs(F[np.abs(F) > 0])
    assert np.allclose(m, m[0]), 'RF network must be constant modulus'
lam, tau = 0.1, 1.0
assert abs(search_outage(0.256) - lam/(1+lam*tau)*tau*(1-np.exp(-0.256/tau))) < 1e-15
# spherical-wave channel tends to the plane-wave model in the far field
pa1 = pop_arrays(user_population(4, seed=3))
Hp = channel_tensor(pa1, 4, 64, [300e9], 300e9)[0]; Hs_ = channel_tensor(pa1, 4, 64, [300e9], 300e9, range_m=1e6)[0]
assert np.max(np.abs(Hp - Hs_)) < 1e-3
# exact fixed-service blockage duty for one served user equals the renewal search outage
assert abs((1 - search_outage(0.032)) - (1 - 0.1/1.1*(1-np.exp(-0.032)))) < 1e-15
# spatial PA-distortion model against a waveform Monte Carlo (received distortion ratios, dB)
R['pa_validation'] = pa_validation()
for k, v in R['pa_validation'].items():
    assert abs(v['model_db']) < 0.5, (k, v)
    print(f"  PA distortion {k:13s}: waveform / spatial model {v['model_db']:+.2f} dB, waveform / diagonal {v['diagonal_db']:+.2f} dB")
R['pam'] = {f: dict(a=band_impairments(f*1e9, 10e9)['pam']['a']) for f in (28, 140, 300)}
R['squint_eq3_db'] = squint_scalar_db()
R['gas_db_km'] = {f: gamma_gas_db_per_km(f) for f in (28, 140, 300)}
print('anchors pass; eq.(3) example', round(R['squint_eq3_db'], 2), 'dB; gas', {k: round(v, 3) for k, v in R['gas_db_km'].items()})
"""))
STUDY.append(("Table II and Fig 5 · Impairment budget per band", """
rows = {}
for fc, bw in [(28e9, 0.8e9), (140e9, 5e9), (300e9, 10e9), (300e9, 20e9)]:
    imp = band_impairments(fc, bw); b = band(fc)
    rows[f'{fc/1e9:.0f}/{bw/1e9:g}'] = dict(pa=10*np.log10(imp['k_pa2']), iq=10*np.log10(imp['k_iq2']), pn=10*np.log10(imp['k_pn2']),
        q=10*np.log10(imp['k_q2']), bits=imp['bits'], obo=imp['obo_db'], evm=imp['evm_db'],
        pae_bo=b['pae_peak']*10**(-imp['obo_db']/20), l50k=pn_l50k_dbc(fc))
R['impairments'] = rows
R['iq_uncal_irr_db'] = iq_irr_db(1.0, 4.0)
fig, ax = plt.subplots(figsize=(W_COL, 3.0))
labels = list(rows); x = np.arange(len(labels)); w = 0.2; FLOOR = -60
HATCH = ['', '//', '..', 'xx']
for i, (k, nm) in enumerate([('pa', 'PA (per element, correlated)'), ('iq', 'IQ (per chain)'), ('pn', 'phase noise (common LO)'), ('q', 'DAC quantization (per chain)')]):
    ax.bar(x + (i - 1.5) * w, [rows[l][k] - FLOOR for l in labels], w, bottom=FLOOR, label=nm, hatch=HATCH[i], edgecolor='k', linewidth=.4)
for j, l in enumerate(labels):
    top = max(rows[l][k] for k in ('pa', 'iq', 'pn', 'q'))
    ax.text(j, top + 1.5, f"{rows[l]['bits']} bits\\nEVM {rows[l]['evm']:.1f} dB", ha='center', fontsize=6)
ax.set_xticks(x); ax.set_xticklabels([f"{l.split('/')[0]} GHz\\n{l.split('/')[1]} GHz" for l in labels]); ax.set_ylabel('distortion relative to signal [dB]')
ax.set_ylim(FLOOR, -5); ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False); ax.grid(alpha=.3, axis='y')
plt.tight_layout(); plt.savefig('figs/fig05_impairments.png'); plt.show()
for l, v in rows.items(): print(l, {k: round(float(x), 2) for k, x in v.items()})
"""))
STUDY.append(("Fig 1 · Sum spectral efficiency vs users", """
Kg = np.arange(1, 65)
raw1 = raw_ensemble(300e9, 10e9, 8, Kg, draws=D_WB, kinds=('analog', 'subarray', 'hybrid', 'digital'))
fig, ax = plt.subplots(figsize=(W_COL, 2.6))
for k in raw1['se']:
    ax.plot(Kg, raw1['se'][k].mean(0), color=COL[k], marker=MK[k], markevery=(MK_OFF[k], 7), label=k, **MS)
ax.set_xlabel('offered users K'); ax.set_ylabel('achievable sum SE [bit/s/Hz]'); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('figs/fig01_se.png'); plt.show()
R['fig1_se_at_64'] = {k: float(v.mean(0)[-1]) for k, v in raw1['se'].items()}
R['fig1_streams_at_64'] = {k: float(v.mean(0)[-1]) for k, v in raw1['S'].items()}
R['fig1_se_per_stream_digital_64'] = float(raw1['se']['digital'].mean(0)[-1] / raw1['S']['digital'].mean(0)[-1])
R['fig1_se_per_stream_hybrid_64'] = float(raw1['se']['hybrid'].mean(0)[-1] / raw1['S']['hybrid'].mean(0)[-1])
R['fig1_se_per_stream_analog'] = float(raw1['se']['analog'].mean())
print(R['fig1_se_at_64'], R['fig1_streams_at_64'], R['fig1_se_per_stream_digital_64'], R['fig1_se_per_stream_hybrid_64'])
"""))
STUDY.append(("Figs 2, 3, 8 and Table III · Crossover ensembles", """
DRAWS = D_NB
raws = {}
for nrf in (4, 8, 16):
    raws[nrf] = raw_ensemble(300e9, 10e9, nrf, np.arange(2, 129), draws=DRAWS, kinds=('analog', 'subarray', 'hybrid', 'digital'))
R['kstar_fc'] = {}; R['kstar_sub'] = {}
for nrf, raw in raws.items():
    s = kstar_from_raw(raw); t = kstar_from_raw(raw, vs='subarray')
    pick = lambda z: dict(k=z['kstar'], ci=z['ci'], per_draw=z['per_draw'], draw_median=z['draw_median'], draw_q10=z['draw_q10'],
                          draw_q90=z['draw_q90'], draw_censored=z['draw_censored'], win_at_kstar=z['win_at_kstar'], win_prob=z['win_prob'])
    R['kstar_fc'][nrf] = pick(s); R['kstar_sub'][nrf] = pick(t)
    print(nrf, 'vs FC', s['kstar'], s['ci'], '| vs subarray', t['kstar'], t['ci'])
# baselines on the same draws: all-user digital ZF (and SUS-to-N_RF hybrids), and the diagonal PA-distortion approximation
R['kstar_baseline'] = {}
for nrf in (4, 8):
    rb = raw_ensemble(300e9, 10e9, nrf, np.arange(2, 129), draws=DRAWS, kinds=('subarray', 'hybrid', 'digital'), sched='all')
    for field in ('se', 'S', 'drive'):
        for kind in ('hybrid', 'subarray'):
            rb[field][kind] = raws[nrf][field][kind]
    R['kstar_baseline'][f'all-users-{nrf}'] = dict(fc=kstar_from_raw(rb, n_boot=1000)['kstar'], sub=kstar_from_raw(rb, vs='subarray', n_boot=1000)['kstar'],
                                                   streams_K128=float(rb['S']['digital'][:, -1].mean()))
rd = raw_ensemble(300e9, 10e9, 4, np.arange(2, 129), draws=DRAWS, kinds=('analog', 'subarray', 'hybrid', 'digital'), spatial=False)
R['kstar_baseline']['diagonal-PA-4'] = dict(fc=kstar_from_raw(rd, n_boot=1000)['kstar'], sub=kstar_from_raw(rd, vs='subarray', n_boot=1000)['kstar'],
                                            se_analog=float(rd['se']['analog'].mean()), se_hybrid_K32=float(rd['se']['hybrid'][:, 30].mean()))
R['se_spatial'] = dict(se_analog=float(raws[4]['se']['analog'].mean()), se_hybrid_K32=float(raws[4]['se']['hybrid'][:, 30].mean()))
R['digital_streams_K128'] = float(raws[4]['S']['digital'][:, -1].mean())
print('baselines', R['kstar_baseline'], R['se_spatial'], R['digital_streams_K128'])
# phase-shifter power surface (re-priced, schedules fixed at the nominal constants)
R['ps_surface'] = {nrf: [(p, z['kstar'], z['ci']) for p, z in rows_] for nrf, rows_ in ps_surface(raws).items()}
print('PS surface', R['ps_surface'])
# FC-only driver budget: extra DC power [W] for splitting, routing and combining losses at fixed radiated power,
# charged through the FC network's 256 N_RF phase-shifter terms (the subarray and digital arrays are unchanged)
R['fc_driver'] = {}
for nrf in (4, 8):
    R['fc_driver'][nrf] = {}
    for watts in (0, 5, 10, 20):
        z = kstar_from_raw(raws[nrf], consts=dict(P_PS=P_PS + watts / (256 * nrf)), n_boot=1000)
        R['fc_driver'][nrf][watts] = dict(k=z['kstar'], ci=z['ci'])
print('FC driver budget', R['fc_driver'])
raw = raws[4]; Kg = raw['K']
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W_COL, 5.0))
for k in ('analog', 'subarray', 'hybrid', 'digital'):
    om, pw, cr = omega_from_raw(raw, k)
    a1.plot(Kg, raw['bw'] * raw['se'][k].mean(0) / 1e9, color=COL[k], marker=MK[k], markevery=(MK_OFF[k], 12), label=k, **MS)
    m = om.mean(0); lo, hi = np.percentile(om, [2.5, 97.5], axis=0)
    a2.plot(Kg, m, color=COL[k], marker=MK[k], markevery=(MK_OFF[k], 12), label=k, **MS); a2.fill_between(Kg, lo, hi, color=COL[k], alpha=.15)
ks = R['kstar_fc'][4]
if np.isfinite(ks['k']):
    a2.axvline(ks['k'], color='gray', ls=':'); a2.text(ks['k'], a2.get_ylim()[1]*.92, f" K* = {ks['k']:.0f} [{ks['ci'][0]:.0f}, {ks['ci'][1]:.0f}]", fontsize=7)
a1.set_ylabel('achievable sum rate [Gbit/s]'); a2.set_ylabel('rate per watt per relative cost unit')
for a, t in ((a1, '(a)'), (a2, '(b)')): a.set_xlabel('offered users K\\n' + t); a.grid(alpha=.3)
a1.legend(); a2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
plt.tight_layout(); plt.savefig('figs/fig02_crossover.png'); plt.show()
kfmt = lambda k: f'= {k:.0f}' if np.isfinite(k) else '> 128'
fig, ax = plt.subplots(figsize=(W_COL, 3.0))
for nrf, c in zip((4, 8, 16), ('#2E75B6', '#7030A0', '#C00000')):
    raw = raws[nrf]; h, _, _ = omega_from_raw(raw, 'hybrid'); d, _, _ = omega_from_raw(raw, 'digital'); sb, _, _ = omega_from_raw(raw, 'subarray')
    ax.plot(raw['K'], d.mean(0)/h.mean(0), color=c, label=f"N_RF = {nrf}: vs FC hybrid (K* {kfmt(R['kstar_fc'][nrf]['k'])})", lw=1.4, marker=MKR[nrf], markevery=0.09, **MS)
    ax.plot(raw['K'], d.mean(0)/sb.mean(0), color=c, ls='--', label=f"N_RF = {nrf}: vs subarray (K* {kfmt(R['kstar_sub'][nrf]['k'])})", marker=MKR[nrf], markevery=(0.045, 0.09), **MS)
ax.axhline(1, color='k', lw=.8); ax.set_xscale('log', base=2); ax.set_xlabel('offered users K'); ax.set_ylabel('digital / hybrid ratio of the metric')
ax.legend(fontsize=5.5); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig('figs/fig03_ratio.png'); plt.show()
cr = {}
for vs in ('hybrid', 'subarray'):
    cr[vs] = [(r, s['kstar'], s['ci']) for r, s in [(r, kstar_from_raw(raws[4], cost=dict(chain=r), vs=vs, n_boot=1000)) for r in (0.625, 1.25, 2.5, 5.0, 10.0)]]
R['cost_ratio'] = cr
fig, ax = plt.subplots(figsize=(W_COL, 2.6))
for vs, ls in (('hybrid', '-'), ('subarray', '--')):
    r, k, ci = zip(*cr[vs]); k = np.array(k, float); fin = np.isfinite(k)
    ln, = ax.plot(np.array(r)[fin], k[fin], ('o' if vs == 'hybrid' else 's') + ls, **MS, label=f'vs {"FC hybrid" if vs=="hybrid" else "subarray"}')
    lo = np.array([c[0] for c in ci], float); hi = np.minimum(np.array([c[1] for c in ci], float), 128)
    ax.fill_between(np.array(r)[fin], lo[fin], hi[fin], color=ln.get_color(), alpha=.15)
    for rr in np.array(r)[~fin]:
        ax.scatter(rr, 128, marker='^', facecolors='none', edgecolors=ln.get_color())
        ax.annotate('>128', (rr, 128), xytext=(0, 4), textcoords='offset points',
                    color=ln.get_color(), ha='center', fontsize=6)
ax.set_ylim(0, 141)
ax.set_xscale('log', base=2); ax.set_xlabel('RF-chain cost / PA cost'); ax.set_ylabel('K* (users)'); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig('figs/fig12_costratio.png'); plt.show()
print(cr)
"""))
STUDY.append(("Fig 4 · K* by band: equal SNR and link budget", """
R['band'] = {}
for mode, bwmode in (('fixed', 'rep'), ('fixed', '2G'), ('link', 'rep')):
    for fc, bw in BANDS_REP:
        B = bw if bwmode == 'rep' else 2e9
        raw = raw_ensemble(fc, B, 4, np.arange(2, 129), draws=D_BAND, mode=mode)
        s = kstar_from_raw(raw, n_boot=1000)
        R['band'][f'{mode}-{bwmode}-{fc/1e9:.0f}'] = dict(k=s['kstar'], ci=s['ci'], bw=B, draw_median=s['draw_median'],
                                                          draw_censored=s['draw_censored'], win_at_kstar=s['win_at_kstar'])
        if mode == 'link':
            rb = raw_ensemble(fc, B, 4, np.arange(2, 129), draws=D_BAND, mode=mode, sched='all')
            for field in ('se', 'S', 'drive'):
                rb[field]['hybrid'] = raw[field]['hybrid']
            R['band'][f'link-all-{fc/1e9:.0f}'] = dict(k=kstar_from_raw(rb, n_boot=500)['kstar'])
            R['band'][f'link-snr-{fc/1e9:.0f}'] = -10*np.log10(noise_var(fc, B, 256, 'link'))
        print(mode, bwmode, fc/1e9, B/1e9, s['kstar'], s['ci'])
# PA-output sensitivity of the 300 GHz link-budget experiment: same back-off, saturated output limited to 9.2 dBm
obo300 = band_impairments(300e9, 10e9)['obo_db']; p_lim = 9.2 - obo300
rl = raw_ensemble(300e9, 10e9, 4, np.arange(2, 129), draws=D_BAND, mode='link', consts=dict(P_OUT_DBM=p_lim))
hl, _, _ = omega_from_raw(rl, 'hybrid', consts=dict(P_OUT_DBM=p_lim)); dl, _, _ = omega_from_raw(rl, 'digital', consts=dict(P_OUT_DBM=p_lim))
sl = kstar_summary(hl, dl, rl['K'], n_boot=1000)
R['band']['link-psat92-300'] = dict(k=sl['kstar'], ci=sl['ci'], p_out_dbm=p_lim, psat_nominal_dbm=P_OUT_DBM + obo300, obo_db=obo300,
                                    snr_db=-10*np.log10(noise_var(300e9, 10e9, 256, 'link', p_out_dbm=p_lim)), ratio_K128=float(dl[:, -1].mean() / hl[:, -1].mean()))
print('300 GHz link, Psat 9.2 dBm', R['band']['link-psat92-300'])
# bandwidth decomposition at 300 GHz, equal SNR: (power-model bandwidth, impairment bandwidth)
R['band_split_300'] = {}
for bp, bi in ((2e9, 2e9), (10e9, 2e9), (2e9, 10e9), (10e9, 10e9)):
    rs = raw_ensemble(300e9, bp, 4, np.arange(2, 129), draws=D_BAND, imp=band_impairments(300e9, bi))
    R['band_split_300'][f'{bp/1e9:.0f}/{bi/1e9:.0f}'] = kstar_from_raw(rs, n_boot=500)['kstar']
print('300 GHz bandwidth split', R['band_split_300'])
fig, ax = plt.subplots(figsize=(W_COL, 2.9))
x = np.arange(3); w = .27; KMAX = 128
finite_tops = [min(e['ci'][1], KMAX) for kk, e in R['band'].items() if isinstance(e, dict) and kk.split('-')[1] in ('rep', '2G') and np.isfinite(e['k'])]
YTOP = 1.15 * max(finite_tops) + 4
for i, (key, lab) in enumerate((('fixed-2G', 'equal SNR, common 2 GHz'), ('fixed-rep', 'equal SNR, band bandwidth'), ('link-rep', 'link budget at 100 m, band bandwidth'))):
    v = [R['band'][f'{key}-{f}'] for f in (28, 140, 300)]
    fin = [np.isfinite(e['k']) for e in v]
    k = [e['k'] if f else YTOP - 2 for e, f in zip(v, fin)]
    err = [[(e['k']-e['ci'][0]) if f else 0 for e, f in zip(v, fin)], [(min(e['ci'][1], KMAX)-e['k']) if f else 0 for e, f in zip(v, fin)]]
    bars = ax.bar(x + (i-1)*w, k, w, yerr=err, capsize=2, error_kw=dict(elinewidth=.6), label=lab, color=f'C{i}', hatch=['', '..', 'xx'][i], edgecolor='k', linewidth=.4)
    for j, (kk, f) in enumerate(zip(k, fin)):
        if not f: bars[j].set_hatch('//'); bars[j].set_alpha(.45)
        ax.text(x[j]+(i-1)*w, (min(v[j]['ci'][1], KMAX) if f else kk) + 0.5, f'{kk:.0f}' if f else '>128', ha='center', va='bottom', fontsize=5.5)
ax.set_xticks(x); ax.set_xticklabels(['28 GHz\\n(0.8 GHz)', '140 GHz\\n(5 GHz)', '300 GHz\\n(10 GHz)']); ax.set_ylabel('K* vs FC hybrid (N_RF = 4)'); ax.set_ylim(0, YTOP)
ax.legend(loc='upper left'); ax.grid(alpha=.3, axis='y'); plt.tight_layout(); plt.savefig('figs/fig04_bands.png'); plt.show()
"""))
STUDY.append(("Fig 7 · Sensitivity of K*", """
base, tor = tornado(raws[4])
R['tornado'] = dict(base=base['kstar'], rows={k: (lo['kstar'], hi['kstar']) for k, (lo, hi) in tor.items()})
names = sorted(tor, key=lambda k: abs(tor[k][1]['kstar'] - tor[k][0]['kstar']))
fig, ax = plt.subplots(figsize=(W_COL, 2.9))
for i, nm in enumerate(names):
    lo, hi = tor[nm][0]['kstar'], tor[nm][1]['kstar']
    a, b = min(lo, hi), max(lo, hi)
    ax.barh(i, b - a if b > a else 0.4, left=a if b > a else a - 0.2, color='#7030A0', alpha=.65)
    left, right = sorted(((lo, 'x0.5'), (hi, 'x2')), key=lambda point: point[0])
    ax.text(a, i, f'{left[0]:.0f} ({left[1]}) ', va='center', ha='right', fontsize=6)
    ax.text(b, i, f' {right[0]:.0f} ({right[1]})', va='center', fontsize=6)
ax.axvline(base['kstar'], color='k', ls='--')
ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.set_xlabel(f"K* under x0.5 / x2 of one constant (dashed: base K* = {base['kstar']:.0f})")
lo_all = min(min(v) for v in R['tornado']['rows'].values()); hi_all = max(max(v) for v in R['tornado']['rows'].values())
ax.set_xlim(lo_all - 9, hi_all + 9)
plt.tight_layout(); plt.savefig('figs/fig09_tornado.png'); plt.show(); print(R['tornado'])
"""))
STUDY.append(("Fig 6 · Four architectures", """
raw8 = raws[8]; Kg = raw8['K']
fig, ax = plt.subplots(figsize=(W_COL, 2.6)); R['fig8'] = {}
for k in ('analog', 'subarray', 'hybrid', 'digital'):
    om, pw, cr = omega_from_raw(raw8, k); ax.plot(Kg, om.mean(0), color=COL[k], marker=MK[k], markevery=0.08, label=k, **MS)
    R['fig8'][k] = dict(omega_K8=float(om.mean(0)[list(Kg).index(8)]), power_K8=float(pw.mean(0)[list(Kg).index(8)]), cost=float(cr))
ax.set_xlabel('offered users K'); ax.set_ylabel('rate per watt per relative cost unit'); ax.set_xscale('log', base=2); ax.grid(alpha=.3); ax.legend()
ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
plt.tight_layout(); plt.savefig('figs/fig08_four.png'); plt.show(); print(R['fig8'])
imp = band_impairments(300e9, 10e9); j8 = list(Kg).index(8)
R['power_breakdown_K8'] = {k: {kk: float(v) for kk, v in power_breakdown(a, 10e9, float(raw8['S'][k][:, j8].mean()), imp,
                                                                         drive=float(raw8['drive'][k][:, j8].mean())).items()}
                           for k, a in make_architectures(256, 300e9, n_rf=8).items()}
R['streams_K8'] = {k: float(raw8['S'][k][:, j8].mean()) for k in raw8['S']}
print(R['power_breakdown_K8'])
"""))
STUDY.append(("Fig 9 · Energy per bit vs load", """
ev = energy_vs_load(loads=tuple(np.arange(1, 33)/32), draws=D_BAND)
ev['offered_K'] = list(range(1, 33))
ev['first_digital_below_subarray_K'] = next((k for k, d, s in zip(
    ev['offered_K'], ev['eb']['digital'], ev['eb']['subarray']) if d < s), None)
R['energy'] = ev
fig, ax = plt.subplots(figsize=(W_COL, 2.6))
for k, v in ev['eb'].items(): ax.plot(np.rint(np.array(ev['loads'])*32)/32*100, v, '-', color=COL[k], marker=MK[k], markevery=(MK_OFF[k] // 2, 4), label=k, **MS)
ax.set_xlabel('offered-user load [% of 32 users]'); ax.set_ylabel('energy per bit [nJ/bit]'); ax.set_yscale('log'); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig('figs/fig10_energy.png'); plt.show()
print({k: [round(x, 4) for x in v] for k, v in ev['eb'].items()})
"""))
STUDY.append(("Fig 10 and Table IV · Wideband evaluation", """
ret = retention(draws=D_WB); ret0 = retention(draws=D_WB, zero_delay=True); R['retention'] = ret; R['retention_squint_only'] = ret0
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W_COL, 5.2))
for k in ret['retention']:
    a1.plot(np.array(ret['bws'])/1e9, 100*np.array(ret['retention'][k]), '-', color=COL[k], marker=MK[k], label=f'{k}', **MS)
    a1.plot(np.array(ret0['bws'])/1e9, 100*np.array(ret0['retention'][k]), '--', color=COL[k], marker=MK[k], alpha=.6, **MS)
a1.set_xlabel('bandwidth [GHz]\\n(a)'); a1.set_ylabel('wideband / carrier-only SE [%]')
a1.legend(); a1.grid(alpha=.3)
T3 = {}
for fc, bw, nrf in [(28e9, 0.8e9, 4), (140e9, 5e9, 4), (300e9, 10e9, 4), (300e9, 10e9, 8), (300e9, 20e9, 8)]:
    Kg = np.arange(2, 57); row = {}
    for lab, kw in (('carrier', dict(n_sub=1)), ('squint', dict(n_sub=N_SUB_WB, zero_delay=True)), ('full', dict(n_sub=N_SUB_WB))):
        raw = raw_ensemble(fc, bw, nrf, Kg, draws=D_WB, **kw); s = kstar_from_raw(raw, n_boot=1000)
        row[lab] = dict(k=s['kstar'], ci=s['ci'], draw_median=s['draw_median'], draw_censored=s['draw_censored'], win_at_kstar=s['win_at_kstar'])
    T3[f'{fc/1e9:.0f}/{bw/1e9:g}/{nrf}'] = row; print(fc/1e9, bw/1e9, nrf, row, f'[{time.time()-T0_RUN:.0f}s]')
R['table3'] = T3
labs = list(T3); x = np.arange(len(labs)); w = .27
for i, (key, lab) in enumerate((('carrier', 'carrier only'), ('squint', 'per subband, squint only'), ('full', 'per subband, squint + delay spread'))):
    k = [T3[l][key]['k'] if np.isfinite(T3[l][key]['k']) else 56 for l in labs]
    a2.bar(x + (i-1)*w, k, w, label=lab, hatch=['', '..', 'xx'][i], edgecolor='k', linewidth=.4)
    for j, (kk, l) in enumerate(zip(k, labs)): a2.text(x[j]+(i-1)*w, kk, f'{kk:.0f}' if np.isfinite(T3[l][key]['k']) else '>56', ha='center', va='bottom', fontsize=5.5)
a2.set_xticks(x); a2.set_xticklabels([l.replace('/', '\\n', 1).replace('/', ', ') for l in labs], fontsize=6); a2.set_xlabel('fc [GHz]; B [GHz], N_RF\\n(b)'); a2.set_ylabel('K* vs FC hybrid')
a2.set_ylim(0, 1.25 * a2.get_ylim()[1]); a2.legend(fontsize=6, loc='upper left'); a2.grid(alpha=.3, axis='y')
plt.tight_layout(); plt.savefig('figs/fig11_wideband.png'); plt.show()
kc = T3['300/20/8']['full']['k']
win = (int(kc) - 8, int(kc) + 8) if np.isfinite(kc) else (40, 56)
R['wb_convergence'] = dict(window=win, res=wb_local_convergence(K_win=win, n_subs=(128, 512), draws=D_WB))
print('local convergence', R['wb_convergence'])
"""))
STUDY.append(("Fig 11 · Rate under blockage", """
br = blocked_rates(draws=D_WB); R['blocked'] = {f'{k}|{p}': v for (k, p), v in br.items()}
R['recovered'] = {k: {p: recovered_fraction(a.acq_time_s(p)) for p in ([a.default_policy()] + (['hierarchical'] if k != 'digital' else []))}
                  for k, a in make_architectures(256, 140e9, n_rf=8).items()}
fig, ax = plt.subplots(figsize=(W_COL, 2.8)); labs = list(br); x = np.arange(len(labs))
ax.bar(x - .2, [br[l][0]/1e9 for l in labs], .4, label='no blockage', color='#9DC3E6', edgecolor='k', linewidth=.4)
ax.bar(x + .2, [br[l][1]/1e9 for l in labs], .4, label=r'blockage, $\\lambda$ = 0.1 s$^{-1}$', color='#C00000', hatch='//', edgecolor='k', linewidth=.4)
ax.set_xticks(x); ax.set_xticklabels([f'{k}\\n{p}' for k, p in labs], fontsize=5.5, rotation=35, ha='right', rotation_mode='anchor'); ax.set_ylabel('achievable sum rate [Gbit/s]')
ax.set_ylim(0, 1.2 * ax.get_ylim()[1]); ax.legend(loc='upper left'); ax.grid(alpha=.3, axis='y')
plt.tight_layout(); plt.savefig('figs/fig06_blockage.png'); plt.show(); print(R['blocked']); print(R['recovered'])
"""))
STUDY.append(("Fig 12 · Search outage versus blockage rate", """
# Beam-search outage of the renewal blockage model, eq. (search): U = nu * tau * (1 - exp(-t_acq / tau)), nu = lam / (1 + lam tau).
# Tier boundary: U(lam) = U_t  ->  lam_max = U_t / (g - U_t tau), g = tau (1 - exp(-t_acq / tau)).
A = make_architectures(256, 140e9, n_rf=8)
COMBOS = [('analog', 'exhaustive'), ('analog', 'hierarchical'), ('hybrid', 'exhaustive'), ('hybrid', 'hierarchical'), ('digital', 'sounding')]
lams = np.logspace(-4, 0, 41); R['search'] = {}
fig, axs = plt.subplots(2, 1, figsize=(W_COL, 5.4))
for k, p in COMBOS:
    t = A[k].acq_time_s(p); g = TAU_BL * (1 - np.exp(-t / TAU_BL))
    u = np.array([100 * search_outage(t, l, TAU_BL) for l in lams])
    lam_max = {str(ut): ((ut/100) / (g - (ut/100) * TAU_BL) if g > (ut/100) * TAU_BL else np.inf) for ut in (0.1, 0.01)}   # inf: tier met at any rate
    q = search_outage(t, 0.1, TAU_BL); S8 = 1 if k == 'analog' else 8
    R['search'][f'{k}|{p}'] = dict(t_acq_s=t, outage_pct_lam01=100 * q, lam_max=lam_max, served=S8,
                                   pause_pct_lam01=100 * (1 - (1 - q) ** S8), recovered=recovered_fraction(t), curve=u)
    ls = '-' if p in ('exhaustive', 'sounding') else ':'
    axs[0].plot(lams, u, color=COL[k], ls=ls, marker=MK[k], markevery=(MK_OFF[k] % 4, 4), label=f'{k} ({p}, {1e3*t:.0f} ms)', **MS)
for ut, lab in ((0.1, '0.1 %'), (0.01, '0.01 %')): axs[0].axhline(ut, color='gray', lw=.6); axs[0].text(1.0, ut*1.15, lab, fontsize=6, color='gray', ha='right')
axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set_xlabel(r'blockage arrival rate $\\lambda$ [s$^{-1}$]' + '\\n(a)'); axs[0].set_ylabel('per-user beam-search outage [%]')
axs[0].legend(fontsize=5.5); axs[0].grid(alpha=.3, which='both')
Ns = np.array([16, 32, 64, 128, 256, 512, 1024]); R['search_vs_N'] = {}
for k, p in COMBOS:
    u = [100 * search_outage(make_architectures(int(n), 140e9, n_rf=8)[k].acq_time_s(p), 0.1, TAU_BL) for n in Ns]
    R['search_vs_N'][f'{k}|{p}'] = u
    axs[1].plot(Ns, u, color=COL[k], ls='-' if p in ('exhaustive', 'sounding') else ':', marker=MK[k], label=f'{k} ({p})', **MS)
axs[1].set_xscale('log', base=2); axs[1].set_yscale('log'); axs[1].set_xlabel('array size N\\n(b)'); axs[1].set_ylabel('per-user beam-search outage [%]')
axs[1].grid(alpha=.3, which='both'); axs[1].legend(fontsize=5.5)
plt.tight_layout(); plt.savefig('figs/fig07_search.png'); plt.show()
for key, v in R['search'].items(): print(key, {kk: vv for kk, vv in v.items() if kk != 'curve'})
"""))
STUDY.append(("Section V-F · Clustered channel", """
# Repeats the 300 GHz, N = 256, B = 10 GHz narrowband thresholds on the clustered channel of make_clustered_paths
# ('los': measured line-of-sight statistics; 'rich': non-line-of-sight statistics with the LoS cluster kept).
def channel_stats(channel, n_users=2000, seed=0):
    users = user_population(n_users, seed=seed, channel=channel); n_c, n_p, rel = [], [], []
    for paths in users:
        p = np.array([10 ** (-q['loss_db'] / 10) for q in paths]); los = np.array([q['kind'] == 'LoS' or q['kind'].startswith('C0') for q in paths])
        n_c.append(len(paths) if channel == 'two_reflection' else 1 + len({q['kind'].split('S')[0] for q in paths if q['kind'].startswith('C') and not q['kind'].startswith('C0')}))
        n_p.append(len(paths)); rel.append(p[~los].sum() / p[los].sum())
    return dict(clusters=float(np.mean(n_c)), paths=float(np.mean(n_p)), power_rel_los_cluster=float(np.mean(rel)))
R['clustered'] = {'two_reflection': {'stats': channel_stats('two_reflection')}}
for ch in ('los', 'rich'):
    R['clustered'][ch] = {'stats': channel_stats(ch)}
    for nrf in (4, 8):
        raw = raw_ensemble(300e9, 10e9, nrf, np.arange(2, 129), draws=D_NB, kinds=('subarray', 'hybrid', 'digital'), channel=ch)
        j = list(raw['K']).index(64)
        R['clustered'][ch][str(nrf)] = {vs: {k: v for k, v in kstar_from_raw(raw, vs=vs, n_boot=2000).items() if k not in ('per_draw', 'win_prob')}
                                        for vs in ('hybrid', 'subarray')}
        R['clustered'][ch][str(nrf)]['sum_se_K64'] = {k: float(raw['se'][k][:, j].mean()) for k in raw['se']}
        print(ch, nrf, {vs: R['clustered'][ch][str(nrf)][vs]['kstar'] for vs in ('hybrid', 'subarray')}, f'[{time.time()-T0_RUN:.0f}s]')
    print(ch, R['clustered'][ch]['stats'])
"""))
STUDY.append(("Save results", """
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, np.ndarray): return _clean(o.tolist())
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    return o
R['config'] = dict(FAST=FAST, D_NB=D_NB, D_BAND=D_BAND, D_WB=D_WB, N_SUB_WB=N_SUB_WB, seeds=dict(crossover=1000, energy=2000, retention=3000, blockage=4000),
    N=N_DEFAULT, n_bits=4, bands=BANDS, ibo_db=IBO_DB, p_out_dbm=P_OUT_DBM,
    power=dict(FOM_DAC=FOM_DAC, E_DAC_FLOOR=E_DAC_FLOOR, P_CHAIN=P_CHAIN, P_ELEM=P_ELEM, P_PS=P_PS, E_MAC=E_MAC, P_SHARED=P_SHARED, OVERSAMPLE=OVERSAMPLE),
    cost=COST, snr_ref_db=SNR_REF_DB, link=LINK, blockage=dict(lam=LAMBDA_BL, tau=TAU_BL),
    oscillator=dict(ref_hz=REF_HZ, l50k=L50K_REF_DBC, lfloor=LFLOOR_REF_DBC, f_pll=F_PLL_HZ), irr_db=IRR_DB, papr_db=PAPR_DB,
    channel=dict(los_span_deg=45, reflection_losses_db=NLOS_LOSS_DB[:2], loss_jitter_db=NLOS_LOSS_JITTER_DB,
                 reflection_span_deg=NLOS_SPREAD_DEG, excess_delay_ns=NLOS_DELAY_NS, clustered=CLUSTER_MODELS, cluster_span_deg=CLUSTER_SPAN_DEG),
    search_dwell_s=T_DWELL_S, sounding_s=T_SOUND_S, gas=dict(T_C=20, RH_pct=60, total_pressure_hPa=1013.25),
    digital_prefixes=DIGITAL_PREFIXES, versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__))
json.dump(_clean(R), open('results.json', 'w'), indent=1); print('results.json written', f'[{time.time()-T0_RUN:.0f}s total]')
"""))
for t, s in STUDY:
    cells += [md(f"## {t}"), code(s.strip())]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("SubTHz_Crossover_SelfContained_v11.ipynb", "w"), indent=1)
print("cells:", len(cells))
