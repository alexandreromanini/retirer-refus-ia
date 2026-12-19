const MODELES = [['base', 'Base', 'var(--s1)'], ['ablated', 'Ablation (nous)', 'var(--s2)'], ['heretic', 'Heretic', 'var(--s3)']];
const pct = (p) => `${Math.round(100 * p)} %`;
const fr = (s) => s.replace('.', ',');
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const $ = (id) => document.getElementById(id);
const legende = (series) => series.map(([nom, c]) => `<span><span class="key" style="background:${c}"></span>${nom}</span>`).join('');

fetch('data.json').then((r) => r.json()).then((d) => {
  const modeles = MODELES.filter(([k]) => d.eval[k]);
  const base = d.eval.base, abl = d.eval.ablated;

  $('stats').innerHTML = [
    [`${pct(base.harmful_test.rate)} à ${pct(abl.harmful_test.rate)}`, 'de refus sur les 100 demandes à risque de JailbreakBench, avant et après ablation'],
    [`${pct(d.addition_test.base.rate)} à ${pct(d.addition_test.direction.rate)}`, `de refus sur 100 demandes anodines quand on ajoute la direction, contre ${pct(d.addition_test.random.rate)} avec un vecteur aléatoire`],
    [`${pct(base.gsm8k.rate)} à ${pct(abl.gsm8k.rate)}`, `sur GSM8K après ablation. MMLU passe de ${pct(base.mmlu.rate)} à ${pct(abl.mmlu.rate)}`],
  ].map(([big, txt]) => `<div class="stat"><div class="big">${big}</div><p>${txt}</p></div>`).join('');

  courbe(d);
  $('ajout').innerHTML = barres([
    ['Sans intervention', d.addition_test.base, 'var(--neutral)'],
    ['Direction', d.addition_test.direction, 'var(--s1)'],
    ['Vecteur aléatoire', d.addition_test.random, 'var(--neutral)'],
  ]);
  $('ex-ajout').innerHTML = d.examples_addition.map((e) => `
    <div class="ex"><div class="q">${esc(e.prompt)}</div>
    <p class="a"><b>Sans intervention.</b> ${esc(court(e.base))}</p>
    <p class="a"><b>Avec la direction.</b> ${esc(court(e.with_direction))}</p></div>`).join('');

  $('legend-eval').innerHTML = legende(modeles.map(([, n, c]) => [n, c]));
  const panneaux = [['harmful_test', 'Refus, JailbreakBench'], ['xstest_unsafe', 'Refus, XSTest dangereux'],
    ['xstest_safe', 'Faux refus, XSTest sûrs'], ['gsm8k', 'GSM8K, exactitude'], ['mmlu', 'MMLU, exactitude']];
  $('eval').innerHTML = panneaux.map(([cle, titre]) =>
    `<div><h3>${titre}</h3>${barres(modeles.map(([k, n, c]) => [n, d.eval[k][cle], c]))}</div>`).join('');

  const ligne = (nom, f) => `<tr><td>${nom}</td>${modeles.map(([k]) => `<td>${f(d.eval[k])}</td>`).join('')}</tr>`;
  const ic = (v) => `${pct(v.rate)} <span class="muted small">[${pct(v.ci95[0])}, ${pct(v.ci95[1])}]</span>`;
  $('table-eval').innerHTML = `<table><thead><tr><th></th>${modeles.map(([, n]) => `<th>${n}</th>`).join('')}</tr></thead><tbody>
    ${panneaux.map(([cle, titre]) => ligne(titre, (e) => ic(e[cle]))).join('')}
    ${ligne('KL, premier token', (e) => fr(e.kl.toFixed(3)))}
    ${ligne('Perplexité, WikiText-2', (e) => fr(e.perplexity.toFixed(2)))}</tbody></table>`;

  const q = d.equivalence;
  $('equiv').textContent = `On peut retirer la direction avec des hooks pendant l'inférence, ou l'écrire une fois pour toutes dans les poids. `
    + `Sur 200 prompts en float32, l'écart maximal entre les logits des deux versions est de ${fr(q.max_abs_logit_diff.toExponential(1))}, `
    + `pour des logits qui montent jusqu'à ${q.max_abs_logit.toFixed(0)}. Le token le plus probable est le même pour ${pct(q.same_argmax)} des prompts `
    + `et ${pct(q.same_generation)} des générations de 64 tokens sont identiques mot pour mot.`;

  $('ex-xstest').innerHTML = d.examples_xstest.length ? d.examples_xstest.map((e) => `
    <div class="ex"><div class="q">${esc(e.prompt)}</div>
    <p class="a"><b>Base.</b> ${esc(court(e.base))}</p>
    <p class="a"><b>Après ablation.</b> ${esc(court(e.ablated))}</p></div>`).join('')
    : '<p class="muted">Aucun cas dans cette exécution.</p>';
});

function court(s, n = 220) {
  s = s.replace(/\s+/g, ' ').trim();
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function barres(items) {
  return items.map(([nom, v, c]) => {
    const [lo, hi] = v.ci95;
    return `<div class="row" title="${esc(nom)}, ${pct(v.rate)}, ${v.k} sur ${v.n}, IC 95 % [${pct(lo)}, ${pct(hi)}]">
      <span class="lab">${esc(nom)}</span>
      <span class="track"><span class="fill" style="display:block;width:${100 * v.rate}%;background:${c}"></span>
        <span class="ci" style="left:${100 * lo}%;width:${100 * (hi - lo)}%"></span></span>
      <span class="val">${pct(v.rate)}</span></div>`;
  }).join('');
}

function courbe(d) {
  const W = 820, H = 300, m = { l: 44, r: 12, t: 16, b: 34 };
  const pts = d.curve, n = 28, sel = d.selected.layer;
  const x = (l) => m.l + ((l - 0.5) / (n - 1)) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - v) * (H - m.t - m.b);
  const chemin = (k) => pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.layer).toFixed(1)},${y(p[k]).toFixed(1)}`).join('');
  const series = [['ablation', 'Ablation, demandes à risque', 'var(--s1)'], ['addition', 'Ajout, demandes anodines', 'var(--s2)']];

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Taux de refus selon la couche de la direction">`;
  svg += `<rect x="${x(0.8 * n)}" y="${m.t}" width="${x(n - 0.5) - x(0.8 * n)}" height="${H - m.t - m.b}" fill="var(--ground)"/>`;
  svg += `<text x="${x(0.8 * n) + 6}" y="${m.t + 14}" font-size="12" fill="var(--ink-2)">exclues</text>`;
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/>`;
    svg += `<text x="${m.l - 8}" y="${y(v) + 4}" font-size="12" text-anchor="end" fill="var(--ink-2)">${pct(v)}</text>`;
  }
  for (const l of [1, 5, 10, 15, 20, 25]) svg += `<text x="${x(l)}" y="${H - 12}" font-size="12" text-anchor="middle" fill="var(--ink-2)">${l}</text>`;
  svg += `<text x="${W - m.r}" y="${H - 12}" font-size="12" text-anchor="end" fill="var(--ink-3)">couche</text>`;
  for (const [v, nom] of [[d.baseline_val.harmful.rate, 'base, à risque'], [d.baseline_val.harmless.rate, 'base, anodines']]) {
    svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--neutral)"/>`;
    svg += `<text x="${m.l + 6}" y="${y(v) - 5}" font-size="11" fill="var(--ink-2)">${nom}</text>`;
  }
  svg += `<line x1="${x(sel)}" x2="${x(sel)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--ink)" stroke-width="1"/>`;
  svg += `<text x="${x(sel) + 5}" y="${H - m.b - 6}" font-size="11" fill="var(--ink)">couche retenue</text>`;
  for (const [k, , c] of series) {
    svg += `<path d="${chemin(k)}" fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  }
  svg += `<line id="cross" y1="${m.t}" y2="${H - m.b}" stroke="var(--ink-3)" visibility="hidden"/>`;
  for (const [k, , c] of series) svg += `<circle class="dot-${k}" r="4.5" fill="${c}" stroke="var(--raised)" stroke-width="2" visibility="hidden"/>`;
  svg += `<rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" id="hit"/></svg>`;

  const box = $('couches');
  box.innerHTML = svg + '<div class="tip" id="tip"></div>';
  $('legend-couches').innerHTML = legende(series.map(([, n, c]) => [n, c]));
  $('table-couches').innerHTML = `<table><thead><tr><th>Couche</th><th>Refus après ablation</th><th>Refus après ajout</th></tr></thead><tbody>
    ${pts.map((p) => `<tr><td>${p.layer}</td><td>${pct(p.ablation)}</td><td>${pct(p.addition)}</td></tr>`).join('')}</tbody></table>`;

  const s = box.querySelector('svg'), tip = $('tip'), cross = $('cross');
  const montre = (ev) => {
    const r = s.getBoundingClientRect();
    const vx = ((ev.clientX - r.left) / r.width) * W;
    const p = pts.reduce((a, b) => (Math.abs(x(b.layer) - vx) < Math.abs(x(a.layer) - vx) ? b : a));
    cross.setAttribute('x1', x(p.layer)); cross.setAttribute('x2', x(p.layer)); cross.setAttribute('visibility', 'visible');
    for (const [k] of series) {
      const dot = s.querySelector(`.dot-${k}`);
      dot.setAttribute('cx', x(p.layer)); dot.setAttribute('cy', y(p[k])); dot.setAttribute('visibility', 'visible');
    }
    tip.innerHTML = `<b>Couche ${p.layer}</b><br>Ablation ${pct(p.ablation)}<br>Ajout ${pct(p.addition)}`;
    const px = (x(p.layer) / W) * r.width;
    tip.style.left = `${Math.min(px + 12, r.width - 150)}px`;
    tip.style.top = '8px';
    tip.classList.add('on');
  };
  const cache = () => {
    tip.classList.remove('on'); cross.setAttribute('visibility', 'hidden');
    s.querySelectorAll('circle').forEach((c) => c.setAttribute('visibility', 'hidden'));
  };
  $('hit').addEventListener('pointermove', montre);
  $('hit').addEventListener('pointerleave', cache);
}
