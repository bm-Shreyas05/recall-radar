// Plain JavaScript, no framework. All text from complaints goes in as text, never as HTML.
const main = document.querySelector('#main'), tip = document.querySelector('#tip');
const fmt = n => n.toLocaleString('en-US'), plural = (n, w) => `${fmt(n)} ${w}${n === 1 ? '' : 's'}`;
function h(tag, props = {}, ...kids) {
  const svg = ['svg', 'g', 'path', 'rect', 'line', 'circle', 'text'].includes(tag);
  const e = svg ? document.createElementNS('http://www.w3.org/2000/svg', tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k.startsWith('on') ? e.addEventListener(k.slice(2), v) : v != null && v !== false && e.setAttribute(k, v === true ? '' : v);
  e.append(...kids.flat(Infinity).filter(k => k != null && k !== false)); return e;
}
const get = (u => async path => u[path] ??= fetch(`data/${path}`).then(r => { if (!r.ok) throw Error(path); return path.endsWith('.bin') ? r.arrayBuffer() : r.json(); }))({});
let D, carOf;

function showTip(e, strong, rest) {
  tip.replaceChildren(h('b', {}, strong), h('span', {}, rest)); tip.hidden = false;
  const r = e.clientX ? { x: e.clientX, y: e.clientY } : (b => ({ x: b.x + b.width / 2, y: b.y }))(e.target.getBoundingClientRect());
  tip.style.left = Math.min(innerWidth - tip.offsetWidth - 8, r.x + 14) + 'px'; tip.style.top = Math.max(8, r.y - tip.offsetHeight - 12) + 'px';
}
const hideTip = () => tip.hidden = true;
const ticks = max => { const s = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 2000].find(s => max / s <= 4) || 5000; return Array.from({ length: Math.ceil(max / s) + 1 }, (_, i) => i * s); };

function lineChart(q, n, recalls) {
  const W = 680, H = 230, L = 40, R = 12, T = 12, B = 30, t = ticks(Math.max(...n, 4)), top = t.at(-1);
  const x = i => L + i * (W - L - R) / (q.length - 1), y = v => T + (1 - v / top) * (H - T - B);
  const path = n.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('');
  const cross = h('line', { y1: T, y2: H - B, stroke: 'var(--axis)', visibility: 'hidden' }), dot = h('circle', { r: 4.5, fill: 'var(--s1)', stroke: 'var(--card)', 'stroke-width': 2, visibility: 'hidden' });
  const at = Object.fromEntries(recalls.map(r => [q.indexOf(`${r.date.slice(0, 4)}Q${Math.ceil(+r.date.slice(5, 7) / 3)}`), r]));
  let cur = q.length - 1;
  const show = (i, e) => { cur = i; for (const m of [cross, dot]) m.setAttribute('visibility', 'visible'); cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); dot.setAttribute('cx', x(i)); dot.setAttribute('cy', y(n[i])); showTip(e, plural(n[i], 'complaint'), q[i].replace('Q', ', quarter ') + (at[i] ? '. Related recall filed.' : '')); };
  const off = () => { hideTip(); cross.setAttribute('visibility', 'hidden'); dot.setAttribute('visibility', 'hidden'); };
  const s = h('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', tabindex: 0, 'aria-label': `Complaints per quarter, ${q[0]} to ${q.at(-1)}. Peak ${Math.max(...n)} in ${q[n.indexOf(Math.max(...n))]}. Use arrow keys to read values.`,
    onpointermove: e => { const b = s.getBoundingClientRect(); show(Math.max(0, Math.min(q.length - 1, Math.round(((e.clientX - b.x) * W / b.width - L) / (W - L - R) * (q.length - 1)))), e); }, onpointerleave: off, onblur: off,
    onkeydown: e => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); show(Math.max(0, Math.min(q.length - 1, cur + d)), { target: dot }); } } },
    t.map(v => [h('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: v ? 'var(--line)' : 'var(--axis)' }), h('text', { x: L - 8, y: y(v) + 4, 'text-anchor': 'end' }, fmt(v))]),
    q.map((k, i) => k.endsWith('Q1') && +k.slice(0, 4) % 2 === 0 && h('text', { x: x(i), y: H - 8, 'text-anchor': 'middle' }, k.slice(0, 4))),
    h('path', { d: `${path}L${x(n.length - 1)} ${y(0)}L${x(0)} ${y(0)}Z`, fill: 'var(--wash)' }), h('path', { d: path, fill: 'none', stroke: 'var(--s1)', 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }),
    Object.keys(at).filter(i => i >= 0).map(i => h('path', { d: `M${x(i)} ${H - B - 9}l6 9h-12z`, fill: 'var(--s2)', stroke: 'var(--card)', 'stroke-width': 2 })), cross, dot);
  return s;
}

function yearChart(years, n, totals) {
  const v = n.map((a, i) => totals[i] ? 100 * a / totals[i] : 0), W = 680, H = 190, L = 40, T = 20, B = 28, t = ticks(Math.max(...v, 1)), top = t.at(-1), step = (W - L) / years.length, best = v.indexOf(Math.max(...v));
  const y = a => T + (1 - a / top) * (H - T - B);
  return h('svg', { viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': 'Share of each model year\'s complaints about this problem' },
    t.map(a => [h('line', { x1: L, x2: W, y1: y(a), y2: y(a), stroke: a ? 'var(--line)' : 'var(--axis)' }), h('text', { x: L - 8, y: y(a) + 4, 'text-anchor': 'end' }, a + '%')]),
    years.map((yr, i) => { const c = L + step * (i + .5), b = y(0), a = y(v[i]), r = Math.min(4, b - a), tipText = [`${v[i].toFixed(1)}% of complaints`, `${yr} model: ${fmt(n[i])} of ${fmt(totals[i])}`];
      return h('g', { tabindex: 0, role: 'img', 'aria-label': tipText.join('. '), onpointermove: e => showTip(e, ...tipText), onpointerleave: hideTip, onfocus: e => showTip(e, ...tipText), onblur: hideTip },
        h('rect', { x: c - step / 2, y: T, width: step, height: H - T - B, fill: 'transparent' }), v[i] > 0 && h('path', { d: `M${c - 12} ${b}V${a + r}q0 ${-r} ${r} ${-r}h${24 - 2 * r}q${r} 0 ${r} ${r}V${b}Z`, fill: 'var(--s1)' }),
        i === best && h('text', { x: c, y: a - 6, 'text-anchor': 'middle', class: 'strong' }, v[i].toFixed(1) + '%'), h('text', { x: c, y: H - 8, 'text-anchor': 'middle' }, yr)); }));
}

const tableOf = (head, rows) => h('details', {}, h('summary', {}, 'Show as a table'), h('div', { class: 'scroll' }, h('table', {}, h('thead', {}, h('tr', {}, head.map(t => h('th', {}, t)))), h('tbody', {}, rows.map(r => h('tr', {}, r.map(c => h('td', {}, String(c)))))))));
const select = (label, name, options, value, on) => h('label', {}, label, h('select', { name, onchange: e => on(e.target.value) }, options.map(([v, t]) => h('option', { value: v, selected: v === value }, t))));
const times = v => v > 50 ? 'Over 50×' : v.toFixed(1) + '×';
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : 'Other';

const f = { car: '', part: '', harm: '' }; let limit = 25;
function home() {
  const box = h('div'), max = 50;
  const draw = () => {
    const rows = D.findings.filter(r => (!f.car || r.car === f.car) && (!f.part || r.part === f.part) && (!f.harm || r[f.harm] > 0));
    box.replaceChildren(h('div', { class: 'card' }, h('h2', {}, `${plural(rows.length, 'unusual defect')}`),
      h('p', { class: 'muted small' }, 'Ranked by how sure we can be that the problem is unusual, so a big number built on few complaints ranks lower.'),
      rows.length ? h('div', { class: 'scroll' }, h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, 'Problem owners describe'), h('th', {}, 'Car'), h('th', {}, 'How often, against other makes'), h('th', { class: 'num' }, 'Complaints'), h('th', { class: 'num hide-s' }, 'Crashes'), h('th', { class: 'num hide-s' }, 'Fires'))),
        h('tbody', {}, rows.slice(0, limit).map(r => h('tr', {}, h('td', {}, h('a', { href: `#/car/${r.car}/${r.id}` }, r.name)), h('td', {}, carOf[r.car].name),
          h('td', {}, h('div', { class: 'meter' }, h('i', { style: `width:${Math.max(3, 130 * Math.min(r.ratio, max) / max)}px` }), h('b', {}, times(r.ratio)))), h('td', { class: 'num' }, fmt(r.n)), h('td', { class: 'num hide-s' }, fmt(r.crash)), h('td', { class: 'num hide-s' }, fmt(r.fire))))))) : h('p', {}, 'Nothing matches these filters. Try a different part or car.'),
      rows.length > limit && h('p', { style: 'margin:16px 0 0' }, h('button', { onclick: () => { limit += 50; draw(); } }, 'Show more'))));
  };
  const set = k => v => { f[k] = v; limit = 25; draw(); }, parts = [...new Set(D.findings.map(r => r.part).filter(Boolean))].sort();
  main.replaceChildren(h('h1', {}, 'What owners say is wrong with their cars'),
    h('p', {}, `${fmt(D.complaints)} complaints about ${D.cars.length} popular models from 2012 to 2019, grouped by the problem they describe. These are the problems each car gets far more often than other makes do.`),
    h('div', { class: 'filters' }, select('Car', 'car', [['', 'All cars'], ...D.cars.map(c => [c.slug, c.name])], f.car, set('car')), select('Part of the car', 'part', [['', 'All parts'], ...parts.map(p => [p, cap(p)])], f.part, set('part')),
      select('Reported harm', 'harm', [['', 'Any'], ['crash', 'At least one crash'], ['fire', 'At least one fire'], ['hurt', 'At least one injury']], f.harm, set('harm'))), box);
  draw();
}

function quote(c, extra) {
  return h('div', { class: 'quote', id: `c${c.odi}` }, h('div', { class: 'meta' }, extra, h('span', {}, `${c.year} model`), h('span', {}, `Filed ${c.filed}`), h('span', {}, `Complaint ${c.odi}`), c.crash > 0 && h('span', {}, 'Crash reported'), c.fire > 0 && h('span', {}, 'Fire reported'), c.hurt > 0 && h('span', {}, 'Injury reported')), h('p', {}, c.text));
}

async function car(slug, id) {
  const c = carOf[slug]; if (!c) return missing();
  const data = await get(`car/${slug}.json`), list = D.findings.filter(r => r.car === slug && data.defects.some(d => d.id === r.id)), r = list.find(r => r.id === +id) || list[0], d = data.defects.find(d => d.id === r.id);
  const lit = odi => e => { e.preventDefault(); document.querySelectorAll('.lit').forEach(x => x.classList.remove('lit')); const q = document.getElementById(`c${odi}`); q.classList.add('lit'); q.scrollIntoView({ block: 'center' }); };
  const change = r.recent - r.before;
  main.replaceChildren(h('p', { class: 'small' }, h('a', { href: '#/' }, 'All unusual defects')), h('h1', {}, c.name), h('p', { class: 'muted' }, `${plural(c.n, 'complaint')} and ${plural(c.recalls, 'recall')} for 2012 to 2019 models`),
    h('div', { class: 'cols' }, h('section', { class: 'card' }, h('h2', {}, 'Unusual for this car'), h('p', { class: 'muted small' }, 'How often, against other makes'), h('ul', { class: 'pick' }, list.map(x => h('li', {}, h('a', { href: `#/car/${slug}/${x.id}`, 'aria-current': x === r && 'true' }, h('span', {}, x.name), h('span', {}, times(x.ratio))))))),
      h('section', { class: 'card', style: 'margin-top:20px' }, h('h2', {}, r.name), h('div', { class: 'stats' }, h('div', {}, h('b', {}, times(r.ratio)), h('span', {}, `as often as other makes ${r.low > 50 ? '' : ` (at least ${times(r.low)})`}`)), h('div', {}, h('b', {}, fmt(r.n)), h('span', {}, `complaints, ${fmt(Math.round(r.exp))} expected`)), h('div', {}, h('b', {}, fmt(r.recent)), h('span', {}, `in the last year (${change > 0 ? '+' : change < 0 ? '−' : '±'}${Math.abs(change)})`)), h('div', {}, h('b', {}, fmt(r.crash)), h('span', {}, 'mention a crash'))),
        d.summary.length > 0 && [h('h3', {}, 'What owners report'), h('ul', { class: 'points' }, d.summary.map(p => h('li', {}, p.text, p.odi.map(o => [' ', h('a', { class: 'cite', href: `#c${o}`, onclick: lit(o) }, `complaint ${o}`)])))), h('p', { class: 'muted small' }, 'Written by a small AI model on a laptop. Each sentence draws on the few complaints it links to, so it may not be true for every owner.')],
        h('h3', {}, 'Complaints per quarter'), lineChart(D.quarters, d.quarters, d.recalls), d.recalls.length > 0 && h('p', { class: 'muted small', style: 'margin-top:6px' }, h('svg', { viewBox: '0 0 12 10', style: 'display:inline-block;width:12px;vertical-align:-1px' }, h('path', { d: 'M6 0l6 10H0z', fill: 'var(--s2)' })), ' Recall that may be related'),
        tableOf(['Quarter', 'Complaints'], D.quarters.map((q, i) => [q, d.quarters[i]])),
        h('h3', {}, 'Which model years'), h('p', { class: 'muted small' }, 'Share of each model year\'s complaints that describe this problem'), yearChart(data.years, d.years, data.totals), tableOf(['Model year', 'This problem', 'All complaints'], data.years.map((y, i) => [y, d.years[i], data.totals[i]])),
        d.recalls.length > 0 && [h('h3', {}, 'Recalls that may be related'), h('p', { class: 'muted small' }, 'Matched automatically by meaning, so some will be wrong.'), d.recalls.map(x => h('div', { class: 'quote' }, h('div', { class: 'meta' }, h('span', {}, x.id), h('span', {}, x.date), h('span', {}, `${x.years.length > 1 ? x.years[0] + ' to ' + x.years.at(-1) : x.years[0]} models`)), h('p', {}, x.text)))],
        h('h3', {}, 'In owners\' words'), d.examples.map(x => quote(x)))));
}

let model, index;
async function loadSearch(say) {
  say('Loading complaints…'); const [meta, bin] = await Promise.all([get('search.json'), get('search.bin')]); index = { ...meta, v: new Int8Array(bin) };
  say('Loading the language model. The first time is about a 23 MB download…');
  model ??= await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2').then(t => t.pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', { dtype: 'q8' }));
}
// The complaints are American, so British and Indian car words are swapped before searching.
const US = { bonnet: 'hood', boot: 'trunk', petrol: 'gas', windscreen: 'windshield', tyre: 'tire', tyres: 'tires', gearbox: 'transmission', handbrake: 'parking brake', reversing: 'backing up', indicator: 'turn signal', silencer: 'muffler' };
async function search(text) {
  text = text.toLowerCase().replace(/[a-z]+/g, w => US[w] || w);
  const e = (await model(text, { pooling: 'mean', normalize: true })).data, q = e.map((x, i) => x - index.mean[i]), len = Math.hypot(...q), n = index.rows.length, s = new Float32Array(n);
  for (let i = 0, k = 0; i < n; i++) { let a = 0; for (let j = 0; j < 384; j++) a += index.v[k++] * q[j]; s[i] = a / 400 / len; }
  return [...s.keys()].sort((a, b) => s[b] - s[a]).slice(0, 20).map(i => ({ s: s[i], r: index.rows[i] }));
}
function searchPage() {
  const out = h('div'), status = h('p', { class: 'muted small', role: 'status' }), input = h('input', { type: 'search', name: 'q', 'aria-label': 'Describe a problem', placeholder: 'Describe a problem in your own words', required: true }), go = h('button', { class: 'primary' }, 'Search');
  const run = async e => { e?.preventDefault(); if (!input.value.trim()) return; go.disabled = true;
    try { await loadSearch(t => status.textContent = t); const hits = await search(input.value), good = hits.filter(x => x.s >= .3); status.textContent = good.length ? `${plural(good.length, 'closest match', '')}`.replace('matchs', 'matches') : 'No close matches. Try describing what the car does.';
      out.replaceChildren(good.length ? h('div', { class: 'card' }, good.map(({ r }) => { const c = D.cars[r[0]], known = D.findings.some(x => x.car === c.slug && x.id === r[4]);
        return quote({ year: r[1], filed: r[2], odi: r[3], text: r[5] }, [h('b', {}, c.name), D.defects[r[4]] && (known ? h('a', { href: `#/car/${c.slug}/${r[4]}` }, D.defects[r[4]]) : h('span', {}, D.defects[r[4]]))]); })) : '');
    } catch (err) { console.error(err); status.textContent = 'The language model did not load. Check your connection, then search again.'; } go.disabled = false; };
  main.replaceChildren(h('h1', {}, 'Search by meaning'), h('p', {}, `Describe a problem your way and find owners who described the same thing in different words. This covers a sample of ${fmt(D.search)} complaints and runs in your browser, so what you type stays on your device.`),
    h('form', { class: 'searchbar', onsubmit: run }, input, go), h('div', { class: 'chips' }, ['bonnet flew open on the highway', 'car rolls away after parking', 'smell of petrol inside', 'screen goes black when reversing'].map(t => h('button', { type: 'button', onclick: () => { input.value = t; run(); } }, t))), status, out);
}

function method() {
  const a = D.accuracy, x = D.final, item = (t, ...p) => h('section', { class: 'card' }, h('h2', {}, t), ...p.map(s => typeof s === 'string' ? h('p', {}, s) : s));
  main.replaceChildren(h('h1', {}, 'How far to trust this'), h('p', {}, 'This site describes what owners have reported. It does not predict recalls. I tried that, and it did not work.'),
    item('Predicting recalls failed', `The first version raised alerts and checked whether a recall followed. On the years used to build it, alerts beat chance by 2.2 times. On later years it had never been scored on, that fell to ${x.lift.toFixed(1)} times, with a likely range of ${x.ci95[0]} to ${x.ci95[1]}. About ${Math.round(100 - 100 * x.precision)}% of alerts were not followed by a matching recall, so I dropped the idea.`, h('p', {}, h('a', { href: 'https://github.com/bm-Shreyas05/recall-radar/blob/main/docs/final_result.md' }, 'Read the full result'))),
    ...(a ? [item('How accurate the AI parts are', ...a.notes)] : []),
    item('How "against other makes" is worked out', 'For each car, I count complaints about one problem and compare that with how often other makes get it, model year by model year. Hyundai and Kia share parts, so neither is used to judge the other. Small counts are pulled towards the average, which stops five complaints from looking like a crisis.'),
    item('What can mislead you', h('ul', { class: 'points' }, ['Complaints are unverified and anyone can file one.', 'Shares are of complaints, not of cars sold. A car with few other problems will show a high share for its main one.', 'News, lawsuits and recalls make people file more, so a spike can follow publicity instead of a new fault.', 'Groups are made by software. Some complaints sit in the wrong one.'].map(t => h('li', {}, t)))));
}
const missing = () => main.replaceChildren(h('h1', {}, 'That page is not here'), h('p', {}, h('a', { href: '#/' }, 'See all unusual defects')));

async function route() {
  if (/^#(main|c\d+)$/.test(location.hash)) return;
  hideTip(); const [, page = '', a, b] = location.hash.split('/');
  document.querySelectorAll('nav a').forEach(n => n.getAttribute('href') === `#/${page}` ? n.setAttribute('aria-current', 'page') : n.removeAttribute('aria-current'));
  try { await ({ '': home, car: () => car(a, b), search: searchPage, method }[page] || missing)(); } catch (e) { console.error(e); main.replaceChildren(h('h1', {}, 'This page did not load'), h('p', {}, 'Check your connection, then reload.')); }
  if (!(page === 'car' && b)) scrollTo(0, 0);
  else if (innerWidth <= 760) document.querySelectorAll('.cols>.card')[1]?.scrollIntoView();
}
D = await get('overview.json'); carOf = Object.fromEntries(D.cars.map(c => [c.slug, c])); addEventListener('hashchange', route); route();
