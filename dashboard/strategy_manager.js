// The Strategy Manager inside the Strategy Engine's settings (Home, the Strategy lab and /settings show this one panel).
// Served in front of gear.js, which calls window.deskStrategies and sends every change through the settings gates.
(function(){
'use strict';
const URL_ = '/api/settings/strategies';
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = v => typeof v==='number' && Number.isFinite(v);
const show = (v, digits=0, unit='', sign=false) => num(v) ? `${sign && v>0 ? '+' : ''}${v.toLocaleString('en-US',{maximumFractionDigits:digits,minimumFractionDigits:digits})}${unit}` : '—';
const day = ms => num(ms) && ms>0 ? new Date(ms).toLocaleDateString([], {day:'numeric',month:'short',year:'numeric'}) : '—';
const link = (url, text) => /^https?:\/\//i.test(url||'') ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(text||url)}</a>` : esc(text||'');
const TABS = ['Library','Import/Export','Optimization','Performance','Model Selection'];
const SHELVES = {engine:'Engine',own:'Copies and imports',scripts:'Saved scripts',research:'Research',archived:'Archived'};
const FILTER = {min_range_bps:'Smallest minute range (bps)',max_range_bps:'Largest minute range (bps)',min_dollar_volume:'Smallest minute volume ($)'};
const FILTER_HELP = {min_range_bps:'Tests signals when the average minute range is at least this large.',
  max_range_bps:'Tests signals when the average minute range is below this value.',
  min_dollar_volume:'Tests signals when average minute trading volume reaches this value.'};
let tab = TABS[0], shelf = 'engine', picked = '', open = new Set();

const bar = (share, tone) => `<span class="sm-bar" data-tone="${tone}"><i style="--w:${Math.max(2,Math.min(100,share*100)).toFixed(1)}%"></i></span>`;
const values = p => Object.entries(FILTER).map(([k,label])=>`${label}: ${p[k]===null || p[k]===undefined ? 'no limit' : show(p[k])}`).join(' · ');
const button = (action, id, text, off) => `<button type="button" class="btn" data-do="${action}" data-id="${esc(id)}"${off?' disabled':''}>${esc(text)}</button>`;
const flip = (r, what, off) => `<label class="sm-switch"><input type="checkbox" role="switch" data-flip="${what}" data-id="${esc(r.id)}"${r[what]?' checked':''}${off?' disabled':''} aria-label="${what==='training'?'Training':'Demo'} for ${esc(r.name)}"><i></i>${what==='training'?'Training':'Demo'}</label>`;

// One small picture per strategy, from strategy_pictures.json (strategy_pictures.py makes it, once). It fills the width it gets.
const LINE_COLOURS = ['#7dd3fc','#fbbf24','#c4b5fd','#f9a8d4'], REASONS = {stop:'stop',stop_gap:'stop',trailing_stop:'moved stop',take_profit:'target',ema_cross:'opposite cross',time_exit:'time limit'};
const EXAMPLE = {candles:[[50,53,49,52],[52,54,50,51],[51,53,48,49],[49,51,47,50],[50,52,49,51],[51,55,50,54],[54,56,52,53],[53,55,51,52],[52,54,50,53],[53,59,52,58],[58,62,57,61],[61,63,59,60],[60,65,59,64],[64,68,63,67],[67,69,65,66]],
  lines:[], entry:[10,58], stop:52, exit:[14,67]};
let pictures = {};
function picture(id){
  const p = pictures[id] || EXAMPLE, real = p !== EXAMPLE, W = 340, H = 150, under = p.pane ? 42 : 0, floor = H - 6 - under, n = p.candles.length;
  const prices = [...p.candles.flatMap(c=>[c[1],c[2]]), p.entry[1], p.exit[1]], a0 = Math.min(...prices), b0 = Math.max(...prices);
  let low = a0, high = b0;   // the stop and the lines come into view as long as the candles are not flattened
  for(const more of [[p.stop], ...p.lines.map(l=>l.points.map(v=>v[1]))]){ const a = Math.min(low,...more), b = Math.max(high,...more); if(b-a <= 1.8*(b0-a0)) [low,high] = [a,b]; }
  const room = (high-low)*.06 || 1, seen = v => v>=low-room && v<=high+room, near = seen(p.stop);
  const x = i => 6 + (i+.5)*(W-12)/n, y = v => 6 + (high+room-v)/(high-low+2*room)*(floor-12), w = Math.max(1,(W-12)/n*.62), f = v => v.toFixed(1);
  const path = (pts,ry,colour,more='') => `<path d="M${pts.map(([i,v])=>`${f(x(i))} ${f(ry(v))}`).join('L')}" stroke="${colour}"${more}/>`;
  let g = p.candles.map(([o,h,l,c],i)=>`<g class="${c<o?'down':'up'}"><line x1="${f(x(i))}" x2="${f(x(i))}" y1="${f(y(h))}" y2="${f(y(l))}"/><rect x="${f(x(i)-w/2)}" y="${f(y(Math.max(o,c)))}" width="${f(w)}" height="${f(Math.max(1,Math.abs(y(o)-y(c))))}"/></g>`).join('');
  const names = [...new Set(p.lines.map(l=>l.name.trim()))], colour = l => LINE_COLOURS[names.indexOf(l.name.trim())%LINE_COLOURS.length];
  g += `<g clip-path="url(#sp-${esc(id)})">${p.lines.map(l=>path(l.points,y,colour(l))).join('')}</g>`;
  const [ei,ep] = p.entry, [xi,xp] = p.exit, end = Math.max(xi,ei+1);
  g += `${near ? `<path class="halt" d="M${f(x(ei))} ${f(y(p.stop))}H${f(x(end))}"/>` : ''}<path class="deal" d="M${f(x(ei))} ${f(y(ep))}L${f(x(xi))} ${f(y(xp))}"/><circle class="in" cx="${f(x(ei))}" cy="${f(y(ep))}" r="4"/><rect class="out" x="${f(x(xi)-3.5)}" y="${f(y(xp)-3.5)}" width="7" height="7"/>`;
  if(p.pane){
    const q = p.pane, all = [...q.points,...(q.second||[])].map(v=>v[1]).concat(q.marks, q.bars ? 0 : []), a = Math.min(...all), b = Math.max(...all), z = v => H-4-(v-a)/((b-a)||1)*(under-10);
    g += `<line class="cut" x1="6" x2="${W-6}" y1="${floor+2}" y2="${floor+2}"/>` + (q.bars ? q.points.map(([i,v])=>`<rect class="bar" x="${f(x(i)-w/2)}" y="${f(z(v))}" width="${f(w)}" height="${f(Math.max(.5,z(0)-z(v)))}"/>`).join('') : path(q.points,z,'#7dd3fc'))
      + (q.second ? path(q.second,z,'#fbbf24') : '') + q.marks.map(v=>`<line class="mark" x1="6" x2="${W-6}" y1="${f(z(v))}" y2="${f(z(v))}"/>`).join('');
  }
  const size = {60000:'1-minute',300000:'5-minute',900000:'15-minute',3600000:'1-hour',14400000:'4-hour',86400000:'1-day'}[p.step];
  const said = real ? `${p.coin.replace('USDT','')}, ${day(p.entry_ms)}, ${p.side}, ${size} candles. ${show(p.net_bps/100,2,'%',true)} after costs, out by ${p.reason==='stop' && Math.abs(xp/p.stop-1)>.0002 ? 'moved stop' : REASONS[p.reason]||p.reason}.${near ? '' : ` The first stop was ${show(Math.abs(p.stop/ep-1)*100,1,'%')} away, too far to draw.`} Practice trade from Training, real prices.` : 'Example drawing, not a real trade';
  return `<figure class="sm-pic"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(said)}"><clipPath id="sp-${esc(id)}"><rect x="0" y="2" width="${W}" height="${floor-4}"/></clipPath>${g}</svg>
    <span class="sm-brief">${real ? `${esc(p.coin.replace('USDT',''))} ${day(p.entry_ms).replace(',','')}: <b class="${p.net_bps<0?'neg':'pos'}">${show(p.net_bps/100,2,'%',true)}</b> after costs` : esc(said)}</span>
    <figcaption><span class="sm-key">${[['in','Entry'],...(near ? [['halt','First stop']] : []),['out','Exit'],
      ...names.flatMap((t,i)=>p.lines.some(l=>l.name.trim()===t && l.points.some(v=>seen(v[1]))) ? [[`" style="--c:${LINE_COLOURS[i%LINE_COLOURS.length]}`,t]] : [])].map(([k,t])=>`<span><i class="${k}"></i>${esc(t)}</span>`).join('')}${p.pane ? `<span>Below: ${esc(p.pane.name)}</span>` : ''}${p.note ? `<span>${esc(p.note)}</span>` : ''}</span><small>${esc(said)}</small></figcaption></figure>`;
}

function resultText(r){
  const d = r.results.demo, h = r.results.round;
  if(r.results.why) return esc(r.results.why);
  return [d ? `Demo now, ${d.accounts} account${d.accounts===1?"":"s"}: ${show(d.trades)} closed trades, ${d.trades ? show(d.wins/d.trades*100,0,'%') : '—'} won, ${show(d.net,2,' $',true)}, worst account drop ${show(d.worst*100,1,'%')} (open positions included)` : 'Demo: no account of this strategy on the board now',
    h ? `Latest round, unseen months: ${h.result.trades==null ? esc(h.reason || h.status || 'no result') : `${show(h.result.trades)} trades, ${num(h.result.win_rate) ? show(h.result.win_rate*100,0,'%') : '—'} won, ${show(h.result.total_bps,0,' bps',true)}`}` : 'No completed round has a result for it',
    ...(h?.old?.trades ? [`Old years, every signal: ${show(h.old.trades)} trades, ${show(h.old.won/h.old.trades*100,0,'%')} won, ${show(h.old.net_bps/h.old.trades,1,' bps',true)} a trade after costs`,
      `Per market: ${Object.entries(h.old.markets).filter(([,m])=>m.trades).map(([name,m])=>`${esc(name)} ${show(m.net_bps/m.trades,1,' bps',true)}`).join(' · ')}`] : []),
    ...(h?.stays_out?.length ? [`Proven lesson: the engine stays out when the market is ${esc(h.stays_out.join(' · '))}`] : [])].join('<br>');
}
// Training and Demo each in their own words: "On" alone hid that a strategy can be on without any account that trades it
const now = r => { const n = r.results.demo?.accounts || 0; return `Training: ${r.training_said[0].toLowerCase()+r.training_said.slice(1)}${r.engine && !r.archived ? ` · Demo: ${r.demo ? n ? `${n} account${n>1?'s':''}` : 'on, no account' : 'off'}` : ''}`; };
// The front of a card, small: a picture of the strategy fits in here later
const face = (r, mark, word) => `<summary><b title="${esc(r.name)}">${esc(r.name)}</b><span class="ds-mark" data-mark="${mark}">${word}</span>${r.results ? `<span class="sm-state">Training ${r.training ? 'on' : 'off'}</span>
      <span class="sm-net">${r.results.demo?.trades ? `<b class="${r.results.demo.net<0?'neg':'pos'}">${show(r.results.demo.net,2,' $',true)}</b> ${show(r.results.demo.trades)} trades in Demo` : !r.engine || r.archived ? 'Not in Demo' : !r.demo ? 'Demo off' : r.results.demo?.accounts ? 'Demo on, no closed trades yet' : 'Demo on, no account now'}</span>` : `<span class="sm-state">${esc(r.kind!=='research' ? 'Saved, not built yet' : r.type)}</span>`}${picture(r.engine ? r.id : r.base || r.id)}</summary>`;
function card(r, d){
  const off = !d.can || !!d.error, desk = off || !d.local, s = r.source, waiting = !r.approved;
  return `<details class="sm-card" data-id="${esc(r.id)}" data-on="${r.training}"${open.has(r.id)?' open':''}>${face(r, waiting?'saved':'safe', waiting ? 'Not approved' : r.engine ? 'Engine' : 'Approved')}
    <p>${esc(r.description) || '<span class="muted">No description.</span>'}</p>
    <div class="sm-row">${flip(r,'training',off||r.archived||waiting&&!r.engine)}${button('reset-training',r.id,'Reset to default',off||r.archived||waiting&&!r.engine)}${r.engine ? flip(r,'demo',desk||r.archived||waiting)+`<span class="sm-now">${esc(r.demo_said)}</span>` : ''}</div>
    <p><small>Training tests this strategy from the next round when switched on. Default ${r.engine ? 'On' : 'Off'}. Allowed On or Off.</small></p>
    <p><small>${waiting && r.engine ? 'Training learns from it, and the account of its model may trade it. Only an account of its own in Demo waits for your approval.' : waiting ? 'It cannot be switched on until it is approved as it is now.' : r.engine ? esc(d.demo_note) : 'In Demo it follows the strategy it was copied from.'}</small></p>
    <p>${resultText(r)}</p>
    <p><small>${[`Version ${esc(r.version)}`, sourceLine(s), r.licence_ok ? `Licence confirmed: ${esc(r.licence_ok.licence)}` : '',
      r.exits.length ? `Exits: ${esc(r.exits.join(', '))}` : '', r.needs.length ? `Needs: ${esc(r.needs.join(', '))}` : '', values({...d.defaults,...r.parameters})].filter(Boolean).join(' · ')}</small></p>
    ${original(s)}
    ${waiting ? `<div class="sm-row"><label>Licence <input data-licence maxlength="200" value="${esc(s.licence)}" placeholder="What the script or its page says"${desk?' disabled':''}></label>${button('approve',r.id,'I confirm this licence and approve it',desk)}</div>` : ''}
    ${editor(r, off)}
    <div class="sm-row">${button('tune',r.id,'Settings to test')}${button('duplicate',r.id,'Duplicate',off)}${button(r.archived?'restore':'archive',r.id,r.archived?'Restore':'Archive',desk)}${button('export',r.id,'Export')}</div></details>`;
}
const sourceLine = s => `Source: ${link(s.url, s.author || s.url || 'not stated')}${s.kind==='engine'||s.kind==='copy' ? '' : ` · Licence: ${esc(s.licence || 'not stated')}`}`;
// a saved script or a researched strategy, as the plain text it is
const original = s => (s.text ? `<details><summary>The original script</summary><pre class="sm-code">${esc(s.text)}</pre></details>` : '')
  + (s.rules ? `<details><summary>The rules and the sources</summary><h5>Rules, restated in our own words</h5><ul class="ds-list">${s.rules.map(x=>`<li>${esc(x)}</li>`).join('')}</ul><h5>Sources</h5><ul class="ds-list">${[...s.sources.map(esc), ...s.links.map(x=>link(x))].map(x=>`<li>${x}</li>`).join('')}</ul></details>` : '');
const editor = (r, off) => `<details><summary>Edit name and description</summary><div class="sm-row"><input data-title maxlength="60" value="${esc(r.name)}" aria-label="Name"${off?' disabled':''}><textarea data-about maxlength="1000" rows="2" aria-label="Description"${off?' disabled':''}>${esc(r.description)}</textarea>${button('words',r.id,'Save',off)}</div></details>`;
function saved(r, d){
  const off = !d.can || !!d.error, desk = off || !d.local, own = r.kind!=='research';
  return `<details class="sm-card" data-id="${esc(r.id)}"${open.has(r.id)?' open':''}>${face(r, r.chosen_ms?'saved':'not_now', r.chosen_ms ? `Build this · ${day(r.chosen_ms)}` : own ? 'Saved' : 'Research')}
    <p><b>${esc(d.not_built)}</b> ${esc(r.description)}</p>${own ? `<p><small>${{pine:'Pine Script',python:'Python'}[r.kind]} · saved ${day(r.made_ms)} · ${sourceLine(r)}</small></p>` : ''}
    ${original(r)}${own ? editor(r, off) : ''}
    <div class="sm-row">${r.archived ? '' : r.chosen_ms ? button('unbuild',r.id,'Take Build this back',off) : button('build',r.id,'Build this',off)}${own ? button(r.archived?'restore':'archive',r.id,r.archived?'Restore':'Archive',desk) : ''}</div></details>`;
}

const DRAW = {
  Library(d){
    const all = [...d.rows,...d.scripts], here = all.filter(r=>!r.archived && !r.chosen_ms), chosen = d.scripts.filter(r=>r.chosen_ms && !r.archived), draw = r => ('engine' in r ? card : saved)(r, d);
    const shelves = {engine:here.filter(r=>r.engine), own:here.filter(r=>r.engine===false), scripts:here.filter(r=>r.kind==='pine'||r.kind==='python'), research:here.filter(r=>r.kind==='research'), archived:all.filter(r=>r.archived)};
    return `${chosen.length ? `<section class="ds-part"><h4>Chosen to build (${chosen.length})</h4><div class="sm-grid">${chosen.map(draw).join('')}</div></section>` : ''}<div class="sm-row" role="group" aria-label="Show">${Object.entries(SHELVES).map(([k,t])=>`<button type="button" class="btn" data-shelf="${k}" aria-pressed="${k===shelf}">${t} (${shelves[k].length})</button>`).join('')}</div>
      ${shelves[shelf].length ? `<div class="sm-grid">${shelves[shelf].map(draw).join('')}</div>` : `<p class="muted">${{own:'Nothing yet. Duplicate a strategy or import one.',scripts:'Nothing yet. Save one under Import/Export.',archived:'Nothing is archived.'}[shelf]||'Nothing here.'}</p>`}`;
  },
  'Import/Export'(d){
    const off = !d.can || !d.local || d.error ? ' disabled' : '';
    return `<section class="ds-part"><h4>Import</h4><p>Paste a script and give it a name. It is saved in the Library as plain text: never run and not translated. Press Build this there when a builder should make it. Compass JSON is one of the engine's own strategies with your settings.</p>
      <div class="sm-form"><label>What is it <select data-kind${off}><option value="pine">TradingView Pine Script</option><option value="python">Python (freqtrade strategy)</option><option value="json">Compass JSON</option></select></label>
      <label>Or open a file <input type="file" data-file accept=".json,.pine,.txt,.py"${off}></label>
      <label class="sm-wide">Script <textarea data-text rows="9" spellcheck="false" maxlength="${d.most_text}"${off}></textarea></label>
      <label>Name <input data-name maxlength="60" placeholder="Needed for a script"${off}></label><label>Link to the source <input data-url type="url" maxlength="500" placeholder="https://"${off}></label>
      <label>Author <input data-author maxlength="200"${off}></label><label>Licence <input data-paper maxlength="200" placeholder="What the page says"${off}></label></div>
      ${button('import','','Save in the Library',!!off)}</section>
    <section class="ds-part"><h4>Export</h4><div class="sm-row"><select data-export aria-label="Strategy to export">${d.rows.map(r=>`<option value="${esc(r.id)}">${esc(r.name)}</option>`).join('')}</select>${button('save-file','','Download JSON')}</div>
      <p><small>The file holds the engine strategy's name, settings, ranges to test, source and licence. No key and no trade is in it.</small></p></section>
    <section class="ds-part"><h4>Where to find strategies</h4><ul class="ds-list"><li>${link('https://www.tradingview.com/scripts/?script_type=strategies','TradingView strategies')} · only scripts marked open-source show their code. Copy the code and paste it above.</li>
      <li>${link('https://github.com/freqtrade/freqtrade-strategies','freqtrade-strategies')} · Python strategies on GitHub.</li><li>Our own ${d.scripts.filter(r=>r.kind==='research').length} researched strategies · in the Library under Research.</li></ul>
      <p><small>Every script has its own licence. You confirm it when you approve the built strategy for Training.</small></p></section>`;
  },
  Optimization(d){
    const rows = d.rows.filter(r=>!r.archived), r = rows.find(x=>x.id===picked) || rows[0];
    if(!r) return '<p class="muted">Every strategy is archived.</p>';
    const off = !d.can || d.error ? ' disabled' : '', p = {...d.defaults,...r.parameters}, last = d.rounds[0]?.strategies[r.base];
    return `<section class="ds-part"><h4>What the next round tests</h4><p>${show(d.next.tests)} settings wait, over ${d.next.strategies.length} strategies. A round tests at most ${show(d.next.budget)}${d.next.tests>d.next.budget ? `, so all of them take at least ${Math.ceil(d.next.tests/d.next.budget)} rounds` : ''}: first one per strategy, then the most promising and some new ones. A setting is used only when it beats both the plain strategy and no trade after costs, in the training weeks and again in the later check weeks.</p>
      ${d.next.tests ? bar(Math.min(1,d.next.budget/d.next.tests),'info') : ''}</section>
    <section class="ds-part" data-tune="${esc(r.id)}"><h4>Settings to test</h4><div class="sm-form"><label class="sm-wide">Strategy <select data-pick>${rows.map(x=>`<option value="${esc(x.id)}"${x===r?' selected':''}>${esc(x.name)}</option>`).join('')}</select></label>
      ${Object.entries(FILTER).map(([k,label])=>`<div><label>${label}<input data-p="${k}" type="number" min="0" max="1000000000000" step="any" value="${esc(p[k] ?? '')}" placeholder="${k==='max_range_bps'?'No limit':'0'}"${off}></label>
      <small>${FILTER_HELP[k]} Default ${esc(r.default_parameters[k] ?? 'No limit')}. Allowed 0 to 1,000,000,000,000${k==='max_range_bps'?' or blank for no limit':''}.</small>
      <label>Other values to try<input data-v="${k}" value="${esc((r.ranges[k]||[]).join(', '))}" placeholder="For example 5, 12"${off}></label>
      <small>Tests up to four comma-separated numbers from the same range, one at a time. Default ${esc(r.default_ranges[k]?.join(', ') || 'None')}.</small>
      <div>${button('reset-filter',k,'Reset to default',!!off)}</div></div>`).join('')}</div>
      <div class="sm-row">${button('settings',r.id,'Save',!!off)}${button('plain',r.id,'Reset all filters to default',!!off)}</div>
      <p><small>These filter the engine's own signals by the last hour's average minute. Your own setting is one more candidate: it has to win on the evidence like the others, and the plain strategy stays the yardstick. At most four values per field. Entry rules, exits, stops, size and leverage are not changed here.</small></p>
      <p>${last?.chosen ? `Latest round chose: ${esc(last.chosen.join('; ') || 'not chosen')}` : last ? `Latest round chose: ${values(last.parameters)} · exits ${esc(last.exits.join(', '))}` : 'No completed round has chosen a setting for it.'}</p></section>`;
  },
  Performance(d){
    const rows = d.rows.filter(r=>r.engine && !r.archived), most = Math.max(1,...rows.map(r=>Math.abs(r.results.demo?.net||0)));
    const demo = rows.map(r=>{ const x = r.results.demo; return `<tr><th scope="row">${esc(r.name)}</th>${x ? `<td class="${x.net<0?'neg':'pos'}">${show(x.net,2,' $',true)}${bar(Math.abs(x.net)/most, x.net<0?'bad':'ok')}</td><td>${show(x.trades)}</td><td>${x.trades ? show(x.wins/x.trades*100,0,'%')+bar(x.wins/x.trades,'info') : '—'}</td><td>${x.accounts}</td><td>${show(x.worst*100,1,'%')}</td>` : '<td colspan="5" class="muted">No account now</td>'}</tr>`; }).join('');
    const round = d.rounds[0], tests = rows.map(r=>{ const x = round?.strategies[r.id]; return `<tr><th scope="row">${esc(r.name)}</th>${x && num(x.result.trades) ? `<td class="${x.result.total_bps<0?'neg':'pos'}">${show(x.result.total_bps,0,' bps',true)}</td><td>${show(x.result.trades)}</td><td>${num(x.result.win_rate) ? show(x.result.win_rate*100,0,'%') : '—'}</td><td>${show(x.result.weekly_drawdown_bps,0,' bps')}</td><td>${show(x.reference.total_bps,0,' bps',true)}</td><td>${esc(x.status==='insufficient' ? 'Too few trades to judge' : x.status || '—')}</td>` : `<td colspan="6" class="muted">${esc(round?.excluded?.[r.id] || 'Not in this round')}</td>`}</tr>`; }).join('');
    return `<p><button type="button" class="btn" data-share-settings="results">Share what worked</button></p><section class="ds-part"><h4>Demo, the accounts on the board now</h4><div class="sm-scroll"><table><thead><tr><th>Strategy</th><th>Closed result</th><th>Closed trades</th><th>Won</th><th>Accounts</th><th>Worst account drop, open positions included</th></tr></thead><tbody>${demo}</tbody></table></div>
      <p><small>${d.no_demo ? esc(d.no_demo)+' ' : ''}Count, won and result are closed trades only. The worst drop is of the whole account and includes open positions, so it can move while the others do not. Paper trades with pretend money. Accounts where a model picks among strategies are not split here.</small></p></section>
    <section class="ds-part"><h4>Latest completed round, on weeks it was not tuned on</h4>${round ? `<div class="sm-scroll"><table><thead><tr><th>Strategy</th><th>Result after costs</th><th>Trades</th><th>Won</th><th>Worst weekly fall</th><th>Plain strategy</th><th>Verdict</th></tr></thead><tbody>${tests}</tbody></table></div>` : ''}
      <p><small>${round ? `Round ${esc(round.round_id.slice(0,8))}, ${day(round.window[0])} to ${day(round.window[1])}. Simulated, without leverage.` : 'No completed round is recorded yet, so there are no results to show.'}${d.unreadable ? ` ${d.unreadable} round record${d.unreadable>1?'s':''} could not be read.` : ''}</small></p></section>`;
  },
  'Model Selection'(d){
    const label = id => d.rows.find(r=>r.id===id)?.name || id, list = names => names.length ? names.map(n=>`<span class="sm-chip">${esc(label(n))}</span>`).join('') : '<span class="muted">none</span>';
    return `<section class="ds-part"><h4>How the choice is made</h4><p>One LightGBM model per round. For every signal it predicts the result of each allowed strategy, setting and exit together, and takes the best one that is expected to earn more than it costs. A strategy that is off is not in the next round's model.</p></section>
    <section class="ds-part"><h4>Next-round options</h4>${[
      ['hmm','Bitcoin market regimes (HMM)','Trains a second model with two Bitcoin market-regime inputs for comparison.'],
      ['claude','Claude strategy ideas','When on, the next training sends strategy rules and settings, past ideas and outcomes, and backtest summaries by market to Anthropic through your Claude subscription.']
    ].map(([key,title,help])=>`<p><b>${title}</b><br><small>${help} Default ${d.training_defaults[key]?'On':'Off'}. Allowed On or Off.</small></p>
        <div class="sm-row">${button('toggle-option',key,d[key]?'Turn off':'Turn on',!d.can)}${button('reset-option',key,'Reset to default',!d.can)}</div>`).join('')}
      <p>Changes take effect with the next training round.</p></section>
    <section class="ds-part"><h4>Next round</h4><div class="sm-chips">${list(d.next.strategies)}</div>${d.open?.damaged ? `<h4>Open round ${esc(d.open.round_id.slice(0,8))}</h4><p class="neg"><b>The strategies it froze are missing or were changed, so it will stop when it goes on.</b></p>` : d.open ? `<h4>Open round ${esc(d.open.round_id.slice(0,8))}</h4><div class="sm-chips">${list(Object.keys(d.open.strategies))}</div><p><small>${d.open.own_choice ? 'Frozen when it started.' : 'It started before strategies could be chosen, so it uses all of them.'} A pause or resume keeps this list.</small></p>` : ''}</section>
    ${d.rounds.map((r,i)=>`<section class="ds-part"><h4>${i ? 'Earlier' : 'Latest'} round ${esc(r.round_id.slice(0,8))} · completed ${day(r.completed_ms)}</h4><p><b>${esc({improvement:'Better than the plain strategies',regression:'Worse than the plain strategies'}[r.verdict]||'Not enough evidence')}</b> · model ${show(r.model.net_bps,0,' bps',true)} in ${show(r.model.trades)} trades, plain strategies ${show(r.reference.net_bps,0,' bps',true)} in ${show(r.reference.trades)} · ${day(r.window[0])} to ${day(r.window[1])}, weeks it was not trained on</p>
      <details><summary>Strategies, settings and exits it may choose (${Object.keys(r.strategies).length})</summary><ul class="ds-list">${Object.entries(r.strategies).map(([n,s])=>`<li><b>${esc(label(n))}</b> · ${values(s.parameters)} · exits ${esc(s.exits.join(', '))}</li>`).join('')}${Object.entries(r.excluded).map(([n,why])=>`<li><b>${esc(label(n))}</b> · left out: ${esc(why)}</li>`).join('')}</ul></details></section>`).join('') || '<section class="ds-part"><p>No completed round is recorded here, so there is no model to show.</p></section>'}
    <section class="ds-part"><h4>Put one model on Live</h4><div data-ways></div></section>
    <section class="ds-part"><h4>Live</h4><p>Nothing here puts a strategy on Live. Only Put on Live does, with your typed approval. Switching a strategy off for Demo also stops its new entries on Live when Live copies a Demo account or runs a Compass round model. A saved LightGBM model or a plain Start on Live does not follow that switch. <a href="/training#saved-live-models">Saved models for Live</a>.</p></section>`;
  }};

async function readPictures(){ if(!Object.keys(pictures).length) pictures = await fetch('/strategy-pictures.json').then(r=>r.json()).catch(()=>({})); }
async function read(){
  const r = await fetch(URL_, {cache:'no-store'}), d = await r.json();
  if(!r.ok) throw new Error(d.message || 'HTTP '+r.status);
  return d;
}
async function draw(el){
  let d;
  try{ [d] = await Promise.all([read(), readPictures()]); }catch(e){ el.innerHTML = `<p role="status">The strategies could not be read: ${esc(e.message)}</p>`; return; }
  const render = () => {   // el twice: what was typed is saved or left behind, only the focus and the open parts stay
    window.deskRedraw(el, `<div class="sm-tabs" role="tablist" aria-label="Strategy Engine">${TABS.map(t=>`<button type="button" role="tab" aria-selected="${t===tab}" tabindex="${t===tab ? 0 : -1}" data-tab="${t}">${t}</button>`).join('')}</div>
      ${d.error ? `<p class="neg"><b>${esc(d.error)}</b> Until then no new round starts and Demo opens nothing new.</p>${button('restart','','Start again from the engine\'s own list',!d.can||!d.local)}` : ''}${d.can && !d.local ? '<p><small>From this device, after the PIN: the Training switch, settings to test, names, copies and Build this. The rest only on the desk PC itself.</small></p>' : ''}<div class="sm-page" role="tabpanel">${DRAW[tab](d)}</div>`, el);
    window.deskLiveWays(el.querySelector('[data-ways]'));
  };
  const tell = text => window.deskNote(text, true);
  const post = async (body, then) => {
    if(el.dataset.sending) return;   // not disabled: that would throw the keyboard focus away
    el.dataset.sending = 1;
    const r = await window.deskSend({...body, seen:d.seen}, URL_);
    delete el.dataset.sending;
    if(!r.ok) return tell(r.message);
    then?.();
    await draw(el);
    window.deskNote(r.message);
  };
  // Demo's switch, and the archive that switches it too, can stop or start Live's new trades. Live is looked at again at this moment.
  const sure = async (id, field) => {
    try{ const r = (await read()).rows.find(x=>x.id===id); return !r?.[field] || confirm(r[field]); }
    catch(e){ tell(`Nothing was changed. What Live trades now could not be read: ${e.message}`); return false; }
  };
  const download = async id => {
    const r = await fetch(`${URL_}?export=${encodeURIComponent(id)}`, {cache:'no-store'});
    if(!r.ok) return tell('This strategy could not be exported.');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(await r.blob()); a.download = `strategy-${id}.json`; a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href), 10000);
    window.deskNote('Exported: look in your downloads.');
  };
  render();
  el.onchange = async e => {
    const t = e.target;
    if(t.dataset.flip){
      const on = t.checked;
      t.checked = !on;   // it moves only once the change is saved
      if(t.dataset.flip!=='demo' || await sure(t.dataset.id, 'ask')) await post({action:t.dataset.flip, id:t.dataset.id, on});
    }
    else if('pick' in t.dataset){ picked = t.value; render(); }
    else if('file' in t.dataset && t.files[0]){
      if(t.files[0].size > d.most_text*4) return tell('This file is too large for a strategy.');
      el.querySelector('[data-text]').value = await t.files[0].text();
      el.querySelector('[data-kind]').value = {json:'json',py:'python'}[t.files[0].name.split('.').pop().toLowerCase()] || 'pine';
    }
  };
  el.onkeydown = e => {   // the arrow keys, as on the Training page's own tabs
    if(!e.target.dataset?.tab) return;
    const n = TABS.length, i = TABS.indexOf(tab), to = {ArrowRight:(i+1)%n, ArrowLeft:(i+n-1)%n, Home:0, End:n-1}[e.key];
    if(to!==undefined){ e.preventDefault(); el.querySelector(`[data-tab="${TABS[to]}"]`).click(); }
  };
  el.onclick = async e => {
    const b = e.target.closest('button');
    if(!b || b.disabled) return;
    if(b.dataset.tab){ tab = b.dataset.tab; render(); el.querySelector(`[data-tab="${tab}"]`).focus(); return; }
    if(b.dataset.shelf){ shelf = b.dataset.shelf; render(); return; }
    const id = b.dataset.id, at = b.closest('.sm-card'), from = name => el.querySelector(`[data-${name}]`)?.value;
    switch(b.dataset.do){
      case 'restart': return confirm('Start again? Every engine strategy goes back to its own default, and copies, imports and saved scripts have to be made again. Every Demo switch goes back to on. That can start new trades on Live too, when Live copies a Demo account or runs a Compass model.') ? post({action:'restart'}) : undefined;
      case 'archive': case 'restore': return await sure(id, 'ask_archive') ? post({action:b.dataset.do, id}) : undefined;
      case 'build': case 'unbuild': return post({action:'build', id, on:b.dataset.do==='build'});
      case 'duplicate': return post({action:'duplicate', id}, ()=>{ shelf = 'own'; });
      case 'approve': return post({action:'approve', id, licence:at.querySelector('[data-licence]').value});
      case 'words': return post({action:'edit', id, fields:{title:at.querySelector('[data-title]').value, description:at.querySelector('[data-about]').value}});
      case 'tune': tab = 'Optimization'; picked = id; render(); return;
      case 'export': return download(id);
      case 'save-file': return download(from('export'));
      case 'reset-training': return post({action:'training', id, on:d.rows.find(r=>r.id===id).engine});
      case 'toggle-option': return post({action:id, on:!d[id]});
      case 'reset-option': return post({action:id, reset:true});
      case 'reset-filter': {
        const editor = b.closest('[data-tune]'), strategy = d.rows.find(r=>r.id===editor.dataset.tune);
        editor.querySelector('[data-p='+JSON.stringify(id)+']').value = strategy.default_parameters[id] ?? '';
        editor.querySelector('[data-v='+JSON.stringify(id)+']').value = (strategy.default_ranges[id] || []).join(', ');
        window.deskNote('Default filled in, press Save');
        return;
      }
      case 'plain': return post({action:'edit', id, fields:{parameters:null, ranges:null}});
      case 'settings': {
        const read = text => text.trim()==='' ? null : Number(text), parameters = {}, ranges = {};
        for(const k of Object.keys(FILTER)){
          const v = read(from('p='+JSON.stringify(k)) ?? '');
          parameters[k] = v===null && k!=='max_range_bps' ? 0 : v;
          ranges[k] = (from('v='+JSON.stringify(k)) ?? '').split(/[,;]/).map(read).filter(v=>v!==null);
        }
        if([...Object.values(parameters), ...Object.values(ranges).flat()].some(v=>v!==null && !Number.isFinite(v))) return tell('Use plain numbers, with a comma between values.');
        return post({action:'edit', id, fields:{parameters, ranges}});
      }
      case 'import':
        if(!from('text').trim()) return tell('Paste a script first, or open a file.');
        if(from('kind')!=='json' && !from('name').trim()) return tell('Give the script a name first.');
        return post({action:'import', kind:from('kind'), text:from('text'), title:from('name')||null, url:from('url')||null, author:from('author')||null, licence:from('paper')||null}, ()=>{ tab = 'Library'; shelf = from('kind')==='json' ? 'own' : 'scripts'; });
    }
  };
}
// Show the Live model options and require typed confirmation to save a choice.
const WAYS = {selector:['One model, the selector picks the strategy','For every signal the model compares the strategies and takes the one it expects most of.'],
  all:['One model, all its strategies','The model judges every signal of all its strategies and takes each one it expects to earn on. One position per coin.']};
const wayCard = w => `<details class="sm-card" data-id="live ${esc(w.name)}" data-on="${!w.off}"${open.has('live '+w.name)?' open':''}><summary><b>${esc(w.shown||w.name)}</b><span class="ds-mark" data-mark="${w.off?'not_now':w.warning?'saved':'safe'}">${w.off?'Not now':w.warning?'With a warning':'Passed the paper bar'}</span></summary>
    <p>Trades: ${esc(w.strategies.join(', ')) || 'not recorded'}<br>Exits: ${esc(w.exits)}<br>Coins: ${esc(w.coins?.length ? `${w.coins.length}, as in Demo: ${w.coins.join(', ')}` : "the coins of Live's own scan")}${w.leverage ? `<br>Leverage: ${esc(w.leverage)}x` : ''}</p>
    ${w.off ? `<p class="neg">${esc(w.off)}</p>` : w.warning ? `<p>${esc(w.warning)}</p>` : ''}</details>
    ${w.off ? '' : `<div class="sm-row">${w.model ? `<a class="btn" href="/training?live_model=${encodeURIComponent(w.model)}#saved-live-models">Put on Live</a>` : window.putLive ? `<button type="button" class="btn" data-way="${esc(w.account)}">Put on Live</button>` : `<a class="btn" href="/#account/${encodeURIComponent(w.account)}">Put on Live, on Home</a>`}</div>`}`;
// Estimate the account impact if every open position stops at once.
window.deskWorstCase = (lev, most) => { const lost = num(lev) && num(most) ? 8*lev/3*most*.064 : null;
  return `Worst case: ${lost===null ? 'every open position is stopped at once' : `all ${most} positions stopped at once cost about ${Math.round(lost)}% of the account`}, more when a price jumps. The daily loss limit only stops new entries, it closes nothing.`; };
window.deskLiveWays = async el => {
  if(!el) return;
  el.innerHTML = '<p class="muted">Reading what Live can run now…</p>';
  let ways, token = document.querySelector('meta[name="desk-token"]')?.content;
  try{ const r = await fetch('/api/live/ways', {cache:'no-store'}), d = await r.json(); if(!r.ok) throw new Error(d.message || 'HTTP '+r.status); ways = d.ways; }
  catch(e){ el.innerHTML = `<p role="status">${esc(e.message)}</p>`; return; }
  el.innerHTML = Object.entries(WAYS).map(([way,[title,said]])=>{ const list = ways.filter(w=>w.way===way);
    return `<h5>${title}</h5><p><small>${said}</small></p>${list.map(wayCard).join('') || `<p class="muted">Demo has none now.${way==='all' ? ' It makes this one only when you ask.' : ''}</p>${way==='all' && token ? '<button type="button" class="btn" data-make>Make this account in Demo</button>' : ''}`}`; }).join('');
  el.onclick = async e => {
    const b = e.target.closest('[data-way],[data-make]'); if(!b) return;
    if(b.dataset.way) return window.putLive(b.dataset.way);
    b.disabled = true;
    const said = await fetch('/api/demo/account/all', {method:'POST', headers:{'Content-Type':'application/json','X-Desk-Token':token}, body:'{}'}).then(r=>r.json()).then(j=>j.message).catch(()=>'The dashboard window cannot be reached.');
    b.insertAdjacentHTML('afterend', `<p role="status">${esc(said)}</p>`);
  };
};
window.deskStrategies = el => {
  if(!el) return;
  el.addEventListener('toggle', e => { const id = e.target.dataset?.id; if(id) e.target.open ? open.add(id) : open.delete(id); }, true);   // a card stays open when the list is drawn again
  draw(el);
};

const css = document.createElement('style');
css.textContent = `.sm-tabs{display:flex;gap:4px;overflow-x:auto;margin:14px 0 4px;border-bottom:1px solid var(--line)}
.sm-tabs button{flex:none;min-height:40px;padding:6px 14px;border:0;border-bottom:3px solid transparent;background:none;color:var(--muted);font:600 15px/1.2 var(--sans);cursor:pointer;transition:color .2s,border-color .2s}
.sm-tabs button[aria-selected=true]{color:#fff;border-color:var(--accent)}.sm-tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.sm-page{animation:sm-in .35s ease-out}@keyframes sm-in{from{opacity:0;transform:translateY(8px)}}
.sm-card{margin:10px 0;padding:10px 14px;border:1px solid var(--line);border-radius:12px;background:var(--panel2)}.sm-card>summary{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;min-height:32px;cursor:pointer}
.sm-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,250px),1fr));gap:12px;margin:12px 0}.sm-grid>.sm-card{margin:0;padding:14px 16px}.sm-grid>.sm-card[open]{grid-column:1/-1}.sm-grid>.sm-card:not([open]):hover{border-color:var(--accent)}
.sm-grid>.sm-card:not([open]){padding:12px 14px}.sm-grid>.sm-card:not([open])>summary{display:grid;grid-template-columns:9px auto minmax(0,1fr);align-items:center;gap:4px 8px;font-size:13px;line-height:1.35}.sm-grid>.sm-card:not([open])>summary>b{font-size:16px}.sm-grid>.sm-card:not([open])>summary>.ds-mark{padding:0 8px}.sm-grid>.sm-card:not([open])>summary>.sm-pic{grid-column:1/-1;margin:0}.sm-grid>.sm-card:not([open]) figcaption,.sm-card[open] .sm-brief{display:none}.sm-brief{display:block;margin-top:4px;color:var(--text);font-size:13px;line-height:1.35}.sm-grid>.sm-card:not([open])>summary>b{grid-column:2/-1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.sm-grid>.sm-card:not([open])>summary>.ds-mark{grid-column:1/3}.sm-grid>.sm-card:not([open])>summary>.sm-state{margin:0}.sm-grid>.sm-card:not([open])>summary>.sm-net{grid-column:1/-1}.sm-net{color:var(--muted);font-size:14px}.sm-net b{font-size:15px;font-variant-numeric:tabular-nums}
.sm-card>summary::before{content:"";width:9px;height:9px;border-radius:50%;background:var(--muted)}.sm-card[data-on=true]>summary::before{background:var(--ok)}
.sm-pic{flex:0 0 100%;min-width:0;display:flex;flex-wrap:wrap;gap:0 20px;margin:4px 0 2px}.sm-pic figcaption{flex:1 1 260px;min-width:0}.sm-pic .sm-brief{flex:0 0 100%}.sm-pic svg{display:block;flex:1 1 280px;min-width:0;max-width:760px;height:auto;border-radius:8px;background:var(--panel)}.sm-pic :is(line,path){fill:none;stroke-width:1.4}.sm-pic .up{fill:var(--ok);stroke:var(--ok);opacity:.75}.sm-pic .down{fill:var(--bad);stroke:var(--bad);opacity:.75}.sm-pic g>line{stroke-width:.8}.sm-pic g>rect{stroke:none}
.sm-pic path.halt{stroke:var(--bad);stroke-width:1.6;stroke-dasharray:4 3}.sm-pic path.deal{stroke:#fff;stroke-width:1;stroke-dasharray:2 3}.sm-pic circle.in{fill:#fff;stroke:var(--panel)}.sm-pic rect.out{fill:var(--warn);stroke:var(--panel)}.sm-pic .cut{stroke:var(--line)}.sm-pic .mark{stroke:var(--warn);stroke-dasharray:3 3;stroke-width:.9}.sm-pic .bar{fill:var(--accent);opacity:.6}
.sm-key{display:flex;flex-wrap:wrap;align-items:center;gap:2px 12px;margin:4px 0 2px;color:var(--text);font-size:14px;line-height:1.5}.sm-pic small{display:block;line-height:1.4}.sm-key i{display:inline-block;vertical-align:middle;width:12px;height:3px;margin-right:4px;border-radius:2px;background:var(--c)}.sm-key i.in,.sm-key i.out{width:8px;height:8px;background:#fff;border-radius:50%}.sm-key i.out{background:var(--warn);border-radius:0}.sm-key i.halt{background:var(--bad)}
.sm-now{color:var(--muted);font-size:14px}
.sm-state{margin-left:auto;color:var(--muted);font-size:14px}.sm-card h5,.ds-part h5{margin:12px 0 2px;font:600 14px/1.3 var(--sans)}.sm-card p{margin:8px 0;overflow-wrap:anywhere}.sm-card small,.ds-part small{color:var(--muted);font-size:13px}
.sm-row{display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px;margin:10px 0}.sm-row .btn[aria-pressed=true]{border-color:var(--accent);color:#fff}
.sm-row input:not([type=checkbox]),.sm-row select,.sm-row textarea,.sm-form input,.sm-form select,.sm-form textarea{min-width:0;min-height:36px;padding:4px 10px;border:1px solid var(--g-edge-hi);border-radius:8px;background:var(--panel);color:var(--text);font:inherit}
.sm-row textarea{flex:1 1 260px}.sm-row input,.sm-row select{max-width:100%}.sm-form{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:10px 14px;margin:10px 0}.sm-form label{display:grid;gap:4px;align-content:start}.sm-form .sm-wide{grid-column:1/-1}.sm-form textarea{font:14px/1.5 ui-monospace,Consolas,monospace;resize:vertical}
.sm-switch{position:relative;display:inline-flex;align-items:center;gap:8px;min-height:36px;cursor:pointer}.sm-switch input{position:absolute;width:54px;height:32px;min-width:0;min-height:0;margin:0;opacity:0;cursor:pointer}.sm-switch i{position:relative;width:54px;height:32px;border-radius:999px;background:var(--g-edge-hi);transition:background .2s}.sm-switch i::after{content:"";position:absolute;top:4px;left:4px;width:24px;height:24px;border-radius:50%;background:#fff;transition:transform .2s}
.sm-switch input:checked+i{background:#16a34a}.sm-switch input:checked+i::after{transform:translateX(22px)}.sm-switch input:focus-visible+i{outline:2px solid var(--accent);outline-offset:2px}.sm-switch input:disabled+i{opacity:.45}
@media(max-width:700px){.sm-switch{min-height:44px}.sm-scroll :is(th,td){padding:8px 6px}}
.sm-scroll{overflow-x:auto}.sm-scroll table{width:100%;border-collapse:collapse;font-size:14px}.sm-scroll th,.sm-scroll td{padding:8px 10px;border-top:1px solid var(--line);text-align:left;white-space:nowrap}.sm-scroll thead th{border-top:0;color:var(--muted);font-weight:600}
.sm-bar{display:block;width:110px;height:5px;margin-top:4px;border-radius:8px;background:var(--line);overflow:hidden}.sm-bar i{display:block;height:100%;width:var(--w);border-radius:8px;background:var(--accent);}.sm-bar[data-tone=ok] i{background:var(--ok)}.sm-bar[data-tone=bad] i{background:var(--bad)}
.sm-chips{display:flex;flex-wrap:wrap;gap:6px}.sm-chip{padding:3px 12px;border:1px solid var(--accent);border-radius:8px;font-size:14px}.sm-code{max-height:260px;margin:6px 0;padding:10px;border-radius:8px;background:var(--panel);overflow:auto;font:13px/1.5 ui-monospace,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}`;
document.head.append(css);
})();
