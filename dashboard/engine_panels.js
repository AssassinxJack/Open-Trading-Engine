// what the panels of Home show of the One Engine (dashboard/engine_view.py), and which pages belong to each panel.
// Read when Home opens and when a panel opens; nothing here asks again by itself, and nothing here changes anything.
(function(){
'use strict';
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const known = v => typeof v==='number' && Number.isFinite(v);
// The one place that says whether something may be green, for cards, panels and the live sources (data_sources.js):
// the last read answered, nothing is old, everything needed could be read, and the figures agree.
window.deskGreen = ({failed, old, unread, differs}) => !failed && !old && !unread && !differs;
const judged = (facts, said) => [window.deskGreen(facts) ? 'working' : 'paused', said];
const ASSUMED = 'Costs are assumed, not measured on your account.';
const UNREAD = 'Could not be read', FAILURE = UNREAD+' now';
const num = (v, digits=0, unit='', sign=false) => known(v) ? `${sign && v>0 ? '+' : ''}${v.toLocaleString('en-US',{maximumFractionDigits:digits,minimumFractionDigits:digits})}${unit}` : UNREAD;
const usd = v => known(v) ? `${v<0?'-':v>0?'+':''}$${num(Math.abs(v),2)}` : UNREAD;
const pct = (v, digits=1) => known(v) ? num(100*v,digits,'%') : UNREAD;
const when = ms => new Date(ms).toLocaleString('en-GB',{day:'numeric',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit'});
const month = text => new Date(text+'-01T00:00Z').toLocaleDateString('en-GB',{month:'short',year:'numeric',timeZone:'UTC'});
const period = w => `${month(new Date(w[0]).toISOString().slice(0,7))} to ${month(new Date(w[1]-1).toISOString().slice(0,7))}`;
const words = id => String(id ?? 'unknown').replaceAll('_',' ');
const fact = (name, value, note='') => `<div><dt>${esc(name)}</dt><dd>${esc(value)}</dd>${note ? `<small>${esc(note)}</small>` : ''}</div>`;
const facts = (...rows) => `<dl class="work-cards">${rows.join('')}</dl>`;
const part = (title, html, open=true) => `<details class="ep-part"${open?' open':''}><summary>${esc(title)}</summary>${html}</details>`;
const list = rows => `<ul>${rows.map(x=>`<li>${x}</li>`).join('')}</ul>`;
const table = (head, rows) => `<div class="ep-scroll"><table><thead><tr>${head.map(x=>`<th scope="col">${esc(x)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((x,i)=>i ? `<td>${esc(x)}</td>` : `<th scope="row">${esc(x)}</th>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const NONE = '<p>No training round of this engine has finished yet, so there is nothing to show here.</p>';
const LEVEL = {proven:'Proven: earned after costs on months it was not chosen on, by more than luck.', 'proven together':'Proven together: only as a group, and only traded as a group.',
  'best, not proven':'Best, not proven: the best of what was tried. It can be luck.'};
const scope = x => `${x.scope.market}, ${x.scope.coins}`;
const params = x => Object.entries(x.params).map(([k,v])=>`${words(k)} ${v}`).join(', ') || 'no numbers to set';
const levels = lines => Object.keys(LEVEL).map(level=>[level,lines.filter(x=>x?.level===level).length]).filter(x=>x[1]).map(([level,n])=>`${n} ${level}`).join(', ');
const hour = ms => new Date(ms).toLocaleTimeString('en-GB',{hour:'2-digit',minute:'2-digit',hour12:false});
const shortDay = ms => new Date(ms).toLocaleDateString('en-GB',{day:'numeric',month:'short',...(new Date(ms).getFullYear()===new Date(Date.now()).getFullYear()?{}:{year:'numeric'})});
const old = (ms, hours) => Date.now()-ms > hours*3_600_000;
const roundOld = r => old(r.reported_ms, 7*24);
const unread = section => `<p>${esc(section)} could not be read.</p>`;
const badRows = rows => rows.map((row,i)=>row===null ? unread(`Row ${i+1}`) : '').join('');
const roundLine = r => `<p class="ep-round">${r.completed_ms?'Last round':'Round report'}${roundOld(r)?', old':''} · ${when(r.reported_ms)}.</p>`;
const roundPanel = (d, draw) => d.unreadable_rounds.map(id=>unread(`Completion of round ${id}`)).join('')
  + (d.round ? roundLine(d.round)+draw(d.round) : d.unreadable_rounds.length ? '' : NONE);
const NO_CHAMPION = '<p>No champion of this engine yet.</p>';
const policyPanel = (d, draw) => d.champion_unreadable ? unread('The Demo champion')
  : !d.champion ? NO_CHAMPION : !d.demo_policy ? unread('The published Demo policy')
  : `<p class="ep-round">Demo policy published ${when(d.champion.since_ms)}.</p>`+draw(d.demo_policy);
// The last round's own model, apart from what trades in Demo. Not when they are the same.
const apart = (d, draw) => d.round && d.champion?.round_id===d.round.round_id ? ''
  : `<section class="ep-apart"><h4>${!(d.round?.exam?.verdict?.champion==='challenger' && misfit(d.round.exam)) && !differs(d.round?.exam) && outcome(d.round) || 'Last round'}: its own model, not the one in Demo</h4>${roundPanel(d,draw)}</section>`;
const DECISION_STATUS = {no_journal:'The Demo champion has no decision journal yet.', no_decisions:'The Demo journal has no decisions yet.', unreadable:'The Demo decisions could not be read.'};
const decisionTime = x => `${old(x.hour_ms,2)?'Old · ':''}${when(x.hour_ms)}`;
const decided = (d, draw) => d.champion_unreadable ? unread('The Demo champion')
  : !d.decisions ? NO_CHAMPION : d.decisions.state!=='decisions' ? `<p>${DECISION_STATUS[d.decisions.state]}</p>`
  : (d.decisions.unreadable_rows ? unread('Some decision rows') : '')+draw(d.decisions);
const costOld = c => c.made && old(Date.parse(c.made.replace(' ','T')), 14*24);
const verdictWords = {challenger:'Last round, won', incumbent:'Last round, did not win', null:'No eligible champion'};
const outcome = r => r?.completed_ms && r.exam?.verdict ? (roundOld(r) ? `Old round, ${shortDay(r.reported_ms)}: ` : '')+verdictWords[r.exam.verdict.champion] : '';
const dayCell = v => v===null ? 'No data used' : /^\d{4}-\d{2}-\d{2}$/.test(v) && !Number.isNaN(Date.parse(v)) && new Date(v).toISOString().slice(0,10)===v ? v : UNREAD;
const lineCount = lines => lines && lines.every(Boolean) ? num(lines.length) : UNREAD;
const examMonths = e => {
  if(!e.window) return [...new Set(Object.values(e.arms||{}).flatMap(a=>Object.keys(a?.by_month||{})))].filter(m=>/^\d{4}-(0[1-9]|1[0-2])$/.test(m)).sort();
  const first = new Date(e.window[0]);
  return Array.from({length:12},(_,i)=>new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth()+i,1)).toISOString().slice(0,7));
};
const armName = k => ({challenger:'New model', incumbent:'Old champion', fixed:'Never changed'})[k] || k;
const DIFFERS = 'The figures of this report do not agree', differs = e => e?.agrees===false;   // engine_view.fits
const misfit = e => differs(e) ? `<p role="status"><b>${DIFFERS}.</b> The months, the late closes, the totals and the verdict do not fit together.</p>` : incompleteExam(e) ? '<p role="status"><b>Not confirmed.</b> Not every month, total and gate of this report could be read.</p>' : '';
const incompleteExam = e => typeof e?.agrees!=='boolean' || !e.window || !e.label || !e.verdict?.gates || e.verdict.gates.includes(null) || !e.arms?.challenger?.total
  || Object.values(e.arms).some(a=>!a?.total || !a.closed_after_the_year || examMonths(e).some(m=>!a.by_month?.[m]));
function bars(leans){
  if(!leans) return unread('Input importance');
  const lean = leans.filter(Boolean), most = Math.max(...lean.map(x=>x.share),1e-9);
  return badRows(leans)+(lean.length ? `<h4>Most used in training</h4><ol class="ep-bars">${lean.slice(0,25).map(x=>`<li><span>${esc(words(x.input))}${x.rising?' <em>rose with the date</em>':''}</span><b>${pct(x.share)}</b><i style="--w:${(100*x.share/most).toFixed(1)}%"></i></li>`).join('')}</ol>` : leans.length ? '' : '<p>No model was taught, so no input was used.</p>');
}
const entryAt = t => t===null ? 'No entry' : known(t) ? `Above ${num(t,1,' bps')}` : t==='expected costs' ? 'At least expected costs, and above zero' : UNREAD;
const exitRules = lines => !lines ? unread('The exits') : !lines.length ? '<p>No exits: the list is empty.</p>'
  : badRows(lines)+lines.filter(Boolean).map(x=>`<details class="ep-line"><summary><b>${esc(words(x.strategy))}</b><small>${esc(words(x.exit))}</small></summary>
      ${facts(fact('First stop',x.stop),...(x.own_exit ? [fact('Exit','Uses the rule’s own code')] : [fact('Target',x.target??'none'),fact('Following stop',x.trail??'none'),fact('Longest time',`${x.hold} hours`),fact('Leaves on its own signal',x.leave?'yes':'no')]))}</details>`).join('')+'<p><small>DATR is the coin’s usual daily move, C the price, both at entry.</small></p>';
// What an exam and its verdict must pass before anything of it is green, on a card or in a panel
const examFacts = (d, r) => ({old:roundOld(r), unread:incompleteExam(r.exam) || d.unreadable_rounds.length, differs:differs(r.exam)});
function shownRules(lines){
  if(!lines) return unread('The list');
  if(!lines.length) return '<p>No rules on this list.</p>';
  return badRows(lines)+Object.entries(LEVEL).map(([level,said])=>{
    const rows = lines.filter(x=>x?.level===level);
    return rows.length ? `<h4>${rows.length} ${esc(level)}</h4><p><small>${esc(said)}</small></p>${rows.map(x=>`<details class="ep-line"><summary><b>${esc(words(x.strategy))}</b><small>${esc(scope(x))}</small></summary><p>${esc(x.name)}</p>${facts(fact('Setting',params(x)),fact('Exit',words(x.exit)),fact('Family',x.family),x.judged_in ? fact('Judged in',x.judged_in) : '',known(x.luck) ? fact('Luck alone reaches this in',x.luck>0 && x.luck<.0001 ? 'under 0.01% of draws' : num(x.luck*100,2,'% of draws')) : '',fact('Direction',{both:'long and short',long:'long only',short:'short only'}[x.side]))}</details>`).join('')}` : '';
  }).join('');
}

const BODY = {
  strategy: () => `${part('All strategies the training tests','<div data-catalog><p>Reading the list…</p></div>',false)}<p><b>This engine tests the whole list</b>, whatever the Training switches and "settings to test" under Settings say: those belong to the older kind of round. One switch there does count: a strategy you switch off for Demo is left out by this engine's model too, from the next round.</p>`,
  approved: d => policyPanel(d, p => '<p>These are the rules the published Demo policy allows.</p>'+shownRules(p.lines))+apart(d, r => shownRules(r.lines)),
  costs: d => { const c = d.costs, coins = Object.entries(c.half_spread_bps||{});
    return `<p>${c.starter ? `<b>${ASSUMED}</b> ${esc(c.starter)} Your own Live trading replaces them, coin by coin.` : 'Recorded OKX costs.'} A training round keeps its own copy.</p>${facts(fact('Fee per order, market',num(c.fee_taker_bps,1,' bps')),fact('Fee per order, limit',num(c.fee_maker_bps,1,' bps')),
      fact('Order books read',num(c.books_read)),fact('Own Live fills used',num(c.live_fills)),fact('Coins with their own spread',c.half_spread_bps && coins.every(([,v])=>known(v)) ? num(coins.length) : UNREAD),
      fact(c.starter ? 'Made' : 'Measured',c.made ? (costOld(c) ? 'Old · ' : '')+c.made : UNREAD))}
      ${coins.length ? part('Half the spread per coin',`<label class="ep-find">Find a coin <input type="search" data-find></label>${table(['Coin','bps'],coins.map(([k,v])=>[k,num(v,2)]))}`,false) : ''}
      ${roundPanel(d, r => (r.costs.starter ? '<p><b>'+ASSUMED+'</b></p>' : '')+facts(fact(r.costs.starter ? 'Round costs assumed' : known(r.costs.books_read) ? 'Round costs measured' : 'Round costs unavailable',r.costs.made||UNREAD),fact('Market fee',num(r.costs.fee_taker_bps,1,' bps')),fact('Own fills',num(r.costs.live_fills))))}`; },
  chosen: d => decided(d, x => `${facts(fact('Newest hour in Demo',decisionTime(x)),...(!x.unreadable_rows ? [fact('Coins judged',num(x.judged)),fact('With an approved signal',num(x.with_signal)),fact('Chosen',num(x.chosen.length)),fact('Really opened',num(x.chosen.filter(r=>r.opened).length))] : []))}
    ${x.chosen.length ? table(['Coin','Rule','Direction','Expected after costs','Opened'],x.chosen.map(r=>[r.coin,words(r.strategy),r.side===1?'long':'short',num(r.score_bps,1,' bps',true),r.opened?'yes':r.why]))
      : x.unreadable_rows ? '' : '<p>No trades were chosen this hour.</p>'}`),
  reads: d => policyPanel(d, p => {
    return `${bars(p.leans_on)}
      ${p.features?.length ? part('Inputs the Demo policy expects',badRows(p.features)+list(p.features.filter(Boolean).map(x=>esc(words(x)))),false) : unread('The Demo input list')}
      ${p.first_day ? part('First day learned per source',table(['Source','Trades'],Object.entries(p.first_day).map(([k,v])=>[words(k),dayCell(v)])),false) : unread('The first days learned')}`;
  })+apart(d, r => bars(r.leans_on)),
  skipped: d => `<p>"No trade" is a choice worth 0. A trade must be expected to earn after costs.</p>${decided(d, x => `<h4>24 hours to ${decisionTime(x)}</h4>${x.unreadable_rows ? '' : table(['What it said','Times'],x.day.map(([k,n])=>[k,num(n)]))}
    ${x.refused.length ? `<h4>Closest to a trade in that hour</h4>${table(['Coin','Rule','Expected after costs'],x.refused.map(r=>[r.coin,words(r.strategy),num(r.score_bps,1,' bps',true)]))}` : ''}`)}
    ${roundPanel(d, r => { const s = r.exam?.signals;
      return s ? `<h4>In the exam</h4>${facts(fact('Signals refused',`${num(s.refused)} of ${num(s.moments_with_signal)}`),fact('Would have lost',num(s.refused_would_have_lost),`${num(s.loss_avoided_bps)} bps of loss avoided`),fact('Would have won',num(s.refused_would_have_won),`${num(s.profit_missed_bps)} bps of gains missed`))}` : unread('Exam signals');
    })}`,
  exits: d => policyPanel(d, p => exitRules(p.lines))+apart(d, r => exitRules(r.lines)),
  results: d => roundPanel(d, r => {
    const e = r.exam;
    if(!e) return unread('The exam and its verdict');
    const arms = Object.entries(e.arms||{}), months = examMonths(e), v = e.verdict, result = outcome(r);
    const green = result && v.champion==='challenger' && window.deskGreen(examFacts(d,r));
    return `${misfit(e)}${!v ? unread('The verdict') : result ? `<p class="ep-verdict"${green?' data-won="true"':''}><b>${result}.</b> ${esc(v.said)}</p>` : ''}
      <p>${e.window ? esc(period(e.window))+'.' : 'Exam dates could not be read.'} ${esc(e.label||'Exam note could not be read.')}</p>
      ${!v?.gates ? unread('The exam gates') : result && v.gates.length ? `<h4>What it had to pass</h4><ul class="ep-gates">${v.gates.map((g,i)=>g ? `<li${green && g.passed?' data-ok="true"':''}>${g.passed?'Passed':'Failed'} · ${esc(g.gate)} · ${esc(g.value)}</li>` : `<li>Gate ${i+1} could not be read.</li>`).join('')}</ul>` : ''}
      ${arms.length ? '<h4>Exam accounts</h4>'+table(['Who','Start','Result','Trades','Won','A day','Deepest fall'],arms.map(([k,a])=>{
        const t = a?.total;
        return [armName(k),known(t?.start_usd)?'$'+num(t.start_usd):UNREAD,usd(t?.net_usd),num(t?.trades),t?.trades===0?'No trades':pct(t?.share_won),num(t?.average_day_pct,2,'%',true),pct(t?.drawdown)];
      })) : unread('The exam accounts')}
      ${arms.length ? part('Month by month',table(['Month',...arms.map(([k])=>armName(k))],[
        ...months.map(m=>[month(m),...arms.map(([,a])=>usd(a?.by_month?.[m]?.net_usd))]),
        ['Closed after the last exam month',...arms.map(([,a])=>usd(a?.closed_after_the_year?.net_usd))]
      ]),false) : ''}${e.incumbent_said ? `<p><small>${esc(e.incumbent_said)}</small></p>` : ''}`;
  }),
  model_settings: d => policyPanel(d, p => {
    const r = p.recipe;
    return `<p>Training and the exam set these values.</p>${facts(fact('Entry threshold',entryAt(p.threshold_bps),'Expected result after costs.'),fact('Trees',num(r?.trees)),
      fact('Leaves per tree',num(r?.num_leaves)),fact('Smallest group learned',num(r?.min_data_in_leaf,0,' trades')),fact('Learning speed',num(r?.learning_rate,2)),fact('Trades it learned from',num(p.fit_rows)))}`;
  })+apart(d, r => facts(fact('Entry threshold',entryAt(r.threshold_bps),'Expected result after costs.'),fact('Trades it learned from',num(r.fit_rows)))),
  experience: d => { const c = d.closed; return `<h4>Closed Demo trades of this engine</h4>${!c ? '<p>Closed trades: unknown.</p>'
    : c.unreadable_rows ? unread('Some closed trade rows') : facts(fact('Trades',num(c.trades)),fact('Lost',num(c.losses)))}
    ${c?.causes.length ? table(['Why it lost','Times'],c.causes.map(([k,n])=>[k,num(n)])) : ''}
    <p><small>Training learns from closed trades of rules on its new list. Repeated losses can lead it to test one change.</small></p>`; },
  learning: d => roundPanel(d, r => r.said ? badRows(r.said)+list(r.said.filter(Boolean).map(esc)) : unread('The round summary')),
};
const STEP = {
  inputs:['Inputs','Uses the numbers known to each coin at each hour.', r=>r.first_day ? table(['Source','Trades','Own patterns'],Object.entries(r.first_day).map(([k,v])=>[words(k),dayCell(v?.trades),dayCell(v?.scan)])) : unread('The first days learned')],
  scan:['Scan','Tests patterns even when no strategy gives a signal.', r=>facts(fact('Moments looked at',num(r.scan?.moments)),fact('Own rules proposed',num(r.scan?.rules_today)))],
  test:['Test','Tests strategies and settings after costs before the exam.', r=>facts(fact('Strategies tested',num(r.sweep?.strategies)),fact('Settings tested',num(r.sweep?.settings)),
    fact('Earned after costs',num(r.sweep?.earned)),fact('On the list',lineCount(r.lines)))+part('This round’s list',shownRules(r.lines))],
  teach:['Teach','LightGBM learns what approved rules earned, including closed Demo trades of those rules.', r=>facts(fact('Trades it learned from',num(r.fit_rows)))],
  lock:['Lock','The lock freezes the model, list and pass marks before the exam.', r=>facts(fact('Locked',r.locked ? 'Yes, before the exam' : UNREAD))],
  exam:['Exam','Twelve months with real costs and an old champion to beat.', r=>facts(fact('Months',r.exam?.window?period(r.exam.window):UNREAD),fact('Hours judged',num(r.exam?.judged)))],
  better:['Better?','The exam checks results, trades, drawdown and how sure the improvement is.', r=>!r.exam?.verdict ? unread('The verdict') : misfit(r.exam)+(outcome(r) ? facts(fact(misfit(r.exam) ? 'The report says' : 'Answer',outcome(r),r.exam.verdict.said)) : '')],
  refresh:['Up to today','The model learns again every month. Demo gets it when Demo can follow the signals it refused.', r=>r.today ? facts(fact('Last round',r.today.goes?'Went to Demo':'Nothing new in Demo',r.today.said)) : unread('What went to Demo')],
};
for(const [id,[,said,draw]] of Object.entries(STEP)) BODY['step_'+id] = d => `<p>${esc(said)}</p>${roundPanel(d,draw)}`;

// Panels that only this file draws: [id, name, colour group]
const OWN = [['costs','Real Costs','data'],['approved','Approved List','data'],['chosen','Decisions','decision'],['reads','Inputs','decision'],['skipped','No trade','decision'],['exits','Exit plan','decision'],
  ['results','Exam results','decision'],['model_settings','Model settings','decision'],...Object.entries(STEP).map(([id,[name]])=>['step_'+id,name,'learning'])];
// The full pages of each panel, the main one first. Together they name every page and every part of Training (test_home_3.py).
const T = '/training#', PAGES = {
  market_data:[[T+'champion-inputs','What the champion reads'],[T+'market-downloads','Market downloads']],
  strategy:[['/strategies','Strategies'],[T+'strategy-lab','Strategy lab'],[T+'strategy-tables','Tables per strategy'],[T+'strategy-search','Strategy search'],[T+'fragile','Fragility']],
  approved:[[T+'step-test','Training: the test'],['/strategies','Strategies']],
  costs:[['/trading','Trading'],[T+'shared','Real costs against the test']],
  risk:[['/trading','Trading']], execution:[['/trading','Trading']], other:[['/trading','Trading']],
  qualify:[['/trading','Put on Live: the button beside each account on Trading'],[T+'saved-live-models','Saved models for Live']],
  experience:[['/trading','Trading'],[T+'lossrev','Loss review'],[T+'shared','Live and Demo trades together']],
  ai_decision:[[T+'champion','The champion'],[T+'demo-selector-learning','Demo model learning']], chosen:[['/trading','Trading']],
  reads:[[T+'champion-inputs','What the champion reads'],[T+'sitmap','Situation map']], skipped:[[T+'step-exam','Training: the exam']], exits:[['/trading','Trading']],
  results:[[T+'step-exam','Training: the exam'],[T+'compass-evidence','Training evidence'],[T+'model-comparison','Model comparison'],[T+'randent','Luck test']],
  model_settings:[[T+'champion','The champion'],[T+'tune','Tuning'],['/settings','All settings']], prediction:[[T+'champion','The champion'],[T+'champs','Champion history']],
  online_learning:[[T+'adapt','Does the learning adapt?']], forecast:[[T+'champion-inputs','What the champion reads']], market_regime:[[T+'sitmap','Situation map']],
  farm:[[T+'computers','Computers'],[T+'steptimes','Time per step'],[T+'speed','What was reused'],[T+'disk-cleanup','Disk clean-up']],
  learning:[['/training','Training'],[T+'live-view','Live view'],[T+'round-history','Rounds'],[T+'compass-history','Round history'],[T+'challenger-evidence','Research challengers']],
  ...Object.fromEntries(Object.keys(STEP).map(id=>['step_'+id,[[T+'step-'+(id==='better' ? 'exam' : id),id==='better' ? 'Training: the exam and its verdict' : 'Training: this step']]])),
};
// Parts of the desk that have no card of their own on the map: one press further, from the card they belong to
const ALSO = {ai_decision:['chosen','reads','skipped','exits','results','model_settings','market_regime','forecast','prediction','online_learning'], reads:['market_regime','forecast','market_data'],
  results:['online_learning','learning'], model_settings:['prediction','online_learning'], costs:['execution','other'], approved:['strategy'], strategy:['approved'], chosen:['ai_decision','skipped'], skipped:['chosen'], exits:['risk'],
  ...Object.fromEntries(Object.keys(STEP).map(id=>['step_'+id,['learning']])), step_inputs:['reads','learning'], step_test:['approved','learning'], step_exam:['results','learning'], step_better:['results','learning']};

let data = null, asked, failed = false, readAt, book, panel, rendered;
const record = x => x!==null && typeof x==='object' && !Array.isArray(x);
const objectOrNull = x => x===null || record(x);
async function get(url){
  const r = await fetch(url,{cache:'no-store'});
  if(!r.ok) throw new Error('HTTP '+r.status);
  return r.json();
}
function read(){
  return asked ||= get('/api/engine').then(j=>{
    if(!record(j) || !(j.strategies===null || known(j.strategies)) || !(j.inputs===null || known(j.inputs)) || !known(j.rounds) || !Array.isArray(j.unreadable_rounds)
      || typeof j.champion_unreadable!=='boolean' || !objectOrNull(j.champion) || !objectOrNull(j.round)
      || !objectOrNull(j.demo_policy) || !objectOrNull(j.decisions) || !objectOrNull(j.closed) || !record(j.costs) || !record(j.recipe)){
      throw new Error('Invalid engine response');
    }
    data = j;
    failed = false; readAt = Date.now();
    if(panel) render(panel);
    window.deskEngine.changed?.(true);   // Home draws its cards again, whoever asked
    return j;
  }).catch(error=>{
    data = null;
    failed = true;
    if(panel) render(panel);
    window.deskEngine.changed?.(false);
    throw error;
  }).finally(()=>{ asked = null; });
}
async function show(box, id){
  box.replaceChildren();
  box.dataset.id = id || '';
  box.hidden = !Object.hasOwn(BODY,id);
  panel = box.hidden ? null : box;
  rendered = '';
  if(box.hidden) return;
  box.innerHTML = '<p>Reading…</p>';
  try{ await read(); }catch{ /* read has already shown the failed state */ }
}
function render(box){
  const id = box.dataset.id;
  const html = !data ? `<p role="status">${FAILURE}.</p>` : BODY[id](data);
  const signature = id==='strategy' ? html+JSON.stringify([data?.champion, data?.champion_unreadable, data?.demo_policy?.lines]) : html;
  if(signature===rendered) return;
  rendered = signature;
  box.innerHTML = html;
  box.oninput = e => { if(!('find' in e.target.dataset)) return; const want = e.target.value.trim().toLowerCase(); e.target.closest('.ep-part').querySelectorAll('tbody tr,.ep-line').forEach(row=>{ row.hidden = !row.textContent.toLowerCase().includes(want); }); };
  const host = box.querySelector('[data-catalog]');
  host?.parentNode.addEventListener('toggle', async () => {
    if(!host.parentNode.open || host.dataset.done) return;
    host.dataset.done = 1;
    try{ book ||= await get('/api/engine?catalog=1'); }catch{ delete host.dataset.done; host.innerHTML = unread('The strategy catalogue'); return; }
    if(!Array.isArray(book?.strategies)){ host.innerHTML = unread('The strategy catalogue'); return; }
    const lines = data?.demo_policy?.lines, on = new Set((lines||[]).filter(Boolean).map(x=>x.strategy));
    const status = !data || data.champion_unreadable || data.champion && !lines ? unread('The Demo list')
      : lines?.includes(null) ? badRows(lines) : lines ? `<p>${on.size} are on the published Demo list.</p>` : NO_CHAMPION;
    host.innerHTML = (known(book.count) ? `<p>${num(book.count)} strategies, ${num(book.settings)} settings.</p>` : unread('The catalogue totals'))
      + `${status}<label class="ep-find">Find a strategy <input type="search" data-find placeholder="For example gold, ETF, trend"></label>`
      + badRows(book.strategies)+book.strategies.filter(Boolean).map(s=>`<details class="ep-line"><summary><b>${esc(words(s.id))}</b><small>${esc(s.family)}${on.has(s.id)?' · on the Demo list':''}</small></summary><p>${esc(s.name)}</p><p>${esc(s.why)}</p>${facts(fact('Looks every',{'1m':'minute','5m':'5 minutes','15m':'15 minutes','1h':'hour','4h':'4 hours','6h':'6 hours','1d':'day'}[s.bar]||s.bar),fact('Settings tested',num(s.settings)),fact('Exits',s.exits.map(words).join(', ')),fact('Reads',s.needs.join(', ')))}</details>`).join('');
  });
}

const ROUND_CARD = {
  results: r => [differs(r.exam) ? 'Figures do not agree' : r.exam?.verdict?.champion==='challenger' && incompleteExam(r.exam) ? 'Win not confirmed by its report' : outcome(r) || 'Verdict could not be read', incompleteExam(r.exam), differs(r.exam)],
  inputs: r => ['First days recorded', !r.first_day || !Object.keys(r.first_day).length || Object.values(r.first_day).some(x=>dayCell(x?.trades)===UNREAD || dayCell(x?.scan)===UNREAD)],
  scan: r => [r.scan ? `${num(r.scan.moments)} moments looked at` : '', !r.scan],
  test: r => [r.lines ? `${r.lines.length} on its list` : '', !r.sweep || !r.lines || r.lines.includes(null)],
  teach: r => [known(r.fit_rows) ? `${num(r.fit_rows)} trades used in training` : '', !known(r.fit_rows)],
  lock: r => ['Locked before the exam', !r.locked],
  exam: r => [r.exam?.window ? period(r.exam.window) : '', !r.exam?.window || !known(r.exam.judged)],
  better: r => ROUND_CARD.results(r),
  refresh: r => [r.today?.goes ? 'Went to Demo' : 'Nothing new in Demo', !r.today],
};
const CARD = {
  approved: d => {
    if(d.champion_unreadable) return ['paused','The Demo champion could not be read'];
    if(!d.champion) return ['waiting','No champion of this engine yet'];
    const lines = d.demo_policy?.lines;
    if(!lines) return ['paused','The Demo list could not be read'];
    const said = levels(lines);
    return judged({unread:lines.includes(null)}, lines.includes(null) ? 'Some list rows could not be read' : said.length>45 ? `${lines.length} rules on the Demo list` : said || 'No rules on the Demo list');
  },
  costs: d => {
    const c = d.costs, date = c.made?.slice(0,10);
    const unread = !date || !c.half_spread_bps || Object.values(c.half_spread_bps).some(v=>!known(v)) || Object.values(c).some(v=>v===null);
    return judged({old:costOld(c), unread}, costOld(c) ? `Old costs · ${date}` : unread ? `Some costs could not be read${date?' · '+date:''}` : c.starter ? `Assumed, not measured · ${date}` : `${num(c.live_fills)} fills · ${date}`);
  },
  chosen: d => {
    if(d.champion_unreadable) return ['paused','The Demo champion could not be read'];
    const x = d.decisions;
    if(!x) return ['waiting','No champion of this engine yet'];
    if(x.state==='no_journal') return ['waiting','No Demo journal for the champion yet'];
    if(x.state==='no_decisions') return ['waiting','No Demo decisions yet'];
    if(x.state!=='decisions') return ['paused','Demo decisions could not be read'];
    const at = x.hour_ms, time = `${new Date(at).toDateString()===new Date(Date.now()).toDateString()?'':shortDay(at)+' '}${hour(at)}`;
    const opened = x.chosen.filter(r=>r.opened).length;
    return judged({old:old(at,2), unread:x.unreadable_rows}, old(at,2) ? `Old Demo hour · ${time}` : x.unreadable_rows ? `Rows could not be read · ${time}` : `Demo ${time} · ${opened} opened`);
  },
  ...Object.fromEntries(Object.entries(ROUND_CARD).map(([id, summary])=>[id, d=>{
    const r = d.round;
    if(!r && d.unreadable_rounds.length) return judged({unread:true}, 'Round completion could not be read');
    if(!r) return ['waiting','No round has finished yet'];
    const [line, partial, disagree] = summary(r), marker = d.unreadable_rounds.length, day = ` · ${shortDay(r.reported_ms)}`;
    return judged({old:roundOld(r), unread:partial || marker, differs:disagree}, roundOld(r) ? 'Old round'+day : marker ? 'Completion could not be read'+day
      : disagree ? line : partial && !['results','better'].includes(id) ? UNREAD+day : line);
  }])),
};
function card(id=''){
  const key = id.replace(/^step_/,'');
  if(!Object.hasOwn(CARD,key)) return ['unknown',''];
  return failed ? judged({failed}, FAILURE+(readAt ? ` · last ${hour(readAt)}` : '')) : data ? CARD[key](data) : ['unknown',''];
}
window.deskEngine = {OWN, PAGES, ALSO, STEP, read, show, data:()=>data, line:id=>card(id)[1], tone:id=>card(id)[0]};

const css = document.createElement('style');
css.textContent = `.ep-apart{margin:18px 0 0;padding:2px 12px 10px;border:1px dashed rgba(251,191,36,.5);border-radius:10px}#drawer-engine{margin:10px 0;font-size:15px;line-height:1.5}#drawer-engine p{margin:8px 0;overflow-wrap:anywhere}#drawer-engine h4{margin:16px 0 4px;font:600 16px/1.3 var(--sans);color:#fff}#drawer-engine small{color:var(--muted)}#drawer-engine ul{margin:6px 0;padding-left:18px}
#drawer-engine .ep-round{color:var(--muted);font-size:14px}.ep-part,.ep-line{margin:8px 0;padding:0 12px;border:1px solid var(--line);border-radius:10px;background:var(--panel2)}.ep-part>summary,.ep-line>summary{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:2px 10px;min-height:44px;cursor:pointer;font-weight:600}.ep-line>summary b::first-letter{}
.ep-scroll{overflow-x:auto;margin:6px 0}.ep-scroll table{width:100%;border-collapse:collapse;font-size:14px}.ep-scroll :is(th,td){padding:8px 8px 8px 0;border-top:1px solid var(--line);text-align:left;font-weight:500;vertical-align:top}.ep-scroll td{white-space:nowrap}.ep-scroll thead th{border-top:0;color:var(--muted)}
.ep-bars{margin:6px 0;padding:0;list-style:none}.ep-bars li{display:grid;grid-template-columns:1fr auto;gap:2px 10px;padding:4px 0}.ep-bars i{grid-column:1/-1;height:5px;width:var(--w);border-radius:8px;background:var(--accent)}.ep-bars em{color:var(--warn);font-size:13px;font-style:normal}
.ep-find{display:grid;gap:4px;margin:10px 0}.ep-find input{min-height:44px;box-sizing:border-box;width:100%;padding:6px 12px;border:1px solid var(--g-edge-hi);border-radius:8px;background:var(--panel);color:var(--text);font:16px var(--sans)}
.ep-verdict{padding:10px 12px;border-left:4px solid var(--warn);background:#ffffff0a}.ep-verdict[data-won=true]{border-color:var(--ok)}#drawer-engine .ep-gates{padding:0;list-style:none}.ep-gates b{color:var(--bad)}.ep-gates [data-ok=true] b{color:var(--ok)}
#drawer-pages{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 4px}#drawer-pages :is(a,button){display:inline-flex;align-items:center;min-height:40px;padding:4px 14px;border:1px solid var(--g-edge-hi);border-radius:8px;background:#ffffff12;color:var(--text);font:600 14px/1.25 var(--sans);text-decoration:none;cursor:pointer}#drawer-pages .main{border-color:var(--accent);background:var(--panel2);color:#fff}#drawer-pages :is(a,button):hover{border-color:#fff}#drawer-pages p{flex:1 1 100%;margin:4px 0 0;color:var(--muted);font-size:14px}`;
document.head.append(css);
})();
