// The cards' settings, their panel and the display choices, for Home (Demo and Live), Training and /settings.
// The server puts window.DESK_SETTINGS in front of this file: the pages' own values and the operator's display choices.
(function(){
'use strict';
const S = {values:{},display:{},cards:{},same:{},always_shown:[],...window.DESK_SETTINGS};
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const path = location.pathname.replace(/\/$/,'');
const PAGE = path==='/training' ? 'training' : /[?&]env=live/.test(location.search) ? 'live' : 'demo';
const PAGES = {demo:'Demo',live:'Live',training:'Training'};
const MARK = {safe:'Dashboard only',restart:'At its next start',not_now:'Shown only',saved:'Saved, not used yet'};
const clock = at => Number.isFinite(at) && at>0 ? new Date(at).toLocaleString([], {day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',hour12:false}) : '—';
const choice = (page,card) => S.display[page+'.'+card] || {};
const nameOf = (card,page=PAGE) => S.cards[page]?.[card] || Object.values(S.cards).find(c=>c[card])?.[card] || card;

window.deskSetting = (name, fallback) => S.values[name] ?? fallback;
window.deskTitle = (card, fallback) => choice(PAGE,card).title || fallback;
// Minutes from now as clock times: "about 17:00 to 18:30", with the day when it is not today. Rounded, because it is an estimate.
window.deskWhen = (left, at_s) => {
  if(!Array.isArray(left) || ![...left,at_s].every(Number.isFinite)) return '';
  const step = left[1]-left[0]>120 ? 30 : left[1]>30 ? 10 : 1, [a,b] = left.map((m,i)=>new Date(Math[i?'ceil':'floor']((at_s/60+m)/step)*step*60000));
  const time = d => d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',hour12:false}), day = d => d.toDateString()===new Date().toDateString() ? '' : d.toLocaleDateString([], {weekday:'short',day:'numeric',month:'short'})+' ';
  return `about ${day(a)}${time(a)} to ${day(b)===day(a) ? '' : day(b)}${time(b)}`;
};
// When a round is ready, for every page: a coming step that was never measured means that nobody knows it, so only this step's own time is said.
window.deskReady = ({unknown,left,step_left,at_s}) => {
  const all = !(unknown?.length ?? unknown), when = window.deskWhen(all ? left : step_left,at_s);
  return all ? when ? 'ready '+when : 'no time estimate yet' : `${when ? 'this step ready '+when : 'no time estimate for this step'}; round not known yet`;
};
window.deskName = card => window.deskTitle(card,nameOf(card));

// ---------- display choices: titles, order, show or hide. In the browser only: the server still matches its own words ----------
function retitle(head, title){
  const node = head && [...head.childNodes].find(n=>n.nodeType===3 && n.textContent.trim());
  if(!node) return;
  if(node.textContent!==head.dataset.deskShown) head.dataset.deskTitle = node.textContent;   // the page's own words, now
  node.textContent = head.dataset.deskShown = title ? title+' ' : head.dataset.deskTitle;
}
const fieldName = item => {
  const label = item.firstElementChild;
  if(!label) return '';
  return label.dataset.deskName ??= label.textContent.trim();
};
const ownFields = el => [...el.querySelectorAll('.kv')].filter(box=>box.closest('[data-card]')===el);
function applyFields(el, card){
  const {fields=[],hidden=[],labels={}} = choice(PAGE,card);
  for(const box of ownFields(el)){
    const items = [...box.children];
    const rank = item => { const at = fields.indexOf(fieldName(item)); return at<0 ? fields.length : at; };
    const wanted = items.map((item,i)=>[rank(item),i,item]).sort((a,b)=>a[0]-b[0] || a[1]-b[1]).map(x=>x[2]);
    if(wanted.some((item,i)=>item!==items[i])) box.append(...wanted);
    for(const item of items){
      const name = fieldName(item), label = item.firstElementChild;
      if(!name) continue;
      const text = labels[name] || name;
      if(label.textContent!==text) label.textContent = text;
      item.classList.toggle('ds-off', hidden.includes(name));
    }
  }
}
const headOf = el => [...el.querySelectorAll('h2,h3,summary')].find(h=>h.closest('[data-card]')===el);
const INSIDE = '#stash,#drawer';   // Home: these cards already stand in an engine's panel, with their settings below them
const openerOf = head => head.tagName!=='SUMMARY' ? head : head.nextElementSibling?.matches('.ds-open') ? head.nextElementSibling : null;
function applyCard(el){
  const card = el.dataset.card, head = headOf(el);
  if(head && !el.closest(INSIDE)){   // the title opens the card's panel; a title that folds only folds, and has a button under it
    if(head.tagName==='SUMMARY' && !openerOf(head)) head.insertAdjacentHTML('afterend','<button type="button" class="btn ds-open">Settings</button>');
    const opener = openerOf(head);
    opener.dataset.open = card; opener.title = 'Open its panel with the settings';
    if(opener===head) head.tabIndex = 0;
  }else if(head?.tagName==='SUMMARY') openerOf(head)?.remove();
  else if(head?.dataset.open){ delete head.dataset.open; head.removeAttribute('title'); head.removeAttribute('tabindex'); }
  retitle(head, choice(PAGE,card).title);
  el.classList.toggle('ds-off', choice(PAGE,card).show===false && !S.always_shown.includes(card));
  applyFields(el, card);
}
function applyOrder(){
  const order = S.display[PAGE+'.order'] || [], cards = [...document.querySelectorAll('main [data-card]')].filter(el=>order.includes(el.dataset.card));
  for(const parent of new Set(cards.map(el=>el.parentElement))){   // cards trade places only with their neighbours
    const here = cards.filter(el=>el.parentElement===parent);
    const places = here.map(el=>{ const mark = document.createComment(''); el.before(mark); return mark; });
    here.sort((a,b)=>order.indexOf(a.dataset.card)-order.indexOf(b.dataset.card)).forEach((el,i)=>places[i].replaceWith(el));
  }
}
window.deskDecorate = (root=document) => root.querySelectorAll('[data-card]').forEach(applyCard);
// A page that writes a card's heading again drops what its title opens and its own title: put both back before the next paint.
const watch = new MutationObserver(()=>{
  document.querySelectorAll('[data-card]').forEach(el=>{
    const head = headOf(el), title = choice(PAGE,el.dataset.card).title, words = [...head?.childNodes || []].find(n=>n.nodeType===3 && n.textContent.trim());
    if(head && (!openerOf(head)?.dataset.open===!el.closest(INSIDE) || title && words && words.textContent!==title+' ')) applyCard(el);
  });
  watch.takeRecords();   // what was put back here is no news: a card can never start its own redraw again
});
watch.observe(document.body, {childList:true, subtree:true});

// Draw a part again without losing the reader's place: open parts stay open, unsaved typing stays, the focus goes back to the same control.
const EDIT = 'input,select';
const controlId = el => el.id ? '#'+CSS.escape(el.id) : (el.closest('[data-field]') ? `[data-field="${CSS.escape(el.closest('[data-field]').dataset.field)}"] ` : '')+el.tagName.toLowerCase()
  +[...el.attributes].filter(a=>/^(data-(?!value)|aria-label$)/.test(a.name)).map(a=>`[${a.name}="${CSS.escape(a.value)}"]`).join('');
const dirty = el => el.type==='checkbox' ? el.checked!==el.defaultChecked : el.tagName==='SELECT' ? [...el.options].some(o=>o.selected!==o.defaultSelected) : el.value!==el.defaultValue;
window.deskRedraw = function(box, html, saved){   // saved: the part whose typing was just saved, so its new values are shown
  const at = box.contains(document.activeElement) ? document.activeElement : null, back = at && (at.tagName==='SUMMARY' ? at.textContent : controlId(at));
  const open = new Set([...box.querySelectorAll('details[open] > summary')].map(s=>s.textContent));
  const drafts = [...box.querySelectorAll(EDIT)].filter(el=>dirty(el) && !saved?.contains(el)).map(el=>[controlId(el),el.type==='checkbox' ? el.checked : el.value]);
  box.innerHTML = html;
  for(const s of box.querySelectorAll('details > summary')) if(open.has(s.textContent)) s.parentElement.open = true;
  for(const [id,value] of drafts){ const el = box.querySelector(id); if(el) el[el.type==='checkbox' ? 'checked' : 'value'] = value; }
  if(!at) return;
  let next = at.tagName==='SUMMARY' ? [...box.querySelectorAll('summary')].find(s=>s.textContent===back) : box.querySelector(back);
  if(next?.disabled) next = next.closest('li,.ds-row,section')?.querySelector('button:not(:disabled)');
  next?.focus({preventScroll:true});
};

// ---------- workers: one list from the server (dashboard/worker_view.py), the same on every page ----------
let workerTimer;
window.deskWorkers = function(el, rows){
  if(!el || !Array.isArray(rows)) return;
  clearTimeout(workerTimer);
  // Rows carry the server's time and are new at each answer: their age is counted here from the moment they arrived.
  if(el.deskStamp!==rows[0]?.updated_s){ el.deskStamp = rows[0]?.updated_s; el.deskAt = Date.now(); }
  const old = !(Date.now()-el.deskAt<90000), unit = (v,u) => Number.isFinite(v) ? Math.round(v)+u : '—';
  const html = rows.map(w=>{
    const doing = old ? `unknown, last report ${clock(w.updated_s*1000)}` : w.activity+(w.task ? ' · '+w.task : '');
    const facts = [['Doing',doing],['Why',old ? '—' : w.why || '—'],['Contact',(old ? 'was ' : '')+w.link+(w.contact_s ? ' · '+clock(w.contact_s*1000) : '')],
      ['Based on',{lease:'a live lease',heartbeat:'its heartbeat',process:'the training process',none:'nothing recent'}[w.basis] || w.basis],['CPU',unit(w.cpu,'%')],
      ['RAM free',unit(w.ram_gb,' GB')],['GPU',unit(w.gpu,'%')],...((w.host || w.id).toLowerCase()===w.name.toLowerCase() ? [] : [['Computer',w.host || w.id]]),['Release',w.release ? w.release.replace(/^b\d+-/,'').slice(0,8) : '—',w.release]];
    return `<div class="ds-worker" data-activity="${esc(old ? 'unknown' : w.activity)}"><b>${esc(w.name)}</b><div class="kv">${facts.map(([k,v,all])=>`<div${all ? ` title="${esc(all)}"` : ''}><span data-desk-name="${k}">${k}</span><b>${esc(v)}</b></div>`).join('')}</div></div>`;
  }).join('') || '<p class="muted">No worker is recorded.</p>';
  if(el.deskHtml!==html){
    el.innerHTML = el.deskHtml = html;
    const card = el.closest('[data-card]');
    if(card) applyFields(card, card.dataset.card);
  }
  if(rows.length) workerTimer = setTimeout(()=>window.deskWorkers(el,rows), 30000);
};

// ---------- the answer to a button: one bar under the header, over an open panel, on every page ----------
// Home has its own (index.html, note) and that one is used there. A refusal stays until it is closed.
let bar, barTimer;
window.deskNote = (text, bad) => {
  if(typeof window.note==='function') return window.note(text, bad);
  if(!bar){
    bar = document.createElement('div');
    bar.id = 'desk-note'; bar.popover = 'manual'; bar.innerHTML = '<span></span><button type="button" class="btn">Close</button>';
    bar.lastElementChild.onclick = () => bar.hidePopover();
  }
  const home = document.querySelector('dialog:modal') || document.body;   // outside a modal panel it could not be closed
  if(bar.parentElement!==home) home.append(bar); else if(bar.matches(':popover-open')) bar.hidePopover();
  bar.setAttribute('role', bad ? 'alert' : 'status'); bar.toggleAttribute('data-bad', !!bad);
  bar.showPopover(); bar.firstElementChild.textContent = text || 'No answer from the dashboard.';
  clearTimeout(barTimer); if(!bad) barTimer = setTimeout(()=>bar.hidePopover(), 12000);
};

// ---------- talking to the server ----------
let token = '', session = '';   // session: only in this window's memory, gone at a reload
async function get(card){
  const r = await fetch('/api/settings'+(card ? '?card='+encodeURIComponent(card) : ''), {cache:'no-store'});
  const j = await r.json();
  if(!r.ok) throw new Error(j.message || 'HTTP '+r.status);
  token = j.token || ''; S.display = j.display || S.display;
  return j;
}
async function send(body, url='/api/settings'){
  try{
    const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json','X-Desk-Token':token,...(session && {'X-Desk-Session':session})}, body:JSON.stringify(body)});
    const j = await r.json();
    if(j.need_pin){ session = ''; return await askPin() ? send(body, url) : {ok:false, message:'Nothing was changed: no PIN was entered.'}; }
    if(j.session) session = j.session;
    return {...j, ok:r.ok && j.ok, message:j.message || 'HTTP '+r.status};
  }catch(e){ return {ok:false, message:'The dashboard cannot be reached. Check the change log before you try again.'}; }
}

const PIN_NOTE = 'This connection is not encrypted. Someone on your home network who can listen in could still read the PIN.';
function askPin(){   // another device: one PIN opens changes for 15 minutes in this window
  const box = document.createElement('dialog');
  box.className = 'ds-dialog ds-pin'; box.setAttribute('aria-labelledby','ds-pin-head');
  box.innerHTML = `<form class="ds-body"><h3 id="ds-pin-head">Enter the PIN</h3><p>Changes from this device need the PIN that was set on the desk PC.</p>
    <p><input type="password" inputmode="numeric" autocomplete="off" maxlength="32" aria-label="PIN" autofocus></p><p class="ds-said" role="status"></p><p><small>${PIN_NOTE}</small></p>
    <p><button class="btn">Open changes</button> <button type="button" class="btn" data-cancel>Cancel</button></p></form>`;
  document.body.append(box);
  return new Promise(done=>{
    const input = box.querySelector('input');
    let opened = false;
    box.addEventListener('keydown', e=>e.stopPropagation());
    box.addEventListener('close', ()=>{ input.value = ''; box.remove(); done(opened); });
    box.querySelector('[data-cancel]').onclick = () => box.close();
    box.querySelector('form').onsubmit = async e => {
      e.preventDefault();
      const pin = input.value; input.value = '';
      const r = await send({pin}, '/api/settings/unlock');
      if(r.ok){ opened = true; box.close(); } else { box.querySelector('.ds-said').textContent = r.message; input.focus(); }
    };
    box.showModal();
  });
}

// ---------- the panel ----------
const share = (row,v) => row.type==='text' && row.unit==='%' && [v].flat().every(Number.isFinite) ? [v].flat().map(x=>+(x*100).toFixed(4)).join(', ') : null;   // stored as a fraction
const show = (row,v) => share(row,v) ?? (row.type==='bool' ? v ? 'On' : 'Off' : row.type==='choice' ? row.choices.find(c=>c[0]===v)?.[1] ?? String(v)
  : v===null || v===undefined || v==='' ? '—' : typeof v==='boolean' ? v ? 'Yes' : 'No' : Array.isArray(v) ? v.join(', ') || 'none' : typeof v==='object' ? Object.keys(v).length ? JSON.stringify(v) : 'none' : String(v));
function inputHtml(row, id, off){
  if(row.type==='keys') return row.parts.map(([name,label],i)=>`<input id="${i ? id+'_'+esc(name) : id}" data-part="${esc(name)}" type="password" autocomplete="new-password" spellcheck="false" aria-label="${esc(row.label)}, ${esc(label)}" placeholder="${esc(label)}"${off}>`).join('');
  if(row.type==='choice') return `<select id="${id}"${off}>${row.choices.map(([v,t])=>`<option value="${esc(v)}"${v===row.value?' selected':''}>${esc(t)}</option>`).join('')}</select>`;
  if(row.type==='bool') return `<select id="${id}"${off}><option value="true"${row.value?' selected':''}>On</option><option value="false"${row.value?'':' selected'}>Off</option></select>`;
  if(row.type==='secret') return `<input id="${id}" type="password" autocomplete="new-password" spellcheck="false" placeholder="${row.set?'Set. Type to replace it':'Not set'}"${off}>`;
  if(row.type==='text') return `<output id="${id}">${esc(show(row,row.value))}${row.unit ? row.unit==='%' ? '%' : ' '+esc(row.unit) : ''}</output>`;
  return `<input id="${id}" type="${row.type==='url'?'url':'number'}" value="${esc(row.value)}"${row.min!=null?` min="${esc(row.min)}" max="${esc(row.max)}"`:''}${row.type==='number'?' step="any"':''}${off}>`;
}
function rowHtml(row, can, shared=''){   // shared: a sentence that stands above the rows already
  const id = `ds-${row.card}-${row.key}`.replace(/[^\w-]/g,'_'), off = !can || row.why ? ' disabled' : '';
  const buttons = row.type==='text' ? '' : row.button
    ? `<button type="button" class="btn" data-save="${esc(row.key)}" data-value="${!row.value}" aria-pressed="${!!row.value}"${off}>${esc(row.label)}: ${row.value?'on':'off'}</button><button type="button" class="btn" data-reset="${esc(row.key)}"${off}>Reset to default</button>`
    : `<button type="button" class="btn" data-save="${esc(row.key)}"${off}>Save</button><button type="button" class="btn" data-reset="${esc(row.key)}"${off}>${['secret','keys'].includes(row.type)?'Clear':'Reset to default'}</button>`;
  const notes = [['secret','keys'].includes(row.type) ? row.set ? 'Set' : row.incomplete ? 'Not complete: a part is missing' : 'Not set' : row.default!==undefined && row.type!=='text' ? 'Default '+show(row,row.default) : '',
    row.min!=null ? 'Allowed '+row.min+' to '+row.max+(row.type==='int'?' (whole numbers)':'') : '',
    row.type==='bool' ? 'Allowed On or Off' : row.type==='choice' ? 'Allowed '+row.choices.map(c=>c[1]).join(', ') : '',
    row.type==='url' ? 'Use an HTTPS address on an OKX subdomain.' : '',
    row.why!==row.note ? row.why : '', row.note || (row.mark==='safe' ? 'This controls how this panel reports or refreshes data.' : '')].filter(x=>x && x!==shared);
  return `<div class="ds-row" data-type="${esc(row.type)}" title="Lives in ${esc(row.where)}">${row.button ? '' : `<label for="${id}">${esc(row.label)}${row.unit && row.type!=='text'?` <small>(${esc(row.unit)})</small>`:''}</label>${inputHtml(row,id,off)}`}
    <span class="ds-mark" data-mark="${esc(row.mark)}">${esc(MARK[row.mark])}</span>${buttons}${notes.length ? `<small>${notes.map(esc).join(' · ')}</small>` : ''}</div>`;
}
const count = n => Number.isFinite(Number(n)) ? Number(n).toLocaleString('en-US') : '—';
const ROUND = {none:'No round is open. Loaded files count from the next training round.',
  open:'A training round is open (running, paused or stopped halfway). Checked files wait and move in after it. The open round never uses them.',
  waiting:'The current round waits for missing data and tries again by itself. It counts as open, so checked files wait too, even the ones it misses. They move in only after this round finished or a new round took its place.'};
const list = (items, draw) => `<ul class="ds-list">${items.map(draw).join('')}</ul>`;
function dataHtml(d, local){
  if(!d) return '';
  const names = files => files.length ? files.slice(0,20).map(esc).join(', ')+(files.length>20 ? ` and ${files.length-20} more` : '') : 'nothing';
  const last = !d.last ? '' : `<p>Last load ${clock(d.last.at_s*1000)}: ${esc(d.last.said)}</p>`+(d.last.files.length ? list(d.last.files, f=>
    `<li data-state="${esc(f.state)}"><b>${esc(f.name)}</b> · ${esc(f.state)}${f.rows ? ` · ${count(f.rows)} rows` : ''}${f.to ? ' · now in '+esc(f.to) : ''}${f.why ? ' · '+esc(f.why) : ''}</li>`) : '');
  const gone = !d.missing ? '<p>Reading the folders…</p>' : `<p>Read from the file names, ${clock(d.missing_s*1000)}. Binance may never have published some of these. Candles count from the coin's listing, the rest from its first file here.</p>`
    + d.missing.map(g=>`<details><summary>${esc(g.source)}${g.sub ? ' '+esc(g.sub) : ''} · ${g.note ? esc(g.note) : g.total ? `${count(g.total)} ${esc(g.unit)} missing in ${count(g.rows.length+Number(g.more))} of ${count(g.coins)} coins` : `complete for ${count(g.coins)} coins`}</summary>
      ${list(g.rows, r=>`<li><b>${esc(r.coin)}</b> · ${count(r.count)} ${esc(g.unit)} missing: ${esc(r.said)}</li>`)}${g.more ? `<p>and ${count(g.more)} more coins</p>` : ''}</details>`).join('');
  return `<section class="ds-part"><h4>Load historical files</h4>
    <p>Put files in <code>${esc(d.inbox)}</code> and press Load new files. Each file is checked first: name, columns, dates, repeated times. Candles, funding, premium and order book files do not name their coin inside, so they need Binance's own .CHECKSUM file beside them. Whole folders are fine too. Premium index files go in the folder <code>premium-index</code> inside it. Each file goes only where Training already reads that data. A loaded file leaves the inbox for that folder; a refused or known one stays. An existing file is never replaced.</p>
    <p><b>${esc(ROUND[d.round] || ROUND.open)}</b> New 1-minute candles can make the next round start sooner, as a download does.</p>
    ${d.shadows?.length ? `<p class="neg"><b>Move ${names(d.shadows)} out of data/incoming. A folder there can be read by Training instead of the real history. Nothing is loaded until then.</b></p>` : ''}
    <p>In the inbox: ${names(d.files)}. Waiting for the open round: ${names(d.waiting)}.</p>
    <p><button type="button" class="btn" data-action="load_files"${d.busy==='load' || !token ? ' disabled' : ''}>${d.busy==='load' ? 'Checking files…' : 'Load new files'}</button>
      ${local ? '<button type="button" class="btn" data-action="open_inbox">Open inbox folder</button>' : ''}</p>${last}</section>
  <section class="ds-part"><h4>Missing historical files</h4>${gone}</section>
  <details class="ds-part"><summary>Sources and their links</summary>${list(d.sources, s=>
    `<li><b>${esc(s.name)}</b> · ${esc(s.link)}<br><small>${s.editable ? 'Changed with the rows on this panel' : 'Fixed in code, shown only'} · ${esc(s.where)}</small></li>`)}</details>`;
}
function displayHtml(card, page, can){
  if(!S.cards[page]?.[card]) return '';
  const now = choice(page,card), el = page===PAGE && document.querySelector(`[data-card="${CSS.escape(card)}"]`);
  const names = el ? [...new Set(ownFields(el).flatMap(box=>[...box.children]).map(fieldName).filter(Boolean))] : [];
  const off = can ? '' : ' disabled', fixed = S.always_shown.includes(card);
  return `<section class="ds-part" data-display="${esc(page)}.${esc(card)}"><h4>On the ${PAGES[page]} page</h4>
    <div class="ds-row"><label for="ds-title">Title</label><input id="ds-title" maxlength="60" value="${esc(now.title||'')}" placeholder="${esc(S.cards[page][card])}"${off}>
      <label class="ds-check"><input type="checkbox" id="ds-show"${now.show===false?'':' checked'}${fixed?' disabled':off}> Show this card</label>${fixed ? '<small>Always shown: it holds controls, warnings or the map.</small>' : ''}</div>
    ${names.length ? '<p>Fields: number for the order, own label, shown or not.</p>' : ''}${names.map((n,i)=>`<div class="ds-field" data-field="${esc(n)}"><input type="number" min="1" max="60" value="${i+1}" aria-label="Place of ${esc(n)}"${off}>
      <input maxlength="60" value="${esc(now.labels?.[n]||'')}" placeholder="${esc(n)}" aria-label="Label of ${esc(n)}"${off}><label class="ds-check"><input type="checkbox"${(now.hidden||[]).includes(n)?'':' checked'}${off}> Show</label></div>`).join('')}
    <button type="button" class="btn" data-display-save${off}>Save display</button> <button type="button" class="btn" data-display-reset${off}>Reset display</button></section>`;
}
function readDisplay(box){
  const got = {}, title = box.querySelector('#ds-title').value.trim();
  if(title) got.title = title;
  if(!box.querySelector('#ds-show').checked) got.show = false;
  const rows = [...box.querySelectorAll('[data-field]')].map((f,i)=>{
    const [place,label,shown] = f.querySelectorAll('input');
    return {name:f.dataset.field, place:Number(place.value)||99, i, label:label.value.trim(), shown:shown.checked};
  });
  const order = [...rows].sort((a,b)=>a.place-b.place || a.i-b.i).map(r=>r.name);
  const key = box.dataset.display, at = key.indexOf('.');
  if(order.some((n,i)=>n!==rows[i].name) || choice(key.slice(0,at),key.slice(at+1)).fields) got.fields = order;
  const hidden = rows.filter(r=>!r.shown).map(r=>r.name), labels = Object.fromEntries(rows.filter(r=>r.label && r.label!==r.name).map(r=>[r.name,r.label]));
  if(hidden.length) got.hidden = hidden;
  if(Object.keys(labels).length) got.labels = labels;
  return got;
}

// One card's settings inside any box: its panel, the Training device card and the Settings page use it.
window.deskPanel = async function(box, card, {page=PAGE, display=true, said='', quiet=false, saved=null, only=null}={}){   // only: these rows and nothing else (the first setup)
  let j;
  const own = S.same[card] || card;   // two cards can share one section: the same rows, saved in one place
  const how = {page, display, said, only}, live = quiet && box.querySelector('[data-live]');   // a background read draws only the files part
  try{ j = await get(own); }catch(e){
    if(live){ box.querySelector('.ds-said').textContent = `The files list could not be refreshed: ${e.message}. Trying again.`; return follow(box, card, how); }
    box.innerHTML = `<p role="status">The settings could not be read: ${esc(e.message)}</p>`; return;
  }
  if(only){ j.rows = j.rows.filter(r=>only.includes(r.key)); j.data_input = null; j.about = ''; }
  const again = () => { if(j.data_input && (j.data_input.busy || !j.data_input.missing)) follow(box, card, how); };
  if(live){ window.deskRedraw(live, dataHtml(j.data_input, j.local)); return again(); }
  const can = !!j.token, open = j.rows.filter(r=>r.type!=='text'), fixed = j.rows.filter(r=>r.type==='text');
  const shared = fixed.length>1 && fixed.every(r=>r.note===fixed[0].note) ? fixed[0].note : '';   // one sentence for all of them, said once
  window.deskRedraw(box, `<p class="ds-said">${esc(said)}</p>${can ? '' : `<p>${esc(j.why || 'View only.')}</p>`}${own!==card && display ? `<h4>${esc(nameOf(own))}</h4>` : ''}${j.about ? `<p>${esc(j.about)}</p>` : ''}${card==='strategy' ? '<p><a class="btn" href="/training#strategy-engine-settings">Open in the Strategy lab</a></p>' : ''}<div data-live>${dataHtml(j.data_input, j.local)}</div>${own==='strategy' ? '<div data-strategies></div>' : ''}
    ${open.length ? `<section class="ds-part">${open.map(r=>rowHtml(r,can)).join('')}</section>` : ''}
    ${fixed.length ? `<details class="ds-part"${open.length || own==='strategy' ? '' : ' open'}><summary>Shown only (${fixed.length}): not changed here</summary>${shared ? `<p>${esc(shared)}</p>` : ''}${fixed.map(r=>rowHtml(r,can,shared)).join('')}</details>` : ''}
    ${display ? displayHtml(card,page,can) : ''}
    <p class="ds-foot"><button type="button" class="btn" data-undo${can?'':' disabled'}>Undo last change of this card</button> <a href="/settings#${esc(own)}">Settings → ${esc(nameOf(own))}</a></p>`, saved);
  window.deskStrategies?.(box.querySelector('[data-strategies]'));   // dashboard/strategy_manager.js, for this one card
  const tell = text => { box.querySelector('.ds-said').textContent = text; window.deskNote(text, true); };
  box.onclick = async e => {
    const b = e.target.closest('button');
    if(!b || b.disabled || box.dataset.busy) return;
    const row = j.rows.find(r=>r.key===(b.dataset.save || b.dataset.reset));
    let body, url;
    if(row?.type==='keys' && b.dataset.save){
      const parts = [...b.closest('.ds-row').querySelectorAll('[data-part]')];
      if(parts.some(x=>!x.value)) return tell('Type all three parts. They are saved together.');
      if(!confirm(`Replace ${row.label}? The old key is not kept, so this cannot be undone.`)) return;
      body = {card:own, key:row.key, value:Object.fromEntries(parts.map(x=>[x.dataset.part,x.value]))};
    }else if(b.dataset.save){
      const raw = b.dataset.value ?? b.closest('.ds-row').querySelector('input,select').value;
      if(raw==='') return tell(row.type==='secret' ? 'Type the new key first.' : 'Type a value first.');
      if(row.type==='secret' && !confirm(`Replace ${row.label}? The old key is not kept, so this cannot be undone.`)) return;
      body = {card:own, key:row.key, value:row.type==='bool' ? raw==='true' : ['int','number'].includes(row.type) ? Number(raw) : raw};
    }else if(b.dataset.reset){
      if(['secret','keys'].includes(row.type) && !confirm(`Clear ${row.label}? It is not kept, so this cannot be undone.`)) return;
      body = {card:own, key:row.key, reset:true};
    }else if('undo' in b.dataset) body = {undo:true, card:own};
    else if('displaySave' in b.dataset){ const part = b.closest('[data-display]'); body = {card:'display', key:part.dataset.display, value:readDisplay(part)}; }
    else if('displayReset' in b.dataset) body = {card:'display', key:b.closest('[data-display]').dataset.display, reset:true};
    else if(b.dataset.action){ body = {card:own, action:b.dataset.action}; url = '/api/settings/action'; }
    else return;
    box.dataset.busy = 1;   // not disabled: that would throw the keyboard focus away
    const r = await send(body, url);
    delete box.dataset.busy;
    if(!r.ok) return tell(r.message);
    await window.deskPanel(box, card, {page, display, only, said:r.message, saved:url || 'undo' in b.dataset ? null : b.closest('[data-display],.ds-row')});
    window.deskDecorate();
    window.deskNote(r.message);
  };
  again();
};
let following;
function follow(box, card, how){   // while files are checked: look again every 2 s, as long as the panel is open
  clearTimeout(following);
  following = setTimeout(()=>{ if(box.isConnected && box.offsetParent!==null) window.deskPanel(box, card, {...how, quiet:true}); }, 2000);
}

// ---------- the panel on the right: a card's title opens it. Home has its own (index.html, route) ----------
window.deskSettings = function(box, cards, page=PAGE){   // the first card's settings, then those of the cards that stand inside its panel
  const at = card => S.cards[page]?.[card] ? page : Object.keys(S.cards).find(p=>S.cards[p][card]);   // a panel of Home also holds settings that belong to Training's page
  const known = [...new Set(cards)].filter(at);
  box.hidden = !known.length;
  box.innerHTML = known.map((card,i)=>i ? `<details class="ds-part"><summary>Settings · ${esc(window.deskTitle(card,nameOf(card,at(card))))}</summary><div></div></details>`
    : '<h3>Settings</h3><div><p>Reading the settings…</p></div>').join('');
  [...box.children].filter(el=>el.tagName!=='H3').forEach((el,i)=>{
    if(!i) return window.deskPanel(el, known[0], {page:at(known[0])});
    el.addEventListener('toggle', ()=>{ if(el.open) window.deskPanel(el.lastElementChild, known[i], {page:at(known[i])}); else el.lastElementChild.innerHTML = ''; });
  });
};
let side, opener;
function closed(){   // called at once, and again by the browser's own close event
  if(side.open || !opener) return;
  side.lastElementChild.innerHTML = '';   // a typed key never stays in the page
  document.body.classList.remove('ds-docked');
  document.querySelector(`[data-open="${CSS.escape(opener)}"]`)?.focus({preventScroll:true});   // the title may be drawn again meanwhile
  opener = null;
}
const closeSide = () => { if(side?.open){ side.close(); closed(); } };
function openSide(card, from){
  if(!side){
    side = document.createElement('dialog');
    side.className = 'ds-side'; side.setAttribute('aria-labelledby','ds-head');
    side.innerHTML = '<div class="ds-top"><h2 id="ds-head"></h2><button type="button" class="btn" data-close>Close</button></div><section class="ds-inline"></section>';
    side.addEventListener('click', e=>{ if(e.target===side || e.target.closest('[data-close]')) closeSide(); });
    side.addEventListener('close', closed);
    document.addEventListener('keydown', e=>{ if(e.key==='Escape') closeSide(); });
    document.body.append(side);
  }
  const page = document.documentElement.dataset.deskPage || PAGE, docked = matchMedia('(min-width:1100px)').matches;
  opener = card;
  side.querySelector('h2').textContent = window.deskTitle(card,nameOf(card,page));
  if(!side.open) docked ? side.show() : side.showModal();
  document.body.classList.toggle('ds-docked', docked);
  side.scrollTop = 0; side.querySelector('[data-close]').focus({preventScroll:true});
  window.deskSettings(side.lastElementChild, [card], page);
}
// Home: the whole card opens its panel. Not what works by itself, not an opened part, not words that are being selected.
const OWN_WORK = 'a,button,input,select,textarea,label,summary,details,table,[tabindex],[popover],dialog,#stripcard';   // the last one holds Stop and Pause
function openWhole(e){
  const card = window.deskOpen && e.type==='click' && !e.target.closest(OWN_WORK) && e.target.closest('main [data-card]');
  if(!card || String(getSelection()).trim() && getSelection().containsNode(card,true)) return;
  window.deskOpen(card.dataset.card);
}
function openCard(e){
  const head = e.target.closest?.('[data-open]'), control = e.target.closest?.('a,button,input,select,textarea,label');
  if(!head) return openWhole(e);
  if(control && control!==head && head.contains(control)) return;   // a control in the title keeps its own work
  if(e.type==='keydown' && (e.target!==head || !['Enter',' '].includes(e.key) || head.tagName==='BUTTON')) return;
  if(e.type==='click' && String(getSelection()) && getSelection().containsNode(head,true)) return;   // selecting the title's words
  if(e.type==='keydown') e.preventDefault();
  (window.deskOpen || openSide)(head.dataset.open);
}
document.addEventListener('click', openCard); document.addEventListener('keydown', openCard);

const MENU = {   // drawn as the icons of Home (engineIcon)
  '/':'<path d="M6 23 24 7l18 16M11 19v22h26V19M20 41V29h8v12"/>',
  '/trading':'<path d="M14 5v7m0 22v9M34 7v8m0 16v10"/><rect x="8" y="12" width="12" height="22" rx="2.5"/><rect x="28" y="15" width="12" height="16" rx="2.5"/>',
  '/strategies':'<circle cx="24" cy="24" r="14"/><circle cx="24" cy="24" r="5"/><path d="M24 3v8m0 26v8M3 24h8m26 0h8"/>',
  '/training':'<path d="M39 21a15.5 15.5 0 0 0-28-6M10 8v7h7M9 27a15.5 15.5 0 0 0 28 6m1 7v-7h-7"/><circle cx="24" cy="24" r="5"/>',
  '/settings':'<path d="M5 13h17m10 0h11M5 35h11m10 0h17"/><circle cx="27" cy="13" r="5"/><circle cx="21" cy="35" r="5"/>'};
document.querySelectorAll('.desk-menu a').forEach(a=>{ a.insertAdjacentHTML('afterbegin',`<svg viewBox="0 0 48 48" aria-hidden="true">${MENU[a.pathname]}</svg>`); if(a.pathname===path || a.pathname==='/' && !path) a.setAttribute('aria-current','page'); });
// The browser reads a page of the menu as soon as the pointer rests on its link
document.head.append(Object.assign(document.createElement('script'),{type:'speculationrules',textContent:'{"prefetch":[{"where":{"selector_matches":".desk-menu a"},"eagerness":"moderate"}]}'}));
const css = document.createElement('style');
css.textContent = `b,strong,h1,h2,h3,h4,h5{font-weight:600}
.desk-menu{order:9;margin-left:auto}   /* the place of the menu: the right corner. For the left: order:0;margin:0 */
.desk-menu{display:flex;flex-wrap:wrap;gap:4px}.desk-menu svg{flex:none;width:1.2em;height:1.2em;fill:none;stroke:currentColor;stroke-width:3.4;stroke-linecap:round;stroke-linejoin:round;opacity:.85}.desk-menu a{display:inline-flex;align-items:center;justify-content:center;gap:6px;min-height:38px;padding:4px 10px;border:1px solid transparent;border-radius:8px;color:var(--text);font:600 15px/1.2 var(--sans);text-decoration:none}.desk-menu a:hover{border-color:var(--g-edge-hi)}.desk-menu a[aria-current]{border-color:var(--accent);background:var(--line);color:#fff}.desk-menu a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media(max-width:760px){.desk-menu{position:fixed;inset:auto 0 0;z-index:30;display:grid;grid-template-columns:repeat(5,1fr);gap:2px;margin:0;padding:8px max(14px,env(safe-area-inset-right)) max(22px,env(safe-area-inset-bottom)) max(14px,env(safe-area-inset-left));border-top:1px solid var(--g-edge-hi);background:var(--panel)}.desk-menu a{flex-direction:column;gap:3px;min-width:0;min-height:60px;padding:5px 1px;border-radius:12px;font-size:13px}.desk-menu svg{width:1.7em;height:1.7em}body{padding-bottom:calc(76px + max(22px,env(safe-area-inset-bottom)))!important}body>header{padding:max(8px,env(safe-area-inset-top)) 16px 8px!important}}   /* clear of the round corners and the home bar of an iPhone */
.ds-off{display:none!important}.ds-open{min-height:32px;margin:0 12px 8px;padding:4px 12px}
[data-open]{cursor:pointer}[data-open]:not(button):hover{color:var(--accent)}[data-open]:focus-visible{outline:2px solid var(--accent);outline-offset:3px;border-radius:6px}
.ds-side{--w:clamp(340px,28vw,445px);position:fixed;inset:6px 0 0 auto;z-index:35;width:min(480px,calc(100% - 24px));max-width:none;max-height:none;height:auto;margin:0;padding:0 16px 16px;overflow-y:auto;overscroll-behavior:contain;box-sizing:border-box;color:var(--text);background:var(--panel);border:1px solid var(--g-edge-hi);border-right:0;border-bottom:0;border-radius:10px 0 0 0;box-shadow:-14px 0 32px #0007;font:500 16px/1.5 var(--sans)}.ds-side::backdrop{background:#0009}
@media(min-width:1100px){.ds-side{width:var(--w)}body.ds-docked{padding-right:clamp(340px,28vw,445px)}}
#desk-note{position:fixed;inset:74px 0 auto;width:min(720px,calc(100vw - 24px));max-height:60dvh;overflow:auto;box-sizing:border-box;margin:0 auto;padding:12px 14px;gap:12px;align-items:flex-start;justify-content:space-between;border:1px solid var(--accent);border-radius:10px;background:var(--panel2);color:var(--text);font:500 16px/1.5 var(--sans);white-space:pre-line}
#desk-note:popover-open{display:flex}#desk-note[data-bad]{border-color:var(--bad);background:#2b1720}#desk-note .btn{flex:none;min-height:32px;padding:4px 12px;border:1px solid var(--g-edge-hi);border-radius:8px;background:#ffffff12;color:var(--text);font:600 14px/1.2 var(--sans);cursor:pointer}@media(max-width:700px){#desk-note{top:12px}}
#drawer-settings{margin:14px 0 0;padding:10px 0 0;border-top:1px solid var(--line);font-size:16px}
.ds-dialog{width:min(860px,calc(100vw - 24px));max-height:calc(100dvh - 32px);margin:auto;padding:0;border:1px solid var(--g-edge-hi);border-radius:12px;background:var(--panel);color:var(--text);font:500 16px/1.5 var(--sans);overflow:auto;overscroll-behavior:contain}
.ds-dialog::backdrop{background:#000b}
.ds-dialog [hidden]{display:none}
.ds-dialog .sm-form input,.ds-dialog .sm-form select{min-width:0;width:100%}
.ds-dialog [data-preview]{white-space:pre-wrap;overflow-wrap:anywhere}
.ds-pin{width:min(420px,calc(100vw - 24px))}.ds-pin input,.ds-page .ds-row input{min-height:40px;padding:4px 10px;border:1px solid var(--g-edge-hi);border-radius:8px;background:var(--panel);color:var(--text);font:inherit}
.ds-top{position:sticky;top:0;z-index:2;display:flex;align-items:center;gap:12px;padding:12px 0 10px;background:var(--panel);border-bottom:1px solid var(--line)}
.ds-top h2{flex:1;margin:0;font:600 18px/1.3 var(--sans);color:#fff}.ds-body{padding:4px 18px 18px}
.ds-part{margin:14px 0 0;padding:12px 14px;border:1px solid var(--line);border-radius:12px;background:var(--panel2)}
.ds-part h4{margin:0 0 6px;font:600 16px/1.3 var(--sans);color:#fff}.ds-part p{margin:6px 0}.ds-part summary{cursor:pointer;min-height:28px}
.ds-row,.ds-field{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;padding:10px 0;border-top:1px solid var(--line)}
.ds-row:first-of-type,.ds-field:first-of-type{border-top:0}.ds-row>label:first-child{flex:1 1 170px}.ds-row small{flex:1 1 100%;color:var(--muted);font-size:13px;overflow-wrap:anywhere}.ds-row>label small{flex:none}
.ds-row input:not([type=checkbox]),.ds-row select,.ds-field input:not([type=checkbox]){flex:0 1 220px;min-width:0;min-height:36px;padding:4px 10px;border:1px solid var(--g-edge-hi);border-radius:8px;background:var(--panel);color:var(--text);font:inherit}
.ds-row[data-type=url] input,.ds-row[data-type=secret] input,.ds-row[data-type=keys] input{flex-basis:240px}.ds-field input[type=number]{flex:0 0 72px}.ds-row output{font-weight:600;overflow-wrap:anywhere}
.ds-check{display:inline-flex;align-items:center;gap:6px;min-height:36px}.ds-check input{width:18px;height:18px;min-width:0;min-height:0}
.ds-mark{padding:2px 10px;border:1px solid currentColor;border-radius:8px;font-size:13px;font-weight:600;color:var(--accent)}.ds-mark[data-mark=restart],.ds-mark[data-mark=saved]{color:var(--warn)}.ds-mark[data-mark=not_now]{color:var(--muted)}
.ds-dialog .btn,.ds-inline .btn,.ds-page .btn{min-height:36px;padding:4px 14px;border:1px solid var(--g-edge-hi);border-radius:8px;background:#ffffff12;color:var(--text);font:600 14px/1.2 var(--sans);cursor:pointer}
.ds-body a.btn,.ds-page a.btn{display:inline-flex;align-items:center;text-decoration:none}.ds-dialog .btn:disabled,.ds-inline .btn:disabled,.ds-page .btn:disabled{opacity:.45;cursor:not-allowed}.ds-dialog .btn:focus-visible,.ds-inline .btn:focus-visible,.ds-page .btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.ds-row .btn[aria-pressed=true]{border-color:var(--warn);color:var(--warn)}
.ds-said:empty{display:none}.ds-said{margin:10px 0 0;font-weight:600;color:var(--warn)}.ds-list{margin:6px 0;padding-left:18px;overflow-wrap:anywhere}.ds-list [data-state=refused]{color:var(--bad)}.ds-list [data-state=loaded]{color:var(--ok)}
.ds-worker{padding:10px 0;border-top:1px solid var(--line)}.ds-worker:first-child{border-top:0}.ds-worker>b::before{content:"";display:inline-block;width:9px;height:9px;margin-right:8px;border-radius:50%;background:var(--muted)}
.ds-worker[data-activity=working]>b::before{background:var(--ok)}.ds-worker[data-activity=coordinator]>b::before{background:var(--accent)}.ds-worker[data-activity=paused]>b::before{background:var(--warn)}.ds-worker[data-activity=unavailable]>b::before{background:var(--bad)}
.ds-worker .kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,150px),1fr));gap:6px 14px;margin-top:6px;white-space:normal}.ds-worker .kv span{display:block;color:var(--muted);font-size:13px}.ds-worker .kv b{font-weight:600;font-size:15px;overflow-wrap:anywhere}`;
document.head.append(css);
applyOrder(); window.deskDecorate();
document.querySelectorAll('[data-desk-inline]').forEach(el=>{ el.classList.add('ds-inline'); window.deskPanel(el, el.dataset.deskInline, {display:false}); });
window.deskGet = get; window.deskSend = send; window.deskPinNote = PIN_NOTE;
})();
