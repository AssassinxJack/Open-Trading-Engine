// the Data sources of the Market Data Engine's panel (dashboard/data_sources.py). Live sources on top, each with its own feed
// and its link and key; the old data below, per source from which year to which year, with its buttons.
(function(){
'use strict';
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const count = n => Number(n).toLocaleString('en-US');
const today = t => new Date(t).toDateString()===new Date().toDateString();
const clock = t => !Number.isFinite(t) ? 'time not recorded' : new Date(t).toLocaleString('en-GB', {...(today(t) ? {} : {day:'numeric',month:'short',...(new Date(t).getFullYear()===new Date().getFullYear() ? {} : {year:'numeric'})}),hour:'2-digit',minute:'2-digit',second:today(t) ? '2-digit' : undefined});
const day = t => Number.isFinite(t) ? new Date(t).toLocaleDateString('en-GB', {day:'numeric',month:'short',year:'numeric',timeZone:'UTC'}) : 'unknown';
const year = t => Number.isFinite(t) ? new Date(t).getUTCFullYear() : '?';
const years = x => year(x.first)===year(x.last) ? year(x.first) : `${year(x.first)} to ${year(x.last)}`;
const STATE = {working:'Working',late:'Late',stopped:'Stopped',unknown:'No record'};
const EVERY = {'1m':'per minute','5m':'per 5 minutes','10m':'per 10 minutes','15m':'per 15 minutes','30m':'per 30 minutes','1h':'per hour','4h':'per 4 hours','1d':'per day','1s':'per second','30s':'twice a minute'};
let box, timer, view, busy = false, stale = false, looks = 0;

const set = (el, html) => { if(el.dsHtml!==html) el.innerHTML = el.dsHtml = html; };
const part = (item, name) => item.querySelector(`[data-part="${name}"]`);
function keep(list, rows, id, make){   // one element per source that stays: what is open stays open, and what is typed stays typed
  const old = new Map([...list.children].map(el=>[el.dataset.id,el]));
  rows.forEach((row,i)=>{
    const el = old.get(row[id]) || make(row);
    old.delete(row[id]);
    if(list.children[i]!==el) list.insertBefore(el, list.children[i] || null);
  });
  old.forEach(el=>el.remove());
}

// ---------- live ----------
const feedHtml = (row) => row.feed.length ? row.feed.map(f=>`<li><b>${esc(f.name)}</b><time>${f.day ? day(f.ts) : clock(f.ts)}</time><span>${esc(f.text)}</span></li>`).join('') : '<li><span>Nothing received yet.</span></li>';
function settingsHtml(row){
  const s = row.settings, off = s.why ? ' disabled' : '';
  if(!s.source || s.source!==row.id) return `<p><small>Link</small><br><code>${esc(s.link)}</code></p><p><small>${esc(s.why)}</small></p>`;
  return `<label>Link<input type="url" inputmode="url" autocomplete="off" spellcheck="false" data-link value="${esc(s.link)}"${off}></label>
    ${off ? '' : '<small>Keep keys out of the link.</small>'}
    ${s.key ? `<label>API key<input type="password" autocomplete="new-password" spellcheck="false" data-key placeholder="${s.key.set ? 'Saved'+(s.key.last4 ? ', ends in '+esc(s.key.last4) : '')+'. Type to replace it' : 'Not set'}"${off}></label>` : ''}
    <p class="src-buttons"><button type="button" class="btn" data-act="source_test"${off}>Test</button><button type="button" class="btn" data-act="source_save" disabled>Save</button>
      ${s.key?.set ? `<button type="button" class="btn" data-act="source_clear"${off}>Clear</button>` : ''}
      ${s.back ? `<button type="button" class="btn" data-act="source_back"${off}>Put back the old one</button>` : ''}</p>
    <p class="src-said" role="status"></p>
    <p><small>${s.why ? esc(s.why) : `Save works after a passed test.${s.key ? ' A new link needs its key typed again.' : ''}`}${s.key ? " Live's own note beside a signal, which decides nothing, still uses the desk's first link and key." : ''}${s.changed ? ' This is your own link, not the one the desk came with.' : ''}${s.back && s.back!==s.link ? ` The old one: ${esc(s.back)}` : ''}</small></p>`;
}
function liveItem(row){
  const el = document.createElement('details');
  el.className = 'src'; el.dataset.id = row.id;
  el.innerHTML = `<summary><i></i><span><b>${esc(row.name)}</b><small data-part="line"></small></span></summary>
    <p data-part="why"></p><h4>${row.id==='okx' ? 'Market feed and signals' : 'Live feed'}</h4><ol class="decision-tape src-feed" data-part="feed" tabindex="0" aria-label="${esc(row.name)}, live feed"></ol>
    <h4>Settings</h4><div class="src-settings" data-part="settings"></div>`;
  return el;
}
function drawLive(rows){
  const list = box.querySelector('[data-live]');
  keep(list, rows, 'id', liveItem);
  rows.forEach((row,i)=>{
    const el = list.children[i], settings = part(el,'settings');
    const state = row.state==='working' && !window.deskGreen({failed:stale}) ? 'unknown' : row.state;   // after a failed look nothing stays green
    el.dataset.state = state;
    const update = row.failed ? 'last good update' : 'last update';
    set(part(el,'line'), `<em>${state!==row.state ? 'Not known now' : STATE[row.state]}</em> · ${row.received_ms ? update+' '+clock(row.received_ms) : 'no update recorded'}`);
    set(part(el,'why'), `${esc(row.what)}${row.why ? `<br><span class="src-why">${esc(row.why)}</span>` : ''}`);
    set(part(el,'feed'), feedHtml(row));
    set(settings, settingsHtml(row));   // the same text is not drawn again, so what is typed stays
  });
  const n = rows.filter(r=>r.state==='working').length;
  box.querySelector('[data-sum]').textContent = window.deskGreen({failed:stale}) ? `${n} of ${rows.length} working` : 'Not known now';
}

// ---------- old ----------
const button = (what, label, why) => `<button type="button" class="btn" data-job="${what}"${why || view.refused ? ' disabled' : ''}>${label}</button>`;
const kindHtml = (k, local) => `<details data-kind="${esc(k.id)}"><summary>${esc(k.name)}${EVERY[k.interval] ? ' '+EVERY[k.interval] : ''} · ${count(k.count)} ${k.count===1 ? 'series' : 'coins or series'} · ${years(k)}</summary>
  <p class="src-path">${local ? `<button type="button" class="btn" data-folder="${esc(k.id)}">Open folder</button> opens on this PC` : `<small>The folder opens only on the POOL_LEAD itself: <code>${esc(view.old.folder+'\\'+k.id.replace('/','\\').replace(/\\$/,''))}</code></small>`}</p><div data-series></div></details>`;
function oldItem(row){
  const el = document.createElement('details');
  el.className = 'src'; el.dataset.id = row.source;
  el.innerHTML = `<summary><span><b>${esc(row.name)}</b><small data-part="line"></small></span></summary><p class="src-buttons" data-part="buttons"></p><p data-part="no"></p><div data-part="kinds"></div>`;
  return el;
}
function drawOld(){
  const old = view.old, list = box.querySelector('[data-old]');
  keep(list, old.sources, 'source', oldItem);
  old.sources.forEach((row,i)=>{
    const el = list.children[i], n = row.kinds.reduce((a,k)=>a+k.count,0);
    set(part(el,'line'), `${years(row)} · ${count(n)} ${n===1 ? 'series' : 'coins or series'}`);
    set(part(el,'buttons'), button('verify','Verify')+button('update','Update',row.no_update)+button('download','Download',row.no_download));
    set(part(el,'no'), `<small>${[view.refused, row.no_update && 'Update: '+row.no_update, row.no_download && 'Download: '+row.no_download].filter(Boolean).map(esc).join('<br>')}</small>`);
    const kinds = part(el,'kinds'), stamp = JSON.stringify([row.kinds, view.local, old.made_ms]);
    if(kinds.dsStamp!==stamp){
      const open = [...kinds.querySelectorAll('details[open]')].map(d=>d.dataset.kind);
      kinds.dsStamp = stamp; el.dsRows = null;
      kinds.innerHTML = row.kinds.map(k=>kindHtml(k, view.local)).join('');
      kinds.querySelectorAll('details').forEach(d=>{ if(open.includes(d.dataset.kind)) d.open = true; });
    }
  });
  set(box.querySelector('[data-bitcoin]'), old.bitcoin.length ? `<summary>Bitcoin: which exchange each period comes from</summary><p>No single exchange has every year.</p><ul>${old.bitcoin.map(b=>
    `<li><b>${esc(b.name)}</b> ${esc(b.symbol)} ${EVERY[b.interval]} · ${day(b.first)} to ${day(b.last)}</li>`).join('')}</ul>` : '');
  box.querySelector('[data-bitcoin]').hidden = !old.bitcoin.length;
  set(box.querySelector('[data-made]'), esc(old.why) || `From the store's own list, made ${clock(old.made_ms)}.`);
}
const gaps = ([, , , n, sparse]) => n==null ? 'gaps not counted: no fixed step' : !n ? 'no gaps' : sparse ? `${count(n)} periods without a trade` : `${count(n)} periods missing`;
async function drawSeries(details){
  const item = details.closest('[data-id]'), into = details.querySelector('[data-series]');
  if(into.childElementCount) return;
  into.innerHTML = '<p>Reading…</p>';
  try{
    item.dsRows ??= (async()=>{ const r = await fetch('/api/data-sources?old='+encodeURIComponent(item.dataset.id), {cache:'no-store'}); if(!r.ok) throw new Error('HTTP '+r.status); return (await r.json()).rows; })();
    const rows = (await item.dsRows)[details.dataset.kind] || [];
    into.innerHTML = `<ul class="src-series" tabindex="0">${rows.map(r=>`<li><b>${esc(r[0])}</b><span>${day(r[1])} to ${day(r[2])}</span><small>${gaps(r)}</small></li>`).join('')}</ul>`;
  }catch(e){ item.dsRows = null; into.innerHTML = ''; into.textContent = `The list could not be read (${e.message}). Close and open it to try again.`; }
}
function drawJob(){
  const j = view.job, el = box.querySelector('[data-job-now]');
  el.hidden = !j.state;
  if(!j.state) return;
  const share = j.state==='running' && j.total ? `<progress value="${j.done}" max="${j.total}" aria-label="Progress"></progress>` : '';
  set(el, `<b>${esc({verify:'Verify',update:'Update',download:'Download'}[j.what] || j.what)} · ${esc(j.name)}</b> <em data-job-state="${esc(j.state)}">${esc({running:'running',done:'ready',failed:'failed',stopped:'stopped'}[j.state] || j.state)}</em>
    <small>started ${clock(j.started_s*1000)}${j.ended_s ? ', ended '+clock(j.ended_s*1000) : ''}</small><p>${esc(j.said)}</p>${share}
    ${j.wrong?.length ? `<details><summary>What went wrong (${j.wrong.length>=30 ? 'the last 30' : j.wrong.length})</summary><ul>${j.wrong.map(w=>`<li>${esc(w)}</li>`).join('')}</ul></details>` : ''}`);
}

// ---------- together ----------
async function look(){
  clearTimeout(timer);
  if(!box?.isConnected || box.hidden) return;
  if(!document.hidden || !view){
    const good = view, mine = ++looks;   // an answer that was overtaken by a newer look says nothing any more
    try{
      const r = await fetch('/api/data-sources', {cache:'no-store'}), j = await r.json();
      if(!r.ok) throw new Error(j.message || 'HTTP '+r.status);
      if(mine!==looks) return;
      if(!Array.isArray(j.live) || !j.live.every(r=>r?.id && r.settings && Array.isArray(r.feed) && r.feed.every(Boolean)) || !Array.isArray(j.old?.sources) || !j.job) throw new Error('an incomplete answer');
      view = j; stale = false;
      box.querySelector('[data-error]').textContent = j.damaged;
      drawLive(j.live); drawJob(); drawOld();
    }catch(e){
      if(mine!==looks) return;
      box.querySelector('[data-error]').textContent = `The sources could not be read (${e.message}). What stands here is old. Trying again.`;
      view = good; stale = true; if(view) drawLive(view.live);   // never the answer that failed: drawing it again would fail again and end the looking
    }
  }
  clearTimeout(timer);
  timer = setTimeout(look, view?.job.state==='running' ? 3000 : 5000);
}
async function press(body, said){
  if(busy) return;
  busy = true;
  if(said) said.textContent = body.action==='source_test' ? 'Testing…' : 'One moment…';
  try{
    await window.deskGet('market_data');   // the page's token, and whether a PIN is needed
    const r = await window.deskSend({card:'market_data',...body}, '/api/settings/action');
    if(said?.isConnected) said.textContent = r.message;
    window.deskNote(r.message, !r.ok);
    return r.ok;
  }catch(e){ if(said?.isConnected) said.textContent = e.message; window.deskNote(e.message, true); }
  finally{ busy = false; }
}
async function click(e){
  const b = e.target.closest('button');
  if(!b || b.disabled) return;
  const item = b.closest('[data-id]'), source = item?.dataset.id;
  if(b.dataset.folder) return press({action:'open_folder', source, kind:b.dataset.folder});
  if(b.dataset.job){
    const name = item.querySelector('b').textContent, big = source.startsWith('binance-') && b.dataset.job!=='verify';
    if(big && !confirm(`${b.textContent} ${name}? This asks Binance's public archive for ${b.dataset.job==='update' ? 'new months of every coin that is here' : 'every coin and year that is missing here'}. It can take hours and many GB. It works at the lowest priority and stops when a training round opens.`)) return;
    await press({action:'data_job', what:b.dataset.job, source});
    return look();
  }
  const act = b.dataset.act;
  if(!act) return;
  if(act==='source_clear' && !confirm('Clear the Coinalyze key?')) return;
  const form = b.closest('.src-settings'), link = form.querySelector('[data-link]').value.trim(), key = form.querySelector('[data-key]')?.value || '', save = form.querySelector('[data-act="source_save"]');
  const good = await press(act==='source_test' || act==='source_save' ? {action:act, source, link, key} : {action:act, source}, form.querySelector('.src-said'));
  if(act==='source_test') save.disabled = !good || form.querySelector('[data-link]').value.trim()!==link || (form.querySelector('[data-key]')?.value || '')!==key;
  else if(good){ form.dsHtml = ''; look(); }   // drawn again from what is saved: the typed key is gone from the page
}
window.deskSources = function(el, on){
  clearTimeout(timer);
  el.hidden = !on;
  looks++;   // an answer still on its way belongs to the panel that was
  if(!on){ el.innerHTML = ''; view = null; return; }   // a typed key never stays in the page
  box = el; view = null; stale = false;
  el.innerHTML = `<div class="src-head"><h3>Live data sources</h3><span data-sum>Reading…</span></div><p class="src-why" data-error role="status"></p><div data-live></div>
    <div class="src-head"><h3>Old data</h3></div><p><small data-made></small></p><div class="src-job" data-job-now role="status" hidden></div><details class="src" data-bitcoin hidden></details><div data-old></div>`;
  el.onclick = click;
  el.oninput = e => { const form = e.target.closest('.src-settings'); if(form){ form.querySelector('[data-act="source_save"]').disabled = true; form.querySelector('.src-said').textContent = ''; } };
  if(!el.dsReady){ el.dsReady = true; el.addEventListener('toggle', e=>{ if(e.target.open && e.target.dataset?.kind) drawSeries(e.target); }, true); }
  look();
};
const css = document.createElement('style');
css.textContent = `#drawer-sources{margin:10px 0}#drawer-sources h3{margin:0;color:#fff;font-size:16px}#drawer-sources h4{margin:10px 0 4px;color:var(--soft);font-size:14px}#drawer-sources p{margin:6px 0}
.src-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin:14px 0 8px}.src-head span{color:var(--accent);font-size:14px}
.src{margin:0 0 8px;padding:0 10px;border:1px solid var(--line);border-radius:8px;background:var(--panel2);overflow-wrap:anywhere}.src[open]{padding-bottom:10px;border-color:var(--g-edge-hi)}
.src>summary{display:flex;align-items:center;gap:10px;min-height:44px;padding:4px 0;cursor:pointer;list-style:none;color:var(--text)}.src>summary::-webkit-details-marker{display:none}.src>summary>span{flex:1;min-width:0}
.src>summary::after{content:"";flex:none;width:8px;height:8px;margin-right:4px;border:solid var(--muted);border-width:0 2px 2px 0;transform:rotate(45deg)}.src[open]>summary::after{transform:rotate(225deg)}
.src summary b{display:block;font-weight:600}.src summary small{color:var(--muted);font-size:13px}.src summary em{font-style:normal;font-weight:600}.src>summary>i{flex:none;width:10px;height:10px;border-radius:50%;background:var(--muted)}
.src[data-state=working]>summary>i{background:var(--ok)}.src[data-state=working]>summary em{color:var(--ok)}.src[data-state=late]>summary>i{background:var(--warn)}.src[data-state=late]>summary em{color:var(--warn)}.src[data-state=stopped]>summary>i{background:var(--bad)}.src[data-state=stopped]>summary em{color:var(--bad)}
.src-why{color:var(--warn)}.src-why:empty{display:none}.src-feed,.src-series{max-height:260px;overflow:auto;overscroll-behavior:contain}
.src-settings label{display:block;margin:6px 0;color:var(--soft);font-size:14px}.src-settings input{display:block;box-sizing:border-box;width:100%;min-height:42px;margin-top:3px;padding:6px 10px;border:1px solid var(--g-edge-hi);border-radius:8px;background:var(--panel);color:var(--text);font:500 16px/1.3 var(--sans)}
.src-buttons{display:flex;flex-wrap:wrap;gap:8px}#drawer-sources .btn{min-height:40px;padding:6px 14px}#drawer-sources .btn:disabled,#drawer-sources input:disabled{opacity:.45;cursor:not-allowed}.src-said{font-weight:600;color:var(--warn)}.src-said:empty{display:none}
.src [data-kind]{margin-top:6px;border-top:1px solid var(--line)}.src [data-kind]>summary{padding:10px 0;cursor:pointer;color:var(--accent)}#drawer-sources .src-series{margin:0;padding:0;list-style:none}.src-series li{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:0 10px;padding:6px 0;border-top:1px solid var(--line);font-size:14px}.src-series small{grid-column:1/-1;color:var(--muted);font-size:13px}
.src-job{margin:0 0 10px;padding:10px 12px;border:1px solid var(--g-edge-hi);border-radius:8px;background:var(--panel);overflow-wrap:anywhere}.src-job progress{width:100%;accent-color:var(--accent)}.src-job em{font-style:normal;color:var(--accent)}.src-job em[data-job-state=failed],.src-job em[data-job-state=stopped]{color:var(--warn)}`;
document.head.append(css);
})();
