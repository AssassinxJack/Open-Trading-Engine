
// Build the GitHub fields from structured values. Never serialize a settings or results record.
(function () {
  'use strict';
  const base = 'https://github.com/AssassinxJack/Open-Trading-Engine/issues/new';
  const blank = base + '?template=share-settings.yml';
  const filters = {
    min_range_bps: 'Smallest minute range (bps)',
    max_range_bps: 'Largest minute range (bps)',
    min_dollar_volume: 'Smallest minute volume (USD)'
  };
  const dateOK = value => {
    if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
    const when = new Date(value);
    return Number.isFinite(+when) && when.toISOString().slice(0, 10) === value;
  };
  const bounded = (n, low, high) => Number.isFinite(n) && low <= n && n <= high;
  const tradesOK = n => Number.isSafeInteger(n) && bounded(n, 0, 1_000_000_000);
  const optionalNumber = value => value === '' ? undefined : Number(value);

  function report(catalog, input) {
    const out = {};
    if (typeof input.version === 'string' && /^\d{1,8}$/.test(input.version)) out.version = input.version;
    if (Object.hasOwn(catalog.strategies, input.strategy)) out.strategy = input.strategy;
    const settings = [];
    for (const [key, label] of Object.entries(filters)) {
      const n = input.parameters?.[key];
      if (bounded(n, 0, 1e12)) settings.push(label + ': ' + n);
      if (key === 'max_range_bps' && n === null) settings.push(label + ': no limit');
    }
    if (typeof input.hmm === 'boolean') settings.push('Bitcoin HMM: ' + (input.hmm ? 'On' : 'Off'));
    if (settings.length) out.settings = settings.join('\n');
    const known = new Set(catalog.symbols.flatMap(s => [s, s.replace(/USDT$/, '')]));
    const coins = Array.isArray(input.coins) ? [...new Set(input.coins.filter(coin => known.has(coin)))] : [];
    if (coins.length) out.coins = coins.join(', ');
    if (dateOK(input.from) && dateOK(input.to) && input.from <= input.to) out.period = input.from + ' to ' + input.to;
    if (['Demo', 'Live', 'Test'].includes(input.mode)) out.mode = input.mode;
    if (tradesOK(input.trades)) out.trades = String(input.trades);
    if (['Yes', 'No'].includes(input.costs)) out.costs = input.costs;
    if (input.includeResults === true) {
      const results = [];
      if (bounded(input.winRate, 0, 100)) results.push('Trades won (%): ' + +input.winRate.toFixed(4));
      if (bounded(input.meanBps, -1e9, 1e9)) results.push('Average result per trade (bps): ' + +input.meanBps.toFixed(4));
      if (results.length) out.results = results.join('\n');
    }
    return out;
  }

  function link(fields) {
    const url = blank + '&' + new URLSearchParams({title: 'Settings that worked', ...fields});
    return url.length <= 1800 ? url : blank;
  }

  if (typeof module !== 'undefined') module.exports = {report, link, blank};
  if (typeof window === 'undefined') return;

  const day = ms => bounded(ms, 0, 253402300799999) ? new Date(ms).toISOString().slice(0, 10) : '';
  const row = (label, name, input) => '<label>' + label + ' ' + input.replace('NAME', name) + '</label>';
  function open(data, result, opener) {
    const catalog = {...data.share, version: data.share.version.split(/\s+/)[0]};
    const box = document.createElement('dialog');
    box.className = 'ds-dialog';
    box.setAttribute('aria-label', 'Share what worked');
    box.innerHTML = '<form class="ds-body"><h3>Share what worked</h3>' +
      '<p>Review and edit the fields below. GitHub opens in a new tab. Send the issue there with your account.</p>' +
      '<div class="sm-form">' +
      row('Engine version', 'version', '<input name="NAME" inputmode="numeric" pattern="[0-9]{1,8}" maxlength="8">') +
      row('Strategy', 'strategy', '<select name="NAME" required><option value="">Choose a strategy</option></select>') +
      row('Mode', 'mode', '<select name="NAME"><option value="">Choose a mode</option><option>Demo</option><option>Live</option><option>Test</option></select>') +
      Object.entries(filters).map(([key, label]) => row(label, key, '<input type="number" min="0" max="1000000000000" step="any" name="NAME">')).join('') +
      '<div><label><span><input type="checkbox" name="no_max" style="width:auto"> No maximum minute range</span></label></div>' +
      row('Bitcoin HMM', 'hmm', '<select name="NAME"><option value="">Leave out</option><option>On</option><option>Off</option></select>') +
      row('Coins (comma separated)', 'coins', '<input name="NAME" list="share-coins" maxlength="1600" placeholder="BTC, ETH">') +
      '<datalist id="share-coins"></datalist>' +
      row('From (UTC)', 'from', '<input name="NAME" type="date">') +
      row('To (UTC)', 'to', '<input name="NAME" type="date">') +
      row('Number of trades', 'trades', '<input name="NAME" type="number" min="0" max="1000000000">') +
      row('Were trading costs counted?', 'costs', '<select name="NAME"><option value="">Choose Yes or No</option><option>Yes</option><option>No</option></select>') +
      '</div><p><label><input type="checkbox" name="include"> Include results</label></p>' +
      '<fieldset class="sm-form" data-results hidden disabled>' +
      row('Trades won (%)', 'winRate', '<input name="NAME" type="number" min="0" max="100" step="any">') +
      row('Average result per trade (bps)', 'meanBps', '<input name="NAME" type="number" min="-1000000000" max="1000000000" step="any">') +
      '</fieldset><details open><summary>GitHub fields</summary><pre class="sm-code" data-preview></pre></details>' +
      '<p role="status" data-said></p><div class="sm-row"><button type="submit" class="btn">Open GitHub form</button>' +
      '<button type="button" class="btn" data-copy hidden>Copy fields</button><button type="button" class="btn" data-close>Close</button></div></form>';
    const form = box.querySelector('form');
    const field = name => form.elements.namedItem(name);
    const set = (name, value) => { field(name).value = value ?? ''; };
    set('version', /^\d{1,8}$/.test(catalog.version) ? catalog.version : '');
    const catalogCoins = new Set(catalog.symbols.flatMap(s => [s, s.replace(/USDT$/, '')]));
    for (const [id, label] of Object.entries(catalog.strategies)) field('strategy').add(new Option(label, id));
    for (const symbol of catalog.symbols) box.querySelector('datalist').append(new Option(symbol.replace(/USDT$/, '')));

    const latest = data.rounds[0];
    const populate = () => {
      const id = field('strategy').value;
      const saved = latest?.strategies[id];
      const values = result ? saved?.parameters : data.rows.find(r => r.id === id)?.parameters;
      for (const key of Object.keys(filters)) set(key, bounded(values?.[key], 0, 1e12) ? values[key] : '');
      field('no_max').checked = values?.max_range_bps === null;
      field('include').checked = false;
      set('hmm', result ? '' : data.hmm ? 'On' : 'Off');
      const score = result ? saved?.result : null;
      set('mode', score ? 'Test' : '');
      set('costs', tradesOK(score?.trades) ? 'Yes' : '');
      set('trades', tradesOK(score?.trades) ? score.trades : '');
      set('from', score ? day(latest.window[0]) : '');
      set('to', score ? day(latest.window[1]) : '');
      set('winRate', bounded(score?.win_rate, 0, 1) ? +(score.win_rate * 100).toFixed(4) : '');
      set('meanBps', bounded(score?.mean_bps, -1e9, 1e9) ? +score.mean_bps.toFixed(4) : '');
    };
    const status = box.querySelector('[data-said]');
    const preview = box.querySelector('[data-preview]');
    const copy = box.querySelector('[data-copy]');
    function update() {
      const raw = name => field(name).value;
      const num = name => optionalNumber(raw(name));
      const coins = raw('coins').trim().toUpperCase().split(/[ ,]+/).filter(Boolean);
      field('coins').setCustomValidity(coins.every(c => catalogCoins.has(c)) ? '' :
        'Choose supported tickers from the coin list.');
      field('to').setCustomValidity(!raw('from') && !raw('to') ||
        dateOK(raw('from')) && dateOK(raw('to')) && raw('from') <= raw('to') ? '' : 'Enter both dates in order.');
      const parameters = Object.fromEntries(Object.keys(filters).map(k => [k, num(k)]));
      field('max_range_bps').disabled = field('no_max').checked;
      if (field('no_max').checked) parameters.max_range_bps = null;
      field('max_range_bps').setCustomValidity(parameters.max_range_bps > 0 &&
        parameters.max_range_bps > (parameters.min_range_bps ?? 0) || parameters.max_range_bps == null ?
        '' : 'The largest range must be greater than the smallest.');
      const includeResults = field('include').checked;
      const results = box.querySelector('[data-results]');
      results.hidden = results.disabled = !includeResults;
      const fields = report(catalog, {version:raw('version'), strategy: raw('strategy'), parameters, coins, from: raw('from'), to: raw('to'),
        mode: raw('mode'), trades: num('trades'), costs: raw('costs'), includeResults,
        hmm: raw('hmm') ? raw('hmm') === 'On' : undefined,
        winRate: num('winRate'), meanBps: num('meanBps')});
      const url = link(fields);
      preview.textContent = ['title: Settings that worked', ...Object.entries(fields).map(([k, v]) => k + ': ' + v)].join('\n');
      copy.hidden = url !== blank;
      status.textContent = url === blank ? 'The link is too long. Copy the fields, then open the empty GitHub form.' : '';
      return url;
    }

    field('strategy').addEventListener('change', () => { populate(); update(); });
    form.addEventListener('input', update);
    form.onsubmit = event => {
      event.preventDefault();
      const url = update();
      if (form.reportValidity()) window.open(url, '_blank', 'noopener,noreferrer');
    };
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(preview.textContent);
        status.textContent = 'Copied. Paste the fields into the empty GitHub form.';
      } catch {
        const selection = window.getSelection(), range = document.createRange();
        range.selectNodeContents(preview);
        selection.removeAllRanges();
        selection.addRange(range);
        status.textContent = 'The fields are selected. Use your browser’s copy command.';
      }
    };
    box.querySelector('[data-close]').onclick = () => box.close();
    box.addEventListener('close', () => { box.remove(); opener.focus(); }, {once: true});
    document.body.append(box);
    populate();
    update();
    box.showModal();
  }

  document.addEventListener('click', async event => {
    const button = event.target.closest('[data-share-settings]');
    if (!button || button.disabled) return;
    button.disabled = true;
    try {
      const response = await fetch('/api/settings/strategies', {cache: 'no-store'});
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || 'The strategy list is unavailable.');
      open(data, button.dataset.shareSettings === 'results', button);
    } catch (error) {
      window.deskNote(error.message, true);
    } finally {
      button.disabled = false;
    }
  });
}());
