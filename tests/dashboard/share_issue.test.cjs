const test = require('node:test');
const assert = require('node:assert/strict');
const {report, link, blank} = require('../../dashboard/settings_share.js');

const catalog = {strategies:{breakout:'Breakout'}, symbols:['BTCUSDT','ETHUSDT']};
const input = {
  version:'464', strategy:'breakout', mode:'Test', costs:'Yes', trades:42,
  from:'2026-03-01', to:'2026-04-01', meanBps: 1.25, winRate:51,
  coins:['BTC', 'BTC', 'ETHUSDT', 'Fake Person', 'TEST-WORKSTATION', '192.0.2.31'],
  parameters:{min_range_bps:5, max_range_bps:null, min_dollar_volume:'FAKEKEY_123', account:'TEST_ACCOUNT',
    address:'192.0.2.31', folder:'C:/private/folder'},
  name:'Fake Person', path:'C:/private/folder', key:'FAKEKEY_123', amount:123, balance:123,
};

test('only the allow list enters the link and only explicit results are included', () => {
  const clean = report(catalog, input);
  assert.deepEqual(Object.keys(clean), ['version','strategy','settings','coins','period','mode','trades','costs']);
  assert.equal(clean.coins, 'BTC, ETHUSDT');
  assert.match(clean.settings, /Smallest minute range \(bps\): 5/);
  const url = new URL(link(clean));
  assert.equal(url.origin + url.pathname, 'https://github.com/AssassinxJack/Open-Trading-Engine/issues/new');
  assert.equal(url.searchParams.get('template'), 'share-settings.yml');
  for (const [k,v] of Object.entries(clean)) assert.equal(url.searchParams.get(k), v);
  const output = JSON.stringify([clean, url.href]);
  for (const v of ['FAKEKEY_123','Fake Person','C:/private/folder','192.0.2.31','TEST_ACCOUNT','TEST-WORKSTATION'])
    assert.ok(!output.includes(v));
  assert.equal(report(catalog, {...input, includeResults:true}).results,
    'Trades won (%): 51\nAverage result per trade (bps): 1.25');
  assert.deepEqual(report(catalog, {strategy:'constructor', version:'fake key', trades:-1, mode:'bad', costs:true,
    from:'2026-02-31', to:'2026-03-01', includeResults:'true'}), {});
});

test('long links open the blank form with no shared fields', () => {
  assert.equal(link({settings:'x'.repeat(2200)}), blank);
});
