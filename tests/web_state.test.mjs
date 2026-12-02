import test from 'node:test';
import assert from 'node:assert/strict';

const state = await import('../src/twquant/static/state.js').catch(() => ({}));

test('forecast evidence distinguishes synthetic, replay, timely and legacy issuance',()=>{
  assert.equal(typeof state.forecastEvidence,'function');
  assert.equal(state.forecastEvidence({data_kind:'synthetic',is_replay:false}),'合成示範');
  assert.equal(state.forecastEvidence({data_kind:'historical',is_replay:true}),'歷史重播');
  assert.equal(state.forecastEvidence({data_kind:'historical',is_replay:false,issued_at:'2026-11-04T12:01Z',decision_ts:'2026-11-04T12:00Z'}),'即時簽發');
  assert.equal(state.forecastEvidence({data_kind:'historical',is_replay:false}),'簽發待核對');
  assert.equal(state.forecastEvidence({}),'簽發待核對');
});

test('holdout display never falls back to development metrics',()=>{
  assert.equal(typeof state.holdoutMetrics,'function');
  const development={by_horizon:{'1':{accuracy:.99}}};
  assert.equal(state.holdoutMetrics({metrics:development}),null);
  const reserved={by_horizon:{'1':{accuracy:.51}}};
  assert.equal(state.holdoutMetrics({metrics:{...development,sealed_holdout:{metrics:reserved}}}),reserved);
});

test('latest forecasts use decision timestamps rather than API ordering and retain the selected horizon', () => {
  assert.equal(typeof state.latestForecasts, 'function', 'chronological forecast selection must be available');
  const old = {ticker:'2330', horizon:1, anchor_date:'2025-01-02', decision_ts:'2025-01-02T09:00:00Z'};
  const latest = {...old, decision_ts:'2025-01-02T10:00:00Z'};
  const other = {...old,ticker:'2454'};
  assert.deepEqual(state.latestForecasts([old,{...old,horizon:5},latest,other],1),[latest,other]);
});

test('forecast filtering accepts ticker and Chinese company name without changing the source array', () => {
  assert.equal(typeof state.filterForecasts,'function');
  const rows=[{ticker:'2330',horizon:1},{ticker:'2454',horizon:1},{ticker:'2330',horizon:5}];
  assert.deepEqual(state.filterForecasts(rows,{horizon:1,query:' 台積 '}),[rows[0]]);
  assert.deepEqual(state.filterForecasts(rows,{horizon:5,query:'2330'}),[rows[2]]);
  assert.equal(rows.length,3);
});

test('formatters preserve real zero and withhold absent or nonfinite metrics', () => {
  assert.equal(typeof state.percent,'function');
  assert.equal(state.percent(0),'0.00%');
  for(const missing of [null,undefined,NaN,Infinity,'']) assert.equal(state.percent(missing),'—');
  assert.equal(state.decimal(-0.01234,3),'-0.012');
});

test('chart geometry preserves missing observations as gaps and handles a flat series', () => {
  assert.equal(typeof state.lineGeometry,'function');
  const result=state.lineGeometry([{v:1},{v:null},{v:1},{v:1}],['v'],{width:400,height:200});
  assert.equal((result.paths.v.match(/M/g)||[]).length,2);
  assert.ok(!/NaN|Infinity/.test(result.paths.v));
  assert.ok(result.max>result.min);
  assert.equal(state.lineGeometry([],['v']).paths.v,'');
});

test('explanations accept only a finite numeric baseline contribution and never evaluate source text', () => {
  assert.equal(typeof state.factors,'function');
  const source=JSON.stringify([{feature:'return_20',linear_contribution:-0.02},{feature:'invalid',linear_contribution:null}]);
  assert.deepEqual(state.factors(source),[{feature:'return_20',value:-0.02}]);
  assert.deepEqual(state.factors('not JSON'),[]);
});

test('snapshot endpoint paths contain no action endpoint and support an encoded ticker', () => {
  assert.equal(typeof state.endpoint,'function');
  assert.equal(state.endpoint({mode:'snapshot'},'prices','demo',{ticker:'2330'}),'./data/prices-2330.json');
  assert.equal(state.endpoint({mode:'snapshot'},'forecasts','demo'),'./data/forecasts.json');
  assert.throws(()=>state.endpoint({mode:'snapshot'},'session','demo'),/local|snapshot/i);
  assert.equal(state.endpoint({mode:'local'},'prices','demo',{ticker:'2330'}),'./api/prices?workspace=demo&ticker=2330');
});

test('gap filtering keeps completed work visible only under the matching status and priority', () => {
  assert.equal(typeof state.filterGaps,'function');
  const rows=[{priority:'P0',status:'pending'},{priority:'P1',status:'complete'},{priority:'P0',status:'blocked'}];
  assert.deepEqual(state.filterGaps(rows,'P0'),[rows[0],rows[2]]);
  assert.deepEqual(state.filterGaps(rows,'all'),rows);
});

test('transfer table keeps development and reserved metrics separate for the selected horizon',()=>{
  assert.equal(typeof state.transferRows,'function');
  const report={metrics:{transfer:{'1216':{tradable:true,by_horizon:{'1':{brier:.2}}}},sealed_holdout:{metrics:{transfer:{'IX0001':{tradable:false,by_horizon:{'1':{brier:.3}}}}}}}};
  assert.deepEqual(state.transferRows(report,1,'development').map(r=>r.ticker),['1216']);
  assert.equal(state.transferRows(report,1,'holdout')[0].tradable,false);
  assert.equal(state.transferRows(report,5,'holdout').length,0);
  assert.deepEqual(state.transferRows({},1,'holdout'),[]);
});

test('opening filters keep explicit misses distinct from unresolved outcomes', async () => {
  const { openingRows } = await import('../src/twquant/static/opening-state.js');
  const rows = [{ticker:'2330', correct: true}, {ticker:'2454', correct: false}, {ticker:'2317', correct:null}];
  assert.deepEqual(openingRows(rows, '聯發', 'all').map(row => row.ticker), ['2454']);
  assert.deepEqual(openingRows(rows, '', 'miss').map(row => row.ticker), ['2454']);
  assert.deepEqual(openingRows(rows, '', 'pending').map(row => row.ticker), ['2317']);
});

test('transfer instruments can be inspected without adding them to constituent results', async () => {
  const { openingRows } = await import('../src/twquant/static/opening-state.js');
  const rows = [{ticker:'2330', constituent:true, transfer:false},
    {ticker:'1216', constituent:true, transfer:true}, {ticker:'0050', constituent:false, transfer:true}];
  assert.deepEqual(openingRows(rows, '', 'all').map(row => row.ticker), ['2330','1216']);
  assert.deepEqual(openingRows(rows, '', 'transfer').map(row => row.ticker), ['1216','0050']);
});

test('the architecture highlights only the chosen source path', async () => {
  const { tracedEdges } = await import('../src/twquant/static/flow-state.js');
  const edges = [{from:'price',to:'snapshot'}, {from:'volume',to:'snapshot'}, {from:'snapshot',to:'model'},
    {from:'auction',to:'cutoff'}, {from:'cutoff',to:'model'}, {from:'model',to:'result'}];
  assert.deepEqual(tracedEdges(edges,'price').map(e=>e.from), ['price','snapshot','model']);
  assert.deepEqual(tracedEdges(edges,'cutoff').map(e=>e.from), ['auction','cutoff','model']);
});

test('opening evidence counts no replay or synthetic days toward prospective issuance', async () => {
  const { openingEvidence } = await import('../src/twquant/static/opening-state.js');
  assert.match(openingEvidence('snapshot', 'chronological_auction_comparison', true), /合成示範/);
  assert.match(openingEvidence('local', 'chronological_auction_comparison', true), /收件重播.*實際發報 0／126 日/);
  assert.match(openingEvidence('local', 'synthetic', true), /合成示範/);
  assert.match(openingEvidence('local', 'unknown', true), /待驗證/);
  assert.match(openingEvidence('local', 'chronological_auction_comparison', false), /待驗證/);
});

test('private delivery status is separate from the synthetic opening preview', async () => {
  const { deliveryStatus } = await import('../src/twquant/static/opening-state.js');
  const counts = {timely:1, due:3, planned:126, late:1, missing:1};
  assert.equal(deliveryStatus('snapshot', counts), '');
  assert.equal(deliveryStatus('local', null), '');
  assert.match(deliveryStatus('local', counts), /及時 1／126 日.*到期 3 日.*遲報 1 日.*缺報 1 日/);
});

test('the opening date caption identifies the synthetic demo window and routes real results', async () => {
  const { openingWindow } = await import('../src/twquant/static/opening-state.js');
  const days = [{date:'2026-11-09'}, {date:'2026-11-13'}];
  assert.equal(openingWindow('snapshot','synthetic',days),'合成示範 · 2026/11/09–11/13');
  assert.equal(openingWindow('local','chronological_auction_comparison',days),'收件重播 · 2026/11/09–11/13');
  assert.equal(openingWindow('local','unknown',[]),'尚無研究日期');
});
