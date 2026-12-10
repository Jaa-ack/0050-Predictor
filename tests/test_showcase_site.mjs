import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import worker, { parseBatch, signedMessage } from '../site/worker.mjs';

const row = {date:'2026-12-03',target:'1',target_date:'2026-12-04',matured:true,state:'settled',
  expected:50,known:50,answered:50,correct:44};
const endpoint = 'https://example.test/api/settlements';
const env = {PAPER_WRITE_KEY:'local-test-key',PAPER_STRATEGY_WRITE_KEY:'local-strategy-key',
  DB:{prepare(){assert.fail('Unexpected DB write');}}};

test('the showcase compares all three strategies and denominators for the five transfer targets', () => {
  const page = readFileSync(new URL('../site/index.html',import.meta.url), 'utf8');
  const section = page.match(/<section[^>]*id="transfers"[^>]*>([\s\S]*?)<\/section>/)?.[1] ?? '';
  assert.match(section, /歷史重建/);
  assert.match(section, /前瞻/);
  const history = section.match(/<table id="transfer-history">([\s\S]*?)<\/table>/)?.[1] ?? '';
  assert.match(history, /V1 盤後[\s\S]*V2 盤後[\s\S]*V3 盤前/);
  assert.match(history, /左 126 日／右 175 日/);
  for (const name of ['0050','1216','2002','2412','IX0001']) {
    const group = history.match(new RegExp(`<tbody data-transfer-ticker="${name}">([\\s\\S]*?)</tbody>`))?.[1] ?? '';
    const rows = [...group.matchAll(/<tr>(.*?)<\/tr>/g)].map(match=>match[1]);
    assert.equal(rows.length,4);
    for (const [index, [horizon, known]] of [[1,175],[5,171],[10,166],[30,146]].entries()) {
      assert.match(rows[index],new RegExp(`T\\+${horizon}</th>(?:<td[^>]*>\\d+\\.\\d+%／\\d+\\.\\d+%</td>){3}<td>126／${known}</td>`));
    }
  }
});

test('the first render explains each target and lists V1, V2, and V3 before daily settlements are available', () => {
  const page = readFileSync(new URL('../site/index.html',import.meta.url),'utf8');
  const predictions = [
    ['1', /下一交易日開盤.*T 日收盤/],
    ['5', /第 5 個交易日開盤.*T 日收盤/],
    ['10', /第 10 個交易日開盤.*T 日收盤/],
    ['30', /第 30 個交易日開盤.*T 日收盤/],
  ];
  for (const [target, question] of predictions) {
    const card = page.match(new RegExp(`<article[^>]*data-target="${target}"[^>]*>([\\s\\S]*?)</article>`))?.[1];
    assert.match(card ?? '',question);
    for (const strategy of ['v1','v2','v3']) {
      assert.match(card ?? '', new RegExp(`data-strategy="${strategy}"`));
    }
  }
});

test('the architecture section provides a V1/V2/V3 switcher with focusable explained nodes for every model', () => {
  const page = readFileSync(new URL('../site/index.html',import.meta.url),'utf8');
  for (const strategy of ['v1','v2','v3']) {
    assert.match(page, new RegExp(`role="tab"[^>]*data-arch-tab="${strategy}"`));
    const panel = page.match(new RegExp(`<div[^>]*data-arch-panel="${strategy}"[^>]*>([\\s\\S]*?)</div>\\s*(?=<!-- end-arch-panel-${strategy} -->)`))?.[1] ?? '';
    const overview = panel.match(/<dl class="arch-overview">([\s\S]*?)<\/dl>/);
    assert.ok(overview && overview.index < panel.indexOf('<figure'));
    assert.deepEqual([...overview[1].matchAll(/<dt>([^<]+)<\/dt>/g)].map(([,label])=>label),
      ['資料來源','核心模型','判定門檻','除息與備援']);
    const diagram = panel.match(/<figure class="network"[\s\S]*?<\/figure>/)?.[0] ?? '';
    assert.ok(diagram.length > 0, `Missing network figure for ${strategy}`);
    const boxes = [...diagram.matchAll(/<button[^>]*data-node="([^"]+)"[^>]*data-detail="([^"]+)"/g)];
    assert.ok(boxes.length >= 15, `Expected >= 15 nodes for ${strategy}, got ${boxes.length}`);
    const ids = new Set(boxes.map(([,id])=>id));
    assert.equal(ids.size, boxes.length);
    for (const [, fromList] of diagram.matchAll(/data-from="([^"]+)"/g)) {
      for (const sourceId of fromList.split(' ').filter(Boolean)) {
        assert.ok(ids.has(sourceId), `Dangling data-from="${sourceId}" in ${strategy} panel`);
      }
    }
    assert.ok(boxes.every(([, , detail])=>detail.length>25));
    assert.match(diagram,/class="network-tooltip"[^>]*role="tooltip"/);
    assert.match(panel,/<details class="model-weights">/);
  }
  const domIds = [...page.matchAll(/\sid="([^"]+)"/g)].map(([,id])=>id);
  assert.equal(new Set(domIds).size, domIds.length, 'Duplicate DOM id attributes found in site/index.html');
  const research = page.match(/<section[^>]*id="research"[^>]*>([\s\S]*?)<\/section>/)?.[1] ?? '';
  assert.match(research, /50 檔成分股的歷史回測/);
  assert.match(research, /126 個基準交易日[\s\S]*175 個基準交易日/);
  assert.match(research, /正式開盤價是否高於[\s\S]*原始收盤價/);
  assert.match(research, /6,203 格[\s\S]*價格調整為零[\s\S]*77\.14%/);
  assert.doesNotMatch(research, /壓力測試|區塊自助抽樣/);
  assert.doesNotMatch(page, /\bV7\b/);
  assert.match(page, /data-node="v2-h1" data-from="v2-direct"/);
  assert.doesNotMatch(page, /id="legacy-history"/);
});

test('the public result contract accepts aggregate counts and rejects a ticker or future date', () => {
  const body = {version:2,results:[row]};
  assert.deepEqual(parseBatch(body,'2026-12-04'),[row]);
  assert.throws(() => parseBatch({version:2,results:[{...row,ticker:'2330'}]},'2026-12-04'));
  assert.throws(() => parseBatch(body,'2026-12-02'));
  assert.throws(() => parseBatch({version:2,results:[{...row,correct:51}]},'2026-12-04'));
  assert.throws(() => parseBatch({version:2,results:[{...row,target:'opening'}]},'2026-12-04'));
  assert.throws(() => parseBatch(body,'2026-12-03'));
  const pending = {...row,matured:false,state:'pending',known:0,correct:0};
  assert.deepEqual(parseBatch({version:2,results:[pending]},'2026-12-03'),[pending]);
});

test('V1, V2, and V3 strategies may report the same slot without allowing provider or stock fields', () => {
  const a = {...row,strategy:'v1',predicted_up:46,changed_calls:null,night_input:null};
  const b = {...row,strategy:'v2',predicted_up:43,changed_calls:3,night_input:'price_only'};
  const c = {...row,strategy:'v3',predicted_up:41,changed_calls:5,night_input:'taifex_mis'};
  const cMissing = {...row,date:'2026-12-03',target:'1',strategy:'v3',predicted_up:40,changed_calls:6,night_input:'missing'};
  assert.deepEqual(parseBatch({version:3,results:[a,b,c]},'2026-12-04'),[a,b,c]);
  assert.deepEqual(parseBatch({version:3,results:[cMissing]},'2026-12-04'),[cMissing]);
  for (const invalid of [
    [a,a],
    [{...b,strategy:'other'}],
    [{...b,predicted_up:51}],
    [{...b,ticker:'2330'}],
    [{...c,night_input:'beta'}],
    [{...b,night_input:'taifex_mis'}],
    [{...c,target:'5',night_input:'taifex_mis'}],
    [{...a,changed_calls:1}],
  ]) {
    assert.throws(()=>parseBatch({version:3,results:invalid},'2026-12-04'));
  }
});

test('an unsigned request cannot publish any results', async () => {
  const result = await worker.fetch(new Request(endpoint,{method:'POST',body:JSON.stringify({version:2,results:[row]})}),env);
  assert.equal(result.status,401);
});

async function sign(rows, now=Date.now(), version=2) {
  const text = JSON.stringify({version,results:rows});
  const timestamp = String(Math.floor(now/1000));
  const secret = version === 2 ? env.PAPER_WRITE_KEY : env.PAPER_STRATEGY_WRITE_KEY;
  const key = await crypto.subtle.importKey('raw',new TextEncoder().encode(secret),{name:'HMAC',hash:'SHA-256'},false,['sign']);
  const sig = await crypto.subtle.sign('HMAC',key,signedMessage(timestamp,text));
  const url = version === 4 ? endpoint.replace('/settlements','/transfer-settlements')
    : version === 3 ? endpoint.replace('/settlements','/strategy-settlements') : endpoint;
  return new Request(url,{method:'POST',headers:{
    'X-Paper-Timestamp':timestamp,'X-Paper-Signature':Buffer.from(sig).toString('hex')
  },body:text});
}

test('signed settlements are readable and update the same record on correction', async t => {
  t.mock.timers.enable({apis:['Date'],now:new Date('2026-12-04T11:00:00Z')});
  const storage = new DatabaseSync(':memory:');
  t.after(()=>storage.close());
  storage.exec(readFileSync(new URL('../site/drizzle/0000_paper_results.sql',import.meta.url),'utf8'));
  storage.exec("INSERT INTO paper_results VALUES ('2026-12-03','opening','settled',50,44,50,50,'2026-12-03T11:00:00Z')");
  storage.exec(readFileSync(new URL('../site/drizzle/0001_horizon_results.sql',import.meta.url),'utf8'));
  storage.exec(readFileSync(new URL('../site/drizzle/0002_horizon_strategy_results.sql',import.meta.url),'utf8'));
  storage.exec(readFileSync(new URL('../site/drizzle/0003_horizon_strategy_results_v3.sql',import.meta.url),'utf8'));
  const DB = {
    prepare(sql) {
      const statement = storage.prepare(sql);
      return {bind:(...values)=>()=>statement.run(...values),first:()=>statement.get(),
        all:()=>({results:statement.all()})};
    },
    batch: runs=>runs.forEach(run=>run()),
  };
  const config = {...env,DB};
  const read = async () => (await (await worker.fetch(new Request('https://example.test/api/results'),config)).json()).results;
  const result = await worker.fetch(await sign([]),config);
  assert.equal(result.status,200);
  assert.deepEqual(await result.json(),{accepted:0});
  assert.deepEqual(await read(),[]);
  assert.equal((await worker.fetch(await sign([row],Date.now()-360000),config)).status,401);
  assert.deepEqual((await (await worker.fetch(await sign([row]),config)).json()),{accepted:1});
  const first = await read();
  assert.deepEqual(first,[{...row,updated_at:'2026-12-04T11:00:00.000Z'}]);
  t.mock.timers.tick(1000);
  await worker.fetch(await sign([row]),config);
  assert.deepEqual(await read(),first);
  await worker.fetch(await sign([{...row,correct:45}]),config);
  assert.deepEqual(await read(),[{...row,correct:45,updated_at:'2026-12-04T11:00:01.000Z'}]);
  const p1={...row,strategy:'v1',predicted_up:50,changed_calls:null,night_input:null,correct:46};
  const p2={...row,strategy:'v2',predicted_up:47,changed_calls:3,night_input:'price_only'};
  const p3={...row,strategy:'v3',predicted_up:44,changed_calls:6,night_input:'taifex_mis',correct:47};
  assert.equal((await worker.fetch(await sign([p1,p2,p3],Date.now(),3),config)).status,200);
  const all = await worker.fetch(new Request('https://example.test/api/results?strategies=all'),config);
  assert.deepEqual((await all.json()).results.map(x=>[x.strategy,x.correct,x.changed_calls,x.night_input]),
    [['v1',46,null,null],['v2',44,3,'price_only'],['v3',47,6,'taifex_mis']]);
  assert.equal((await read())[0].correct,46);
});

test('migration 0003 preserves existing V1 and V2 rows when upgrading to V3 schema', t => {
  const storage = new DatabaseSync(':memory:');
  t.after(()=>storage.close());
  storage.exec(readFileSync(new URL('../site/drizzle/0002_horizon_strategy_results.sql',import.meta.url),'utf8'));
  storage.exec(`INSERT INTO horizon_strategy_results VALUES
    ('v1','2026-12-04','1','2026-12-07',0,'pending',50,0,50,0,46,NULL,NULL,'2026-12-04T12:00:00Z'),
    ('v2','2026-12-04','1','2026-12-07',0,'pending',50,0,50,0,43,3,'price_only','2026-12-04T12:00:00Z')`);
  const saved = storage.prepare('SELECT * FROM horizon_strategy_results ORDER BY strategy').all();
  storage.exec(readFileSync(new URL('../site/drizzle/0003_horizon_strategy_results_v3.sql',import.meta.url),'utf8'));
  assert.deepEqual(storage.prepare('SELECT * FROM horizon_strategy_results ORDER BY strategy').all(),saved);
  storage.exec(`INSERT INTO horizon_strategy_results VALUES
    ('v3','2026-12-04','1','2026-12-07',0,'pending',50,0,50,0,41,5,'taifex_mis','2026-12-04T12:00:00Z')`);
  const rows = storage.prepare('SELECT strategy, changed_calls, night_input FROM horizon_strategy_results ORDER BY strategy').all();
  assert.deepEqual(rows.map(r=>[r.strategy,r.changed_calls,r.night_input]),[
    ['v1',null,null],
    ['v2',3,'price_only'],
    ['v3',5,'taifex_mis'],
  ]);
  assert.throws(()=>storage.exec(`INSERT INTO horizon_strategy_results VALUES
    ('v3','2026-12-04','5','2026-12-11',0,'pending',50,0,50,0,41,5,'taifex_mis','2026-12-04T12:00:00Z')`));
  assert.throws(()=>storage.exec(`INSERT INTO horizon_strategy_results VALUES
    ('v3','2026-12-07','1','2026-12-08',0,'pending',50,0,50,0,41,5,'beta','2026-12-07T12:00:00Z')`));
  storage.exec(`INSERT INTO horizon_strategy_results VALUES
    ('v3','2026-12-07','1','2026-12-08',0,'pending',50,0,50,0,41,5,'missing','2026-12-07T12:00:00Z')`);
});

test('showcase.js renders V1/V2/V3 results, switches architecture panels, and draws wires cleanly', async t => {
  const page = readFileSync(new URL('../site/index.html',import.meta.url),'utf8');
  const draws = {v1:0,v2:0,v3:0};

  class FakeClassList {
    constructor(el) { this.el = el; this.set = new Set(); }
    toggle(name, force) {
      const on = force === undefined ? !this.set.has(name) : Boolean(force);
      if (on) this.set.add(name); else this.set.delete(name);
      return on;
    }
    contains(name) { return this.set.has(name); }
  }

  class FakeEl {
    constructor(tag, attrs={}) {
      this.tagName = tag.toUpperCase();
      this.attrs = {...attrs};
      this.dataset = {};
      this.children = [];
      this.parent = null;
      this.listeners = new Map();
      this.style = {};
      this.hidden = 'hidden' in attrs;
      this.textContent = '';
      this.classList = new FakeClassList(this);
      this.id = attrs.id ?? '';
      this.value = '';
      this.options = [];
      for (const [k,v] of Object.entries(attrs)) {
        if (k.startsWith('data-')) {
          const camel = k.slice(5).replace(/-([a-z])/g,(_,c)=>c.toUpperCase());
          this.dataset[camel] = v;
        }
        if (k === 'class') v.split(/\s+/).filter(Boolean).forEach(c=>this.classList.set.add(c));
      }
    }
    append(...nodes) {
      for (const n of nodes) { n.parent = this; this.children.push(n); }
    }
    replaceChildren(...nodes) {
      this.children = [];
      this.append(...nodes);
    }
    add(opt) {
      this.options.push(opt);
      if (!this.value) this.value = opt.value;
    }
    getAttribute(k) { return this.attrs[k] ?? null; }
    setAttribute(k,v) { this.attrs[k] = String(v); }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    dispatch(type, event={}) {
      event.target = event.target ?? this;
      event.preventDefault = event.preventDefault ?? (()=>{});
      for (const fn of this.listeners.get(type) ?? []) fn(event);
    }
    focus() { fakeDoc.activeElement = this; }
    contains(other) {
      let cur = other;
      while (cur) { if (cur === this) return true; cur = cur.parent; }
      return false;
    }
    matches(sel) {
      return sel.split(',').some(part => {
        part = part.trim();
        if (part === '[hidden]') return this.hidden;
        if (part === '[data-node]') return 'node' in this.dataset;
        if (part === '.network-tooltip') return this.classList.contains('network-tooltip');
        if (part.startsWith('.')) return this.classList.contains(part.slice(1));
        return this.tagName === part.toUpperCase();
      });
    }
    closest(sel) {
      let cur = this;
      while (cur) { if (cur.matches(sel)) return cur; cur = cur.parent; }
      return null;
    }
    getBoundingClientRect() {
      return {left:this._x ?? 10, right:(this._x ?? 10)+120, top:this._y ?? 10, bottom:(this._y ?? 10)+40, width:120, height:40};
    }
    get offsetWidth() { return this.closest('[hidden]') ? 0 : 800; }
    get offsetHeight() { return this.closest('[hidden]') ? 0 : 120; }
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const c of node.children) {
          const hit = (
            (sel === '[data-node]' && 'node' in c.dataset) ||
            (sel === '[data-target]' && 'target' in c.dataset) ||
            (sel === '[data-strategy]' && 'strategy' in c.dataset) ||
            (sel === '[data-arch-tab]' && 'archTab' in c.dataset) ||
            (sel === '[data-arch-panel]' && 'archPanel' in c.dataset) ||
            (sel === '[data-score]' && 'score' in c.dataset) ||
            (sel === '[data-status]' && 'status' in c.dataset) ||
            (sel === 'canvas' && c.tagName === 'CANVAS') ||
            (sel === 'figure.network' && c.tagName === 'FIGURE' && c.classList.contains('network')) ||
            (sel === '.network-grid' && c.classList.contains('network-grid')) ||
            (sel === '.network-tooltip' && c.classList.contains('network-tooltip')) ||
            (sel === 'strong' && c.tagName === 'STRONG') ||
            (sel === 'p' && c.tagName === 'P')
          );
          if (hit) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
  }

  const root = new FakeEl('body');
  const byId = new Map();
  const reg = (el) => { if (el.id) byId.set(el.id, el); return el; };

  // Build results & track scaffolding matching site/index.html
  root.append(reg(new FakeEl('p', {id:'latest-caption'})));
  root.append(reg(new FakeEl('time', {id:'last-sync'})));
  root.append(reg(new FakeEl('span', {id:'track-scope'})));
  root.append(reg(new FakeEl('span', {id:'track-progress'})));
  const pickerLabel = new FakeEl('label', {hidden:''});
  const batchSelect = reg(new FakeEl('select', {id:'batch-day'}));
  pickerLabel.append(batchSelect);
  root.append(pickerLabel);

  const latestResults = reg(new FakeEl('div', {id:'latest-results'}));
  for (const target of ['1','5','10','30']) {
    const art = new FakeEl('article', {'data-target':target});
    for (const s of ['v1','v2','v3']) {
      const wrap = new FakeEl('div', {'data-strategy':s});
      wrap.append(new FakeEl('dd', {'data-score':''}), new FakeEl('dd', {'data-status':''}));
      art.append(wrap);
    }
    latestResults.append(art);
  }
  root.append(latestResults);

  const totals = reg(new FakeEl('table', {id:'totals'}));
  totals.tBodies = [new FakeEl('tbody')];
  root.append(totals);
  root.append(reg(new FakeEl('tbody', {id:'daily'})));
  root.append(reg(new FakeEl('p', {id:'transfer-status'})));
  root.append(reg(new FakeEl('div', {id:'transfer-live', hidden:''})));
  root.append(reg(new FakeEl('tbody', {id:'transfer-daily'})));
  root.append(reg(new FakeEl('details', {id:'history', hidden:''})));

  // Build tabs + real parsed panels & nodes from site/index.html
  for (const s of ['v1','v2','v3']) {
    const tab = reg(new FakeEl('button', {
      id:`arch-tab-${s}`, 'data-arch-tab':s, 'aria-selected': s==='v3' ? 'true' : 'false',
    }));
    root.append(tab);
    const panel = reg(new FakeEl('div', {
      id:`arch-panel-${s}`, 'data-arch-panel':s, ...(s==='v3' ? {} : {hidden:''}),
    }));
    const fig = new FakeEl('figure', {class:'network'});
    const grid = new FakeEl('div', {class:'network-grid'});
    const canvas = new FakeEl('canvas', {class:'network-wires'});
    canvas.getContext = () => ({
      setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
      setLineDash() {}, stroke() {},
      bezierCurveTo() { draws[s] += 1; },
    });
    grid.append(canvas);

    const panelHtml = page.match(new RegExp(`<div[^>]*data-arch-panel="${s}"[^>]*>([\\s\\S]*?)</div>\\s*(?=<!-- end-arch-panel-${s} -->)`))?.[1] ?? '';
    const gridHtml = panelHtml.match(/<div class="network-grid">([\s\S]*?)<div class="network-legend">/)?.[1] ?? '';
    let idx = 0;
    for (const m of panelHtml.matchAll(/<button[^>]*class="([^"]*)"[^>]*data-node="([^"]+)"(?:\s+data-from="([^"]+)")?[^>]*data-detail="([^"]+)"[^>]*><strong>([^<]+)<\/strong>/g)) {
      const [, cls, nodeId, fromList, detail, title] = m;
      const btn = new FakeEl('button', {class:cls, 'data-node':nodeId, ...(fromList ? {'data-from':fromList} : {}), 'data-detail':detail});
      btn._x = 20 + (idx % 4) * 200;
      btn._y = 20 + Math.floor(idx / 4) * 60;
      idx += 1;
      const strong = new FakeEl('strong');
      strong.textContent = title;
      btn.append(strong);
      if (gridHtml.includes(`data-node="${nodeId}"`)) grid.append(btn); else fig.append(btn);
    }
    const tooltip = reg(new FakeEl('div', {id:`network-tooltip-${s}`, class:'network-tooltip', hidden:''}));
    tooltip.append(new FakeEl('strong'), new FakeEl('p'));
    fig.append(grid, tooltip);
    panel.append(fig);
    root.append(panel);
  }

  const fakeDoc = {
    activeElement: null,
    getElementById: id => byId.get(id) ?? null,
    querySelectorAll: sel => root.querySelectorAll(sel),
    createElement: tag => new FakeEl(tag),
    addEventListener(type, fn) { root.addEventListener(type, fn); },
  };
  const browserEvents = new FakeEl('window');
  const hashes = [];
  const fakeWin = {
    devicePixelRatio: 1,
    location: {hash:'#method-v2'},
    history: {replaceState(state, title, hash) { hashes.push(hash); fakeWin.location.hash=hash; }},
    matchMedia: () => ({matches:false}),
    addEventListener: browserEvents.addEventListener.bind(browserEvents),
  };
  const payload = {
    results: [
      {strategy:'v1',date:'2026-12-08',target:'1',target_date:'2026-12-09',matured:true,state:'settled',expected:50,correct:25,answered:50,known:50,predicted_up:30,changed_calls:null,night_input:null},
      {strategy:'v1',date:'2026-12-10',target:'1',target_date:'2026-12-11',matured:true,state:'settled',expected:50,correct:29,answered:50,known:50,predicted_up:38,changed_calls:null,night_input:null},
      {strategy:'v2',date:'2026-12-10',target:'1',target_date:'2026-12-11',matured:true,state:'settled',expected:50,correct:31,answered:50,known:50,predicted_up:35,changed_calls:4,night_input:'opening'},
      {strategy:'v3',date:'2026-12-10',target:'1',target_date:'2026-12-11',matured:true,state:'settled',expected:50,correct:34,answered:50,known:50,predicted_up:33,changed_calls:9,night_input:'taifex_mis'},
      {strategy:'v1',date:'2026-12-11',target:'1',target_date:'2026-12-14',matured:false,state:'pending',expected:50,correct:0,answered:50,known:0,predicted_up:40,changed_calls:null,night_input:null},
      {strategy:'v2',date:'2026-12-11',target:'1',target_date:'2026-12-14',matured:false,state:'pending',expected:50,correct:0,answered:50,known:0,predicted_up:37,changed_calls:3,night_input:'price_only'},
      {strategy:'v3',date:'2026-12-11',target:'1',target_date:'2026-12-14',matured:false,state:'pending',expected:50,correct:0,answered:50,known:0,predicted_up:31,changed_calls:11,night_input:'taifex_mis'},
    ],
  };
  payload.results[1].updated_at = '2026-12-11T16:30:07.000Z';
  payload.results[6].updated_at = '2026-12-11T12:00:00.000Z';
  payload.results.push(...payload.results.slice(1,4).flatMap(item=>['5','10','30'].map(target=>({
    ...item, target, target_date:'2026-12-22', night_input:null,
  }))));

  const saved = {
    document: globalThis.document,
    window: globalThis.window,
    innerWidth: globalThis.innerWidth,
    innerHeight: globalThis.innerHeight,
    Option: globalThis.Option,
    ResizeObserver: globalThis.ResizeObserver,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    fetch: globalThis.fetch,
  };
  t.after(() => Object.assign(globalThis, saved));
  Object.assign(globalThis, {
    document: fakeDoc,
    window: fakeWin,
    innerWidth: 1280,
    innerHeight: 800,
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    ResizeObserver: class { observe() {} },
    requestAnimationFrame: fn => fn(),
    fetch: async path => ({ok:true, json: async () => path === '/api/transfer-results'
      ? {results:[{...payload.results[1],strategy:'v1',expected:5,correct:3,answered:5,known:5}]}
      : payload}),
  });

  await import(`../site/showcase.js?domtest=${Date.now()}`);

  assert.equal(byId.get('arch-panel-v2').hidden, false);
  assert.ok(draws.v2 > 0, 'Expected V2 canvas wires to draw on deep link');
  fakeWin.location.hash = '#method-v3';
  browserEvents.dispatch('hashchange');
  assert.equal(byId.get('arch-panel-v3').hidden, false);
  assert.equal(byId.get('arch-panel-v1').hidden, true);
  assert.equal(byId.get('arch-panel-v2').hidden, true);
  assert.ok(draws.v3 > 0, 'Expected V3 canvas wires to draw on initial load');

  // 2. Clicking a V3 node opens V3 tooltip; switching to V1 resets V3 tooltip & draws V1 wires
  const v3Node = byId.get('arch-panel-v3').querySelector('[data-node]');
  v3Node.dispatch('click');
  assert.equal(byId.get('network-tooltip-v3').hidden, false);

  byId.get('arch-tab-v1').dispatch('click');
  assert.equal(byId.get('network-tooltip-v3').hidden, true);
  assert.equal(byId.get('arch-panel-v1').hidden, false);
  assert.equal(byId.get('arch-panel-v3').hidden, true);
  assert.equal(byId.get('arch-tab-v1').getAttribute('aria-selected'), 'true');
  assert.deepEqual(hashes, ['#method-v1']);
  assert.ok(draws.v1 > 0, 'Expected V1 canvas wires to draw after tab switch');

  // 3. ArrowRight keyboard navigation moves V1 -> V2 and draws V2 wires
  byId.get('arch-tab-v1').dispatch('keydown', {key:'ArrowRight'});
  assert.equal(byId.get('arch-panel-v2').hidden, false);
  assert.equal(byId.get('arch-tab-v2').getAttribute('aria-selected'), 'true');
  assert.ok(draws.v2 > 0, 'Expected V2 canvas wires to draw after keyboard switch');
  assert.equal(fakeWin.location.hash, '#method-v2');
  fakeWin.location.hash = '#method-v3';
  browserEvents.dispatch('hashchange');
  assert.equal(byId.get('arch-tab-v3').getAttribute('aria-selected'), 'true');

  // 4. Scoreboard displays latest Top-3 cohort date (2026-12-11) while separating legacy 2026-12-08 rows
  assert.equal(byId.get('latest-caption').textContent, '2026-12-11 · V1／V2（20:00 盤後）與 V3（隔日 08:30 盤前）');
  assert.equal(byId.get('last-sync').textContent, '2026/12/12 00:30:07');
  assert.equal(byId.get('track-scope').textContent, 'V1／V2／V3 三強共同到期（2026-12-10 起）');
  assert.equal(byId.get('track-progress').textContent, '1／126 日');
  const t1Card = latestResults.querySelectorAll('[data-target]')[0];
  const v3Slot = t1Card.querySelectorAll('[data-strategy]')[2];
  assert.equal(v3Slot.querySelector('[data-score]').textContent, '31 檔上漲');
  assert.deepEqual(v3Slot.querySelector('[data-status]').children.map(c=>c.textContent),
    ['2026-12-14 到期','準時 50／50','待到期','期交所 MIS 夜盤','較 V1 改判 11 檔']);
  assert.equal(byId.get('transfer-live').hidden, false);
  assert.equal(byId.get('transfer-daily').children[0].children[2].textContent, '3／5 · 已知 5／5 · 準時 5／5');

  // 5. Switching batch selector to 2026-12-10 shows settled V1/V2/V3 scores
  batchSelect.value = '2026-12-10';
  batchSelect.dispatch('change');
  assert.equal(v3Slot.querySelector('[data-score]').textContent, '34／50');

  // 6. 3-way matched totals row for T+1 calculates V1/V2/V3 accuracy & deltas accurately (excluding legacy 12/08!)
  const t1Totals = totals.tBodies[0].children[0].children.map(c=>c.textContent);
  assert.deepEqual(t1Totals, [
    'T+1',
    1,
    '58.0%（29／50）',
    '62.0%（31／50）',
    '68.0%（34／50）',
    '+2／+5 格',
    '100.0%／100.0%／100.0%',
  ]);
  assert.equal(byId.get('daily').children.length, 6);

  payload.results = payload.results.filter(item=>item.strategy!=='v3');
  await import('../site/showcase.js?domtest=paired');
  assert.equal(byId.get('track-scope').textContent, 'V1／V2 共同到期（待 V3 首筆隔日 08:30 入帳）');
  assert.equal(byId.get('track-progress').textContent, '1／126 日');
  assert.equal(totals.tBodies[0].children[0].children[4].textContent, '—');

  payload.results = payload.results.filter(item=>item.strategy==='v1');
  await import('../site/showcase.js?domtest=baseline-only');
  assert.equal(byId.get('track-progress').textContent, '0／126 日');
  assert.equal(totals.tBodies[0].children[0].children[1].textContent, 0);
});

test('the new transfer results contract keeps its five aggregate slots separate', () => {
  const transfer = {...row,date:'2026-12-10',target_date:'2026-12-11',strategy:'v2',
    expected:5,known:5,answered:5,correct:3,predicted_up:2,changed_calls:null,night_input:null};
  assert.deepEqual(parseBatch({version:4,results:[transfer]},'2026-12-11'),[transfer]);
  assert.throws(()=>parseBatch({version:3,results:[transfer]},'2026-12-11'));
  assert.throws(()=>parseBatch({version:4,results:[{...transfer,ticker:'0050'}]},'2026-12-11'));
  const page = readFileSync(new URL('../site/index.html',import.meta.url), 'utf8');
  assert.match(page, /id="transfer-live"/);
});

test('signed transfer aggregates use the new table and remain outside constituent results', async t => {
  t.mock.timers.enable({apis:['Date'],now:new Date('2026-12-11T09:00:00Z')});
  const db = new DatabaseSync(':memory:');
  t.after(()=>db.close());
  for (const name of ['0001_horizon_results','0002_horizon_strategy_results',
    '0003_horizon_strategy_results_v3','0004_horizon_transfer_results']) {
    db.exec(readFileSync(new URL(`../site/drizzle/${name}.sql`,import.meta.url),'utf8'));
  }
  const config = {...env,DB:{
    prepare(sql) {
      const statement = db.prepare(sql);
      return {bind:(...args)=>()=>statement.run(...args),all:()=>({results:statement.all()})};
    },
    batch:runs=>runs.forEach(run=>run()),
  }};
  const aggregate = {...row,date:'2026-12-10',target_date:'2026-12-11',strategy:'v3',
    expected:5,answered:4,known:5,correct:3,state:'incomplete',predicted_up:2,changed_calls:null,night_input:null};
  const response = await worker.fetch(await sign([aggregate],Date.now(),4),config);
  assert.equal(response.status,200);
  const get = path => worker.fetch(new Request('https://example.test'+path),config).then(r=>r.json());
  assert.deepEqual((await get('/api/transfer-results')).results,[{...aggregate,updated_at:'2026-12-11T09:00:00.000Z'}]);
  assert.deepEqual((await get('/api/results?strategies=all')).results,[]);
});
