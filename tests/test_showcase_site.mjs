import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import worker, { parseBatch, signedMessage } from '../site/worker.mjs';
import { countDirections } from '../site/showcase.js';

const row = {date:'2026-12-10',target:'1',target_date:'2026-12-11',matured:false,
  state:'pending',issued_at:'2026-12-11T00:23:24.000Z',
  constituents:Array.from({length:50},(_,i)=>[String(1000+i),false,null]),
  transfers:['0050','1216','2002','2412','IX0001'].map(t=>[t,true,null])};
const site = 'https://example.test';
const keyText = 'local-only-test-key';
const endpoint = site+'/api/preopen-settlements';
const page = readFileSync(new URL('../site/index.html',import.meta.url),'utf8');
const packet = results => ({version:5,results});

test('the showcase has a single forecast, a day selector and expandable stock and transfer directions for each horizon', () => {
  assert.match(page,/盤前開盤方向預測/);
  assert.match(page,/id="batch-day"/);
  assert.match(page,/已停止定期發報與結算/);
  assert.match(page,/未結算的期限保留封存時的狀態/);
  assert.doesNotMatch(page,/\bV[123]\b|Top-3|data-arch-tab/);
  for (const horizon of ['1','5','10','30']) {
    const card = page.match(new RegExp(`<article[^>]*data-target="${horizon}"[^>]*>([\\s\\S]*?)</article>`))?.[1] ?? '';
    assert.match(card,/查看 50 檔成分股方向/);
    assert.match(card,/查看 5 個移轉標的方向/);
    assert.match(card,/預測方向.*實際開盤方向.*驗收/);
  }
  const diagram = page.match(/<figure class="network"[\s\S]*?<\/figure>/)?.[0] ?? '';
  const ids = new Set([...diagram.matchAll(/data-node="([^"]+)"/g)].map(match=>match[1]));
  assert.ok(ids.size >= 15);
  for (const [,from] of diagram.matchAll(/data-from="([^"]+)"/g)) {
    assert.ok(from.split(' ').every(id=>ids.has(id)));
  }
});

test('direction counts distinguish unknown answers, ties and misses', () => {
  assert.deepEqual(countDirections([['0050',false,false],['1216',true,null],['2002',null,true]]),
    {up:1,notUp:1,known:2,hits:1});
});

test('the direction endpoint accepts only public direction and outcome cells', () => {
  assert.deepEqual(parseBatch(packet([row]),'2026-12-11'),[row]);
  for (const invalid of [
    {...row, raw:{}},
    {...row, constituents:row.constituents.slice(0,49)},
    {...row, transfers:row.transfers.map((cell,index)=>index===0 ? ['0050',0.75,null] : cell)},
    {...row, transfers:row.transfers.map((cell,index)=>index===0 ? ['0050',true,true] : cell)},
    {...row, transfers:row.transfers.map((cell,index)=>index===0 ? ['1216',true,null] : cell)},
    {...row, issued_at:'2026-12-11T00:30:00.000Z'},
    {...row, issued_at:'2026-12-11T00:14:59.000Z'},
    {...row, date:'2026-12-12'},
  ]) assert.throws(()=>parseBatch(packet([invalid]),'2026-12-11'));
  const late = {...row, state:'late', issued_at:'2026-12-11T00:30:20.000Z',
    constituents:row.constituents.map(([ticker])=>[ticker,null,null]),
    transfers:row.transfers.map(([ticker])=>[ticker,null,null])};
  assert.deepEqual(parseBatch(packet([late]),'2026-12-11'),[late]);
  assert.throws(()=>parseBatch(packet([row,row]),'2026-12-11'));
  assert.throws(()=>parseBatch({version:3,results:[]},'2026-12-11'));
});

async function sign(rows) {
  const body = JSON.stringify(packet(rows));
  const stamp = String(Math.floor(Date.now()/1000));
  const key = await crypto.subtle.importKey('raw',new TextEncoder().encode(keyText),
    {name:'HMAC',hash:'SHA-256'},false,['sign']);
  const mac = await crypto.subtle.sign('HMAC',key,signedMessage(stamp,body));
  return new Request(endpoint,{method:'POST',body,headers:{
    'X-Paper-Timestamp':stamp,'X-Paper-Signature':Buffer.from(mac).toString('hex'),
  }});
}

test('signed publication stores one row per date and horizon and updates when official outcomes arrive',async t=>{
  t.mock.timers.enable({apis:['Date'],now:new Date('2026-12-11T08:40:00Z')});
  const store = new DatabaseSync(':memory:');
  t.after(()=>store.close());
  store.exec(readFileSync(new URL('../site/drizzle/0005_preopen_results.sql',import.meta.url),'utf8'));
  const env = {PAPER_STRATEGY_WRITE_KEY:keyText,DB:{
    prepare(sql) {
      const statement = store.prepare(sql);
      return {bind:(...args)=>()=>statement.run(...args),first:()=>statement.get(),
        all:()=>({results:statement.all()})};
    },
    batch:requests=>requests.forEach(request=>request()),
  }};
  const get = async () => (await (await worker.fetch(new Request(site+'/api/results'),env)).json()).results;
  assert.equal((await worker.fetch(new Request(endpoint,{method:'POST',body:'{}'}),env)).status,401);
  assert.equal((await worker.fetch(new Request(site+'/api/strategy-settlements',{method:'POST',body:'{}'}),env)).status,405);
  assert.equal((await worker.fetch(await sign([row]),env)).status,200);
  const first = await get();
  assert.deepEqual(first,[{...row,updated_at:'2026-12-11T08:40:00.000Z'}]);
  t.mock.timers.tick(1000);
  assert.equal((await worker.fetch(await sign([row]),env)).status,200);
  assert.deepEqual(await get(),first);
  const settled = {...row,matured:true,state:'settled',
    constituents:row.constituents.map(([ticker,prediction])=>[ticker,prediction,false]),
    transfers:row.transfers.map(([ticker,prediction])=>[ticker,prediction,true])};
  assert.equal((await worker.fetch(await sign([settled]),env)).status,200);
  assert.deepEqual(await get(),[{...settled,updated_at:'2026-12-11T08:40:01.000Z'}]);
});

test('historical scorecard explains the nested windows and displays one complete score per horizon', () => {
  const research = page.match(/<section id="research"[^>]*>([\s\S]*?)<\/section>/)?.[1] ?? '';
  assert.match(research,/126 日[\s\S]*前 126[\s\S]*49 個交易日/);
  assert.doesNotMatch(research,/待核對|126 日窗口<\/th>|%／\d+\.\d+%/);
  const constituents = research.match(/<table[^>]*>([\s\S]*?)<\/table>/)?.[1] ?? '';
  for (const h of ['1','5','10','30']) {
    assert.match(constituents,new RegExp(`T\\+${h}</th><td>\\d+\\.\\d+%</td><td>[\\d,]+／[\\d,]+</td>`));
  }
});
