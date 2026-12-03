import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import worker, { parseBatch, signedMessage } from '../site/worker.mjs';

const row = {date:'2026-12-03',target:'1',target_date:'2026-12-04',matured:true,state:'settled',
  expected:50,known:50,answered:50,correct:44};
const endpoint = 'https://example.test/api/settlements';
const env = {PAPER_WRITE_KEY:'local-test-key',DB:{prepare(){assert.fail('Unexpected DB write');}}};

test('the first render explains each target before daily settlements are available', () => {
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
  }
});

test('every architecture box can receive focus and has its own detailed explanation', () => {
  const page = readFileSync(new URL('../site/index.html',import.meta.url),'utf8');
  const diagram = page.match(/<figure class="network"[\s\S]*?<\/figure>/)?.[0] ?? '';
  const boxes = [...diagram.matchAll(/<button[^>]*data-node="([^"]+)"[^>]*data-detail="([^"]+)"/g)];
  assert.equal(boxes.length,17);
  assert.equal(new Set(boxes.map(([,id])=>id)).size, boxes.length);
  assert.ok(boxes.every(([, , detail])=>detail.length>25));
  assert.match(diagram,/id="network-tooltip"[^>]*role="tooltip"/);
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

test('an unsigned request cannot publish any results', async () => {
  const result = await worker.fetch(new Request(endpoint,{method:'POST',body:JSON.stringify({version:2,results:[row]})}),env);
  assert.equal(result.status,401);
});

async function sign(rows, now=Date.now()) {
  const text = JSON.stringify({version:2,results:rows});
  const timestamp = String(Math.floor(now/1000));
  const key = await crypto.subtle.importKey('raw',new TextEncoder().encode(env.PAPER_WRITE_KEY),{name:'HMAC',hash:'SHA-256'},false,['sign']);
  const sig = await crypto.subtle.sign('HMAC',key,signedMessage(timestamp,text));
  return new Request(endpoint,{method:'POST',headers:{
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
});
