const CELLS = ['date','target','target_date','matured','state','expected','correct','answered','known'];
const STRATEGY_CELLS = [...CELLS,'strategy','predicted_up','changed_calls','night_input'];
const STRATEGIES = new Set(['v1','v2','v3']);
const NIGHT_INPUTS = {
  v2: new Set(['beta','opening','price_only']),
  v3: new Set(['taifex_mis','missing']),
};
const TARGETS = new Set(['1','5','10','30']);
const STATES = new Set(['pending','settled','missing_report','late','incomplete']);
const encode = new TextEncoder();
const secure = {
  'Cache-Control':'no-store',
  'Content-Security-Policy':"default-src 'self'; script-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'none'",
  'X-Content-Type-Options':'nosniff',
  'Referrer-Policy':'no-referrer',
};
const types = {'/':'text/html; charset=utf-8','/showcase.css':'text/css; charset=utf-8',
  '/showcase.js':'text/javascript; charset=utf-8'};

function json(body, status=200) {
  return Response.json(body, {status,headers:secure});
}

function validDate(value) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const stamp = new Date(value);
  return Number.isFinite(+stamp) && stamp.toISOString().slice(0,10) === value;
}

export function parseBatch(batch, today) {
  if (![2,3,4].includes(batch?.version) || Object.keys(batch).length !== 2 ||
      !Array.isArray(batch.results) || batch.results.length > 20) throw new Error('invalid_batch');
  const transfer = batch.version === 4;
  const paired = batch.version !== 2;
  const expected = transfer ? 5 : 50;
  const fields = paired ? STRATEGY_CELLS : CELLS;
  const seen = new Set();
  for (const row of batch.results) {
    const slot = `${row?.strategy ?? 'v1'}|${row?.date}|${row?.target}`;
    if (!row || Object.keys(row).length !== fields.length || !fields.every(k => Object.hasOwn(row,k)) ||
        !validDate(row.date) || row.date < (transfer ? '2026-12-10' : '2026-12-03') || row.date > today ||
        !validDate(row.target_date) || row.target_date <= row.date || typeof row.matured !== 'boolean' ||
        !TARGETS.has(row.target) || !STATES.has(row.state) || row.expected !== expected ||
        !['correct','answered','known'].every(k => Number.isInteger(row[k]) && row[k] >= 0 && row[k] <= expected) ||
        row.correct > Math.min(row.answered,row.known) ||
        (row.matured && row.target_date > today) ||
        (!row.matured && (row.correct !== 0 || row.known !== 0)) ||
        (row.state === 'pending' && row.matured) ||
        (['settled','incomplete'].includes(row.state) && !row.matured) ||
        (row.state === 'settled' && row.known !== expected) ||
        ((row.state === 'late' || row.state === 'missing_report') && row.answered !== 0) ||
        (paired && (!STRATEGIES.has(row.strategy) ||
          !['predicted_up','changed_calls'].every(k => row[k] === null ||
              (row.answered > 0 && (transfer || row.answered === expected) &&
              Number.isInteger(row[k]) && row[k] >= 0 && row[k] <= row.answered)) ||
          (row.night_input !== null && (!Object.hasOwn(NIGHT_INPUTS,row.strategy) || row.target !== '1' ||
            row.answered !== 50 || !NIGHT_INPUTS[row.strategy].has(row.night_input))) ||
          (row.strategy === 'v1' && row.changed_calls !== null))) ||
        (transfer && (row.changed_calls !== null || row.night_input !== null)) || seen.has(slot)) throw new Error('invalid_result');
    seen.add(slot);
  }
  return batch.results;
}

export const signedMessage = (timestamp, body) => encode.encode(`${timestamp}\n${body}`);

async function bodyText(request) {
  const limit = 12000;
  if (!request.body || Number(request.headers.get('content-length')) > limit) throw new Error('body_size');
  const reader = request.body.getReader();
  const buffer = new Uint8Array(limit);
  let used = 0;
  while (true) {
    const {value,done} = await reader.read();
    if (done) break;
    if (used+value.length > limit) {
      await reader.cancel();
      throw new Error('body_size');
    }
    buffer.set(value,used);
    used += value.length;
  }
  return new TextDecoder('utf-8',{fatal:true}).decode(buffer.subarray(0,used));
}

async function save(request, env, version) {
  const timestamp = request.headers.get('X-Paper-Timestamp');
  const signature = request.headers.get('X-Paper-Signature');
  const signingKey = version === 2 ? env.PAPER_WRITE_KEY : env.PAPER_STRATEGY_WRITE_KEY;
  if (!signingKey || !/^\d{10}$/.test(timestamp ?? '') ||
      Math.abs(Date.now()/1000-Number(timestamp)) > 300 || !/^[a-f0-9]{64}$/.test(signature ?? '')) {
    return json({error:'unauthorized'},401);
  }
  let text;
  try { text = await bodyText(request); } catch { return json({error:'invalid_body'},400); }
  const key = await crypto.subtle.importKey(
    'raw',encode.encode(signingKey),{name:'HMAC',hash:'SHA-256'},false,['verify']);
  const bytes = Uint8Array.from(signature.match(/../g),v => parseInt(v,16));
  if (!await crypto.subtle.verify('HMAC',key,bytes,signedMessage(timestamp,text))) {
    return json({error:'unauthorized'},401);
  }
  let rows;
  const paired = version !== 2;
  try {
    const batch = JSON.parse(text);
    if (batch.version !== version) throw new Error('unexpected_schema');
    rows = parseBatch(batch,new Intl.DateTimeFormat('sv-SE',{timeZone:'Asia/Taipei'}).format(new Date()));
  } catch {
    return json({error:'invalid_batch'},400);
  }
  try {
    const updated = new Date().toISOString();
    const table = version === 4 ? 'horizon_transfer_results' : paired ? 'horizon_strategy_results' : 'horizon_results';
    const fields = paired ? STRATEGY_CELLS : CELLS;
    const identity = paired ? ['strategy','date','target'] : ['date','target'];
    const updates = fields.filter(k=>!identity.includes(k));
    const sql = `INSERT INTO ${table} (${fields.join(',')},updated_at) VALUES (${[...fields,'updated_at'].map(()=>'?').join(',')})
      ON CONFLICT(${identity.join(',')}) DO UPDATE SET ${updates.map(k=>`${k}=excluded.${k}`).join(',')},updated_at=excluded.updated_at
      WHERE ${updates.map(k=>`${table}.${k} IS NOT excluded.${k}`).join(' OR ')}`;
    if (rows.length) {
      await env.DB.batch(rows.map(row => env.DB.prepare(sql).bind(
        ...fields.map(k => k === 'matured' ? Number(row[k]) : row[k]),updated)));
    } else {
      await env.DB.prepare(`SELECT count(*) AS records FROM ${table}`).first();
    }
    return json({accepted:rows.length});
  } catch {
    return json({error:'storage_unavailable'},503);
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;
    if (path === '/api/settlements' && request.method === 'POST') return save(request,env,2);
    if (path === '/api/strategy-settlements' && request.method === 'POST') return save(request,env,3);
    if (path === '/api/transfer-settlements' && request.method === 'POST') return save(request,env,4);
    if (request.method !== 'GET') return json({error:'method'},405);
    if (path === '/api/transfer-results') {
      try {
        const {results} = await env.DB.prepare(`SELECT ${STRATEGY_CELLS.join(',')},updated_at
          FROM horizon_transfer_results ORDER BY date,CAST(target AS INTEGER),strategy`).all();
        return json({results:results.map(row => ({...row,matured:Boolean(row.matured)}))});
      } catch { return json({error:'storage_unavailable'},503); }
    }
    if (path === '/api/results') {
      try {
        const all = url.searchParams.get('strategies') === 'all';
        const legacy = `SELECT ${CELLS.join(',')},'v1' AS strategy,NULL AS predicted_up,NULL AS changed_calls,NULL AS night_input,updated_at
          FROM horizon_results old WHERE NOT EXISTS (SELECT 1 FROM horizon_strategy_results newer
            WHERE newer.strategy='v1' AND newer.date=old.date AND newer.target=old.target)`;
        const paired = `SELECT ${STRATEGY_CELLS.join(',')},updated_at FROM horizon_strategy_results`;
        const columns = (all ? STRATEGY_CELLS : CELLS).join(',');
        const {results} = await env.DB.prepare(`SELECT ${columns},updated_at FROM (${paired} UNION ALL ${legacy})
          ${all ? '' : "WHERE strategy='v1'"} ORDER BY date,CAST(target AS INTEGER),strategy`).all();
        return json({results:results.map(row => ({...row,matured:Boolean(row.matured)}))});
      } catch { return json({error:'storage_unavailable'},503); }
    }
    const content = typeof SITE_ASSETS === 'object' ? SITE_ASSETS[path] : undefined;
    if (typeof content !== 'string' || !Object.hasOwn(types,path)) return json({error:'not_found'},404);
    return new Response(content,{headers:{...secure,'Content-Type':types[path]}});
  }
};
