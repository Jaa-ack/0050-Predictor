const CELLS = ['date','target','target_date','matured','state','expected','correct','answered','known'];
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
  if (batch?.version !== 2 || Object.keys(batch).length !== 2 ||
      !Array.isArray(batch.results) || batch.results.length > 20) throw new Error('invalid_batch');
  const seen = new Set();
  for (const row of batch.results) {
    if (!row || Object.keys(row).length !== CELLS.length || !CELLS.every(k => Object.hasOwn(row,k)) ||
        !validDate(row.date) || row.date < '2026-12-03' || row.date > today ||
        !validDate(row.target_date) || row.target_date <= row.date || typeof row.matured !== 'boolean' ||
        !TARGETS.has(row.target) || !STATES.has(row.state) || row.expected !== 50 ||
        !['correct','answered','known'].every(k => Number.isInteger(row[k]) && row[k] >= 0 && row[k] <= 50) ||
        row.correct > Math.min(row.answered,row.known) ||
        (row.matured && row.target_date > today) ||
        (!row.matured && (row.correct !== 0 || row.known !== 0)) ||
        (row.state === 'pending' && row.matured) ||
        (['settled','incomplete'].includes(row.state) && !row.matured) ||
        (row.state === 'settled' && row.known !== 50) ||
        ((row.state === 'late' || row.state === 'missing_report') && row.answered !== 0) ||
        seen.has(`${row.date}|${row.target}`)) throw new Error('invalid_result');
    seen.add(`${row.date}|${row.target}`);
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

async function save(request, env) {
  const timestamp = request.headers.get('X-Paper-Timestamp');
  const signature = request.headers.get('X-Paper-Signature');
  if (!env.PAPER_WRITE_KEY || !/^\d{10}$/.test(timestamp ?? '') ||
      Math.abs(Date.now()/1000-Number(timestamp)) > 300 || !/^[a-f0-9]{64}$/.test(signature ?? '')) {
    return json({error:'unauthorized'},401);
  }
  let text;
  try { text = await bodyText(request); } catch { return json({error:'invalid_body'},400); }
  const key = await crypto.subtle.importKey(
    'raw',encode.encode(env.PAPER_WRITE_KEY),{name:'HMAC',hash:'SHA-256'},false,['verify']);
  const bytes = Uint8Array.from(signature.match(/../g),v => parseInt(v,16));
  if (!await crypto.subtle.verify('HMAC',key,bytes,signedMessage(timestamp,text))) {
    return json({error:'unauthorized'},401);
  }
  let rows;
  try {
    rows = parseBatch(JSON.parse(text),new Intl.DateTimeFormat('sv-SE',{timeZone:'Asia/Taipei'}).format(new Date()));
  } catch {
    return json({error:'invalid_batch'},400);
  }
  try {
    const updated = new Date().toISOString();
    const sql = `INSERT INTO horizon_results
      (date,target,target_date,matured,state,expected,correct,answered,known,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(date,target) DO UPDATE SET target_date=excluded.target_date, matured=excluded.matured,
        state=excluded.state, correct=excluded.correct,
        answered=excluded.answered, known=excluded.known, updated_at=excluded.updated_at
      WHERE horizon_results.target_date <> excluded.target_date OR horizon_results.matured <> excluded.matured
         OR horizon_results.state <> excluded.state OR horizon_results.correct <> excluded.correct
         OR horizon_results.answered <> excluded.answered OR horizon_results.known <> excluded.known`;
    if (rows.length) {
      await env.DB.batch(rows.map(row => env.DB.prepare(sql).bind(
        ...CELLS.map(k => k === 'matured' ? Number(row[k]) : row[k]),updated)));
    } else {
      await env.DB.prepare('SELECT count(*) AS records FROM horizon_results').first();
    }
    return json({accepted:rows.length});
  } catch {
    return json({error:'storage_unavailable'},503);
  }
}

export default {
  async fetch(request, env) {
    const path = new URL(request.url).pathname;
    if (path === '/api/settlements' && request.method === 'POST') return save(request,env);
    if (request.method !== 'GET') return json({error:'method'},405);
    if (path === '/api/results') {
      try {
        const {results} = await env.DB.prepare(
          'SELECT date,target,target_date,matured,state,expected,correct,answered,known,updated_at FROM horizon_results ORDER BY date,target').all();
        return json({results:results.map(row => ({...row,matured:Boolean(row.matured)}))});
      } catch { return json({error:'storage_unavailable'},503); }
    }
    const content = typeof SITE_ASSETS === 'object' ? SITE_ASSETS[path] : undefined;
    if (typeof content !== 'string' || !Object.hasOwn(types,path)) return json({error:'not_found'},404);
    return new Response(content,{headers:{...secure,'Content-Type':types[path]}});
  }
};
