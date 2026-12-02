const targets = {opening:'08:59 開盤方向','60':'10:00 首次變價 · 60 秒','300':'10:00 首次變價 · 300 秒'};
const order = ['opening','60','300'];
const states = {settled:'已結算',missing_report:'缺報',late:'遲報',observation_incomplete:'行情待核對',
  unverified_roster:'名單待核對',missing_official_answers:'正式答案未齊',invalid_report:'待查核'};
const $ = id => document.getElementById(id);
const number = new Intl.NumberFormat('zh-TW');
const localTime = new Intl.DateTimeFormat('zh-TW',{timeZone:'Asia/Taipei',month:'numeric',day:'numeric',
  hour:'2-digit',minute:'2-digit',hourCycle:'h23'});
const percent = (n,d) => d ? `${(100*n/d).toFixed(1)}%` : '—';

function cell(tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  if (tag === 'th') node.scope = 'row';
  return node;
}

function row(values) {
  const node = document.createElement('tr');
  values.forEach((value,index) => node.append(cell(index===0?'th':'td',value)));
  return node;
}

function score(result) {
  return result ? `${result.correct}／${result.expected}` : '—';
}

function render(results) {
  const dates = [...new Set(results.map(item=>item.date))];
  const latest = dates.at(-1);
  if (!latest) {
    $('latest-caption').textContent = '尚無已結算交易日。';
    return;
  }
  const entries = new Map(results.map(item=>[`${item.date}|${item.target}`,item]));
  $('latest-caption').textContent = `${latest} · 實盤紙上推演`;
  const updated = Math.max(...results.filter(item=>item.date===latest).map(item=>Date.parse(item.updated_at)));
  if (Number.isFinite(updated)) $('latest-caption').textContent += ` · ${localTime.format(updated)} 更新`;
  $('latest-results').replaceChildren(...order.map(target => {
    const current = entries.get(`${latest}|${target}`);
    const card = document.createElement('article');
    card.className = 'result';
    card.append(cell('h3',targets[target]),cell('strong',score(current)));
    card.append(cell('span',current ? `${states[current.state]} · 及時作答 ${current.answered}／${current.expected}`
      : '此目標尚無已結算結果'));
    return card;
  }));
  $('totals').tBodies[0].replaceChildren(...order.map(target => {
    const values = results.filter(r=>r.target===target);
    const sums = values.reduce((total,r)=>({
      correct:total.correct+r.correct, expected:total.expected+r.expected, answered:total.answered+r.answered
    }),{correct:0,expected:0,answered:0});
    return row([targets[target],number.format(values.length),sums.expected ? score(sums) : '—',
      percent(sums.correct,sums.expected),percent(sums.answered,sums.expected)]);
  }));
  $('daily').replaceChildren(...dates.reverse().map(day=>row([
    day,...order.map(target=>score(entries.get(`${day}|${target}`)))
  ])));
  $('history').hidden = false;
}

async function load() {
  try {
    const response = await fetch('/api/results',{cache:'no-store'});
    if (!response.ok) throw new Error('result_unavailable');
    render((await response.json()).results);
  } catch {
    $('latest-caption').textContent = '目前無法讀取盤後成績，請稍後重新整理。';
  }
}
void load();
