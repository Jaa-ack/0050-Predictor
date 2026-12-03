const targets = ['1','5','10','30'];
const states = {settled:'已結算',pending:'待到期',missing_report:'缺報',late:'遲報',incomplete:'正式行情待齊'};
const $ = id => document.getElementById(id);
const percent = (n,d) => d ? `${(100*n/d).toFixed(1)}%` : '—';

function row(values) {
  const node = document.createElement('tr');
  values.forEach((value,index) => {
    const cell = document.createElement(index===0?'th':'td');
    cell.textContent = value;
    if (index===0) cell.scope = 'row';
    node.append(cell);
  });
  return node;
}

function score(result) {
  return result?.matured ? `${result.correct}／${result.expected}` : (states[result?.state] ?? '—');
}

function render(results) {
  const dates = [...new Set(results.map(item=>item.date))].sort();
  const latest = dates.at(-1);
  if (!latest) {
    $('latest-caption').textContent = '尚未收到實際發報資料。';
    return;
  }
  const entries = new Map(results.map(item=>[`${item.date}|${item.target}`,item]));
  $('latest-caption').textContent = `${latest} · 20:00 盤後批次`;
  for (const card of $('latest-results').querySelectorAll('[data-target]')) {
    const current = entries.get(`${latest}|${card.dataset.target}`);
    card.querySelector('[data-score]').textContent = score(current);
    card.querySelector('[data-status]').textContent = current
      ? `${current.target_date} 到期 · 及時作答 ${current.answered}／${current.expected}${current.matured ? ` · ${states[current.state]}` : ''}`
      : '尚無批次資料';
  }
  $('totals').tBodies[0].replaceChildren(...targets.map(target => {
    const values = results.filter(r=>r.target===target && r.matured);
    const total = values.reduce((sum,r)=>({
      correct:sum.correct+r.correct, expected:sum.expected+r.expected, answered:sum.answered+r.answered
    }),{correct:0,expected:0,answered:0});
    return row([`T+${target}`,values.length,total.expected ? `${total.correct}／${total.expected}` : '—',
      percent(total.correct,total.expected),percent(total.answered,total.expected)]);
  }));
  $('daily').replaceChildren(...dates.reverse().map(day=>row([
    day,...targets.map(target=>score(entries.get(`${day}|${target}`)))
  ])));
  $('history').hidden = false;
}

try {
  const response = await fetch('/api/results',{cache:'no-store'});
  if (!response.ok) throw new Error('results_unavailable');
  render((await response.json()).results);
} catch {
  $('latest-caption').textContent = '目前無法讀取發報紀錄。';
}
