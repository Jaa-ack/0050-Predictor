const targets = ['1','5','10','30'];
const states = {settled:'已結算',pending:'待到期',missing_report:'缺報',late:'遲報',incomplete:'正式行情待齊'};
const nightInputs = {beta:'夜盤 × 個股 beta',opening:'夜盤開盤備援',price_only:'純價量備援'};
const $ = id => document.getElementById(id);
const percent = (n,d) => d ? `${(100*n/d).toFixed(1)}%` : '—';

function wireDiagram() {
  const grid = $('network-grid');
  const diagram = grid.closest('figure');
  const tooltip = $('network-tooltip');
  const canvas = grid.querySelector('canvas');
  const ink = canvas.getContext('2d');
  const nodes = new Map([...diagram.querySelectorAll('[data-node]')].map(node=>[node.dataset.node,node]));
  const edges = [...nodes.values()].flatMap(to=>(to.dataset.from ?? '').split(' ').filter(Boolean)
    .map(key=>({from:nodes.get(key),to})));
  let active = null;
  let pinned = null;
  let hideTimer;
  let pointer;
  let related = new Set();

  function highlight(node) {
    related = new Set();
    if (node) {
      for (const [start,end] of [['from','to'],['to','from']]) {
        const queue = [node];
        const visited = new Set(queue);
        for (const next of queue) {
          for (const edge of edges.filter(edge=>edge[start]===next)) {
            related.add(edge);
            if (!visited.has(edge[end])) {
              visited.add(edge[end]);
              queue.push(edge[end]);
            }
          }
        }
      }
    }
    const neighbors = new Set([...related].flatMap(({from,to})=>[from,to]));
    for (const box of nodes.values()) {
      box.classList.toggle('is-related',neighbors.has(box));
      box.classList.toggle('is-active',box===node);
    }
    draw();
  }

  function draw() {
    if (!ink || !canvas.offsetWidth) return;
    const frame = canvas.getBoundingClientRect();
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(frame.width*scale);
    canvas.height = Math.round(frame.height*scale);
    ink.scale(scale,scale);
    for (const edge of edges) {
      if (!grid.contains(edge.from) || !grid.contains(edge.to)) continue;
      const a = edge.from.getBoundingClientRect();
      const b = edge.to.getBoundingClientRect();
      const side = Math.abs(a.left-b.left)<2;
      const x1 = a.right-frame.left;
      const x2 = (side ? b.right : b.left)-frame.left;
      const y1 = a.top+a.height/2-frame.top;
      const y2 = b.top+b.height/2-frame.top;
      const bend = side ? x1+12 : (x1+x2)/2;
      const optional = edge.from.matches('.optional-node,.training-node');
      const glow = related.has(edge);
      ink.strokeStyle = optional ? (glow ? '#e8ca8e' : '#a58e60') : (glow ? '#a5f1cf' : '#6a9989');
      ink.lineWidth = glow ? 2 : 1;
      ink.setLineDash(optional ? [4,4] : []);
      ink.beginPath();
      ink.moveTo(x1,y1);
      ink.bezierCurveTo(bend,y1,bend,y2,x2,y2);
      ink.stroke();
      if (glow) {
        const tip = side ? x2+5 : x2-5;
        ink.setLineDash([]);
        ink.beginPath();
        ink.moveTo(tip,y2-3);
        ink.lineTo(x2,y2);
        ink.lineTo(tip,y2+3);
        ink.stroke();
      }
    }
  }

  function positionTooltip() {
    if (!active) return;
    const box = active.getBoundingClientRect();
    const gap = 8;
    const roomBelow = innerHeight-box.bottom;
    const top = roomBelow >= tooltip.offsetHeight+gap ? box.bottom+gap : box.top-tooltip.offsetHeight-gap;
    tooltip.style.left = `${Math.max(12,Math.min(box.left,innerWidth-tooltip.offsetWidth-12))}px`;
    tooltip.style.top = `${Math.max(8,Math.min(top,innerHeight-tooltip.offsetHeight-8))}px`;
  }

  function view(node) {
    clearTimeout(hideTimer);
    if (active) active.removeAttribute('aria-describedby');
    active = node;
    tooltip.hidden = !node;
    if (node) {
      tooltip.querySelector('strong').textContent = node.querySelector('strong').textContent;
      tooltip.querySelector('p').textContent = node.dataset.detail;
      node.setAttribute('aria-describedby',tooltip.id);
      positionTooltip();
    }
    highlight(node);
  }

  function leave() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(()=>{
      if (!pinned && document.activeElement!==active) view(null);
    },250);
  }

  window.addEventListener('pointermove',event=>{
    if (event.pointerType==='touch' || (pointer?.x===event.clientX && pointer.y===event.clientY)) return;
    pointer = {x:event.clientX,y:event.clientY};
    const node = event.target.closest('[data-node]');
    if (node && diagram.contains(node) && !pinned && node!==active) view(node);
  },{passive:true});

  for (const node of nodes.values()) {
    node.addEventListener('pointerleave',leave);
    node.addEventListener('focus',()=>{ if (!pinned) view(node); });
    node.addEventListener('blur',leave);
    node.addEventListener('click',()=>{
      pinned = pinned===node ? null : node;
      view(pinned);
    });
  }
  tooltip.addEventListener('pointerenter',()=>clearTimeout(hideTimer));
  tooltip.addEventListener('pointerleave',leave);
  document.addEventListener('keydown',event=>{
    if (event.key==='Escape' && active) {
      pinned = null;
      view(null);
    }
  });
  document.addEventListener('pointerdown',event=>{
    if (active && !event.target.closest('[data-node],#network-tooltip')) {
      pinned = null;
      view(null);
    }
  });
  window.addEventListener('scroll',positionTooltip,{passive:true});
  new ResizeObserver(()=>{ draw(); positionTooltip(); }).observe(grid);
}

wireDiagram();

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
  const strategies = ['v1','v2'];
  results = results.map(item=>({...item,strategy:item.strategy ?? 'v1'}));
  const dates = [...new Set(results.map(item=>item.date))].sort();
  if (!dates.length) {
    $('latest-caption').textContent = '尚未收到實際發報資料。';
    return;
  }
  const entries = new Map(results.map(item=>[`${item.date}|${item.target}|${item.strategy}`,item]));
  const get = (date,target,strategy) => entries.get(`${date}|${target}|${strategy}`);
  function showDate(day) {
    $('latest-caption').textContent = `${day} · 20:00 盤後批次`;
    for (const card of $('latest-results').querySelectorAll('[data-target]')) {
      for (const model of card.querySelectorAll('[data-strategy]')) {
        const current = get(day,card.dataset.target,model.dataset.strategy);
        model.querySelector('[data-score]').textContent = current?.predicted_up != null && !current.matured
          ? `${current.predicted_up} 檔上漲` : score(current);
        model.querySelector('[data-status]').textContent = current
          ? [`${current.target_date} 到期`, `準時 ${current.answered}／${current.expected}`,
            current.matured ? states[current.state] : null, nightInputs[current.night_input],
            current.changed_calls != null ? `較 V1 改判 ${current.changed_calls} 檔` : null].filter(Boolean).join(' · ')
          : '尚無此日批次';
      }
    }
  }
  const selector=$('batch-day');
  for (const day of [...dates].reverse()) selector.add(new Option(day,day));
  selector.addEventListener('change',()=>showDate(selector.value));
  selector.closest('label').hidden = dates.length < 2;
  showDate(dates.at(-1));
  $('totals').tBodies[0].replaceChildren(...targets.map(target => {
    const matched=dates.filter(day=>strategies.every(s=>get(day,target,s)?.matured));
    const [before,after]=strategies.map(s=>matched.map(day=>get(day,target,s)).reduce((sum,r)=>({
      correct:sum.correct+r.correct,expected:sum.expected+r.expected,answered:sum.answered+r.answered
    }),{correct:0,expected:0,answered:0}));
    const delta=after.correct-before.correct;
    const rate=result=>result.expected ? `${percent(result.correct,result.expected)}（${result.correct}／${result.expected}）` : '—';
    return row([`T+${target}`,matched.length,rate(before),rate(after),matched.length ? `${delta>0?'+':''}${delta} 格` : '—',
      matched.length ? `${percent(before.answered,before.expected)}／${percent(after.answered,after.expected)}` : '—']);
  }));
  $('daily').replaceChildren(...dates.reverse().flatMap(day=>strategies.filter(s=>targets.some(h=>get(day,h,s)))
    .map(s=>row([day,s.toUpperCase(),...targets.map(h=>score(get(day,h,s)))]))));
  $('history').hidden = false;
}

try {
  const response = await fetch('/api/results?strategies=all',{cache:'no-store'});
  if (!response.ok) throw new Error('results_unavailable');
  render((await response.json()).results);
} catch {
  $('latest-caption').textContent = '目前無法讀取發報紀錄。';
}
