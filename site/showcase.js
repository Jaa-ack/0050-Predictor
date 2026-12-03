const targets = ['1','5','10','30'];
const states = {settled:'已結算',pending:'待到期',missing_report:'缺報',late:'遲報',incomplete:'正式行情待齊'};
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
