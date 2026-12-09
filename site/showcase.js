const targets = ['1','5','10','30'];
const allStrategies = ['v1','v2','v3'];
const protocolDays = 126;
const COHORT_START = '2026-12-10';
const states = {settled:'已結算',pending:'待到期',missing_report:'缺報',late:'遲報',incomplete:'正式行情待齊'};
const top3NightInputs = {
  beta:'19:50 夜盤',
  opening:'19:50 夜盤開盤',
  price_only:'純價量備援',
  taifex_mis:'期交所 MIS 夜盤',
  missing:'08:30 缺夜盤備援',
};
const $ = id => document.getElementById(id);
const percent = (n,d) => d ? `${(100*n/d).toFixed(1)}%` : '—';
const taipeiTime = new Intl.DateTimeFormat('zh-TW', {
  timeZone:'Asia/Taipei',year:'numeric',month:'2-digit',day:'2-digit',
  hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23',
});

function wireDiagram(diagram) {
  const grid = diagram.querySelector('.network-grid');
  const tooltip = diagram.querySelector('.network-tooltip');
  const canvas = grid.querySelector('canvas');
  const ink = canvas.getContext('2d');
  const nodes = new Map([...diagram.querySelectorAll('[data-node]')].map(node=>[node.dataset.node,node]));
  const edges = [...nodes.values()].flatMap(to=>(to.dataset.from ?? '').split(' ').filter(Boolean)
    .map(key=>({from:nodes.get(key),to})).filter(edge=>edge.from));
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
    ink.setTransform(scale,0,0,scale,0,0);
    ink.clearRect(0,0,frame.width,frame.height);
    const stacked = window.matchMedia('(max-width: 750px)').matches;
    for (const edge of edges) {
      if (!grid.contains(edge.from) || !grid.contains(edge.to)) continue;
      const a = edge.from.getBoundingClientRect();
      const b = edge.to.getBoundingClientRect();
      const vertical = stacked && (a.bottom <= b.top || b.bottom <= a.top);
      const down = a.top <= b.top;
      const side = Math.abs(a.left-b.left)<2;
      const x1 = (vertical ? a.left+a.width/2 : a.right)-frame.left;
      const x2 = (vertical ? b.left+b.width/2 : (side ? b.right : b.left))-frame.left;
      const y1 = (vertical ? (down ? a.bottom : a.top) : a.top+a.height/2)-frame.top;
      const y2 = (vertical ? (down ? b.top : b.bottom) : b.top+b.height/2)-frame.top;
      const optional = edge.from.matches('.optional-node,.training-node');
      const glow = related.has(edge);
      ink.strokeStyle = optional ? (glow ? '#e8ca8e' : '#a58e60') : (glow ? '#a5f1cf' : '#6a9989');
      ink.lineWidth = glow ? 2 : 1;
      ink.setLineDash(optional ? [4,4] : []);
      ink.beginPath();
      ink.moveTo(x1,y1);
      if (vertical) {
        const middle = (y1+y2)/2;
        ink.bezierCurveTo(x1,middle,x2,middle,x2,y2);
      } else {
        const bend = side ? x1+12 : (x1+x2)/2;
        ink.bezierCurveTo(bend,y1,bend,y2,x2,y2);
      }
      ink.stroke();
      if (glow) {
        const tipX = x2+(vertical ? 0 : (side ? 5 : -5));
        const tipY = y2+(vertical ? (down ? -5 : 5) : 0);
        ink.setLineDash([]);
        ink.beginPath();
        ink.moveTo(tipX-(vertical ? 3 : 0),tipY-(vertical ? 0 : 3));
        ink.lineTo(x2,y2);
        ink.lineTo(tipX+(vertical ? 3 : 0),tipY+(vertical ? 0 : 3));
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

  function reset() {
    pinned = null;
    view(null);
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
    if (diagram.closest('[hidden]')) return;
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
    if (event.key==='Escape' && active) reset();
  });
  document.addEventListener('pointerdown',event=>{
    if (active && !event.target.closest('[data-node],.network-tooltip')) reset();
  });
  window.addEventListener('scroll',positionTooltip,{passive:true});
  new ResizeObserver(()=>{ draw(); positionTooltip(); }).observe(grid);
  return {draw,reset};
}

function wireArchitectureSwitcher() {
  const tabs = [...document.querySelectorAll('[data-arch-tab]')];
  const panels = new Map([...document.querySelectorAll('[data-arch-panel]')].map(panel=>[
    panel.dataset.archPanel,
    {panel,diagram:wireDiagram(panel.querySelector('figure.network'))},
  ]));

  function select(strategy, {focusTab=false, remember=false}={}) {
    if (!panels.has(strategy)) return;
    for (const tab of tabs) {
      const selected = tab.dataset.archTab === strategy;
      tab.setAttribute('aria-selected',String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (selected && focusTab) tab.focus();
    }
    for (const [key,entry] of panels.entries()) {
      const active = key === strategy;
      entry.panel.hidden = !active;
      if (!active) entry.diagram.reset();
      if (active) requestAnimationFrame(()=>entry.diagram.draw());
    }
    const hash = `#method-${strategy}`;
    if (remember && window.location.hash !== hash) {
      window.history.replaceState(window.history.state,'',hash);
    }
  }

  for (const [index,tab] of tabs.entries()) {
    tab.addEventListener('click',()=>select(tab.dataset.archTab,{remember:true}));
    tab.addEventListener('keydown',event=>{
      const next = {
        ArrowRight:tabs[(index+1)%tabs.length],
        ArrowLeft:tabs[(index-1+tabs.length)%tabs.length],
        Home:tabs[0],End:tabs.at(-1),
      }[event.key];
      if (!next?.dataset) return;
      event.preventDefault();
      select(next.dataset.archTab,{focusTab:true,remember:true});
    });
  }
  const fromHash = ()=>window.location.hash.match(/^#method-(v[123])$/)?.[1];
  const initial = tabs.find(tab=>tab.getAttribute('aria-selected')==='true')?.dataset.archTab ?? tabs[0]?.dataset.archTab;
  select(fromHash() ?? initial);
  window.addEventListener('hashchange',()=>select(fromHash()));
}

wireArchitectureSwitcher();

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

function showSyncTime(results) {
  const latest = Math.max(...results.map(item=>Date.parse(item.updated_at)).filter(Number.isFinite));
  const time = $('last-sync');
  if (Number.isFinite(latest)) {
    time.dateTime = new Date(latest).toISOString();
    time.textContent = taipeiTime.format(latest);
  }
}

function slotBadges(current) {
  const labels = current ? [
    ['meta',`${current.target_date} 到期`],
    ['meta',`準時 ${current.answered}／${current.expected}`],
    [current.state,states[current.state]],
    ['source',top3NightInputs[current.night_input]],
    ['change',current.changed_calls == null ? null : `較 V1 改判 ${current.changed_calls} 檔`],
  ] : [['meta','待發報（V3 於隔日 08:30 前發報）']];
  return labels.filter(([,label])=>label).map(([kind,label])=>{
    const badge = document.createElement('span');
    badge.className = `result-badge badge-${kind}`;
    badge.textContent = label;
    return badge;
  });
}

function render(rawResults) {
  const allRows = rawResults.map(item=>({...item,strategy:item.strategy ?? 'v1'}));
  const activeRows = allRows.filter(item=>item.date >= COHORT_START);
  showSyncTime(activeRows);

  const dates = [...new Set(activeRows.map(item=>item.date))].sort();
  if (!dates.length) {
    $('latest-caption').textContent = `Top-3 新梯隊將於 ${COHORT_START} 19:51 啟動首發（V3 於隔日 08:30 截止）。`;
    $('track-scope').textContent = `V1／V2／V3 三強新梯隊（${COHORT_START} 起）`;
    $('track-progress').textContent = `0／${protocolDays} 日`;
    return;
  }

  const hasV3 = activeRows.some(item=>item.strategy==='v3');
  const compare = hasV3 ? allStrategies : ['v1','v2'];
  $('track-scope').textContent = hasV3
    ? `V1／V2／V3 三強共同到期（${COHORT_START} 起）`
    : `V1／V2 共同到期（待 V3 首筆隔日 08:30 入帳）`;

  const entries = new Map(activeRows.map(item=>[`${item.date}|${item.target}|${item.strategy}`,item]));
  const get = (date,target,strategy) => entries.get(`${date}|${target}|${strategy}`);

  function showDate(day) {
    $('latest-caption').textContent = `${day} · V1／V2（20:00 盤後）與 V3（隔日 08:30 盤前）`;
    for (const card of $('latest-results').querySelectorAll('[data-target]')) {
      for (const model of card.querySelectorAll('[data-strategy]')) {
        const current = get(day,card.dataset.target,model.dataset.strategy);
        model.querySelector('[data-score]').textContent = current?.predicted_up != null && !current.matured
          ? `${current.predicted_up} 檔上漲` : score(current);
        model.querySelector('[data-status]').replaceChildren(...slotBadges(current));
      }
    }
  }

  const selector = $('batch-day');
  for (const day of [...dates].reverse()) selector.add(new Option(day,day));
  selector.addEventListener('change',()=>showDate(selector.value));
  selector.closest('label').hidden = dates.length < 2;
  showDate(dates.at(-1));

  const maturedDays = new Map(targets.map(target=>[target,dates.filter(day=>{
    const settlement = get(day,target,'v1')?.target_date;
    return compare.every(s=>{
      const result = get(day,target,s);
      return result?.matured && result.target_date === settlement;
    });
  })]));
  const completed = maturedDays.get('1').filter(day=>targets.every(target=>maturedDays.get(target).includes(day))).length;
  $('track-progress').textContent = `${completed}／${protocolDays} 日`;
  $('totals').tBodies[0].replaceChildren(...targets.map(target => {
    const matched = maturedDays.get(target);
    const sums = Object.fromEntries(allStrategies.map(s=>[
      s,
      compare.includes(s)
        ? matched.map(day=>get(day,target,s)).reduce((sum,r)=>({
            correct:sum.correct+r.correct,expected:sum.expected+r.expected,answered:sum.answered+r.answered
          }),{correct:0,expected:0,answered:0})
        : {correct:0,expected:0,answered:0},
    ]));
    const rate = s => sums[s].expected ? `${percent(sums[s].correct,sums[s].expected)}（${sums[s].correct}／${sums[s].expected}）` : '—';
    const delta = s => {
      if (!matched.length || !compare.includes('v1') || !compare.includes(s)) return '—';
      const diff = sums[s].correct - sums.v1.correct;
      return `${diff>0?'+':''}${diff}`;
    };
    const cov = s => sums[s].expected ? percent(sums[s].answered,sums[s].expected) : '—';
    const deltaCell = matched.length && compare.includes('v1') && (compare.includes('v2') || compare.includes('v3'))
      ? `${delta('v2')}／${delta('v3')} 格` : '—';
    const covCell = matched.length ? allStrategies.map(cov).join('／') : '—';
    return row([`T+${target}`,matched.length,rate('v1'),rate('v2'),rate('v3'),deltaCell,covCell]);
  }));
  $('daily').replaceChildren(...[...dates].reverse().flatMap(day=>allStrategies.filter(s=>targets.some(h=>get(day,h,s)))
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

try {
  const response = await fetch('/api/transfer-results',{cache:'no-store'});
  if (!response.ok) throw new Error('transfer_results_unavailable');
  const results = (await response.json()).results;
  if (results.length) {
    const dates = [...new Set(results.map(item=>item.date))].sort().reverse();
    const bySlot = new Map(results.map(item=>[`${item.date}|${item.strategy}|${item.target}`,item]));
    $('transfer-daily').replaceChildren(...dates.flatMap(day=>allStrategies.map(strategy=>row([
      day,strategy.toUpperCase(),...targets.map(target=>{
        const item = bySlot.get(`${day}|${strategy}|${target}`);
        if (!item) return '—';
        if (!item.matured && item.predicted_up != null) {
          return `${item.predicted_up} 檔判漲 · 已答 ${item.answered}／${item.expected}`;
        }
        return item.matured
          ? `${score(item)} · 已知 ${item.known}／${item.expected} · 準時 ${item.answered}／${item.expected}`
          : states[item.state];
      }),
    ]))));
    $('transfer-status').hidden = true;
    $('transfer-live').hidden = false;
  }
} catch {
  $('transfer-status').textContent = '目前無法讀取移轉發報紀錄。';
}
