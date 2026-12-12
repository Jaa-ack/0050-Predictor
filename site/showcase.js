const $ = id => document.getElementById(id);
const states = {settled:'已結算',pending:'待到期',missing_report:'缺報',late:'遲報',incomplete:'部分結果待齊'};
const transferNames = {'0050':'元大台灣 50 ETF（0050）','1216':'統一（1216）',
  '2002':'中鋼（2002）','2412':'中華電（2412）','IX0001':'加權股價指數（IX0001）'};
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
  draw();
}

const direction = value => value === null ? '—' : value ? '上漲' : '未漲';

export function countDirections(cells) {
  let up=0, notUp=0, known=0, hits=0;
  for (const [,prediction,actual] of cells) {
    if (prediction === true) up++;
    if (prediction === false) notUp++;
    if (actual !== null) {
      known++;
      if (prediction === actual) hits++;
    }
  }
  return {up, notUp, known, hits};
}

function tableRow([ticker,prediction,actual], scope, matured) {
  const row = document.createElement('tr');
  const instrument = document.createElement('th');
  instrument.scope = 'row';
  instrument.textContent = scope === 'transfers' ? transferNames[ticker] : ticker;
  row.append(instrument);
  const verdict = actual === null ? (matured ? '行情待補' : '待到期')
    : prediction === null ? '缺答' : prediction === actual ? '命中' : '未命中';
  for (const label of [direction(prediction),direction(actual),verdict]) {
    const cell = document.createElement('td');
    cell.textContent = label;
    row.append(cell);
  }
  return row;
}

function scoreLabel(cells, expected, matured, label) {
  const count = countDirections(cells);
  if (matured) {
    if (!count.known) return `${label}等待官方開盤價`;
    const percentage = 100 * count.hits / expected;
    return `${label} ${count.hits}／${expected}（${percentage.toFixed(0)}%） · 已知 ${count.known}／${expected}`;
  }
  return `${label}看漲 ${count.up}、看未漲 ${count.notUp}${count.up+count.notUp===expected ? '' : `、缺答 ${expected-count.up-count.notUp}`}`;
}

function mount() {
  wireDiagram(document.querySelector('figure.network'));
  const selector = $('batch-day');
  const cards = $('latest-results').querySelectorAll('[data-target]');
  let daily = new Map();
  let preference = null;

  function show(anchor) {
    const slots = daily.get(anchor);
    const receipt = slots?.find(row=>row.issued_at)?.issued_at;
    $('latest-caption').textContent = receipt
      ? `${taipeiTime.format(new Date(receipt))} 發報 · 基準日 ${anchor}`
      : slots ? `基準日 ${anchor} · 缺報` : '目前沒有正式發報紀錄';
    for (const card of cards) {
      const slot = slots?.find(row=>row.target === card.dataset.target);
      const status = card.querySelector('[data-status]');
      const score = card.querySelector('[data-score]');
      const constituent = card.querySelector('[data-scope="constituents"]');
      const transfers = card.querySelector('[data-scope="transfers"]');
      constituent.closest('details').hidden = !slot?.constituents.length;
      transfers.closest('details').hidden = !slot;
      if (!slot) {
        status.textContent = '等待發報紀錄';
        score.textContent = '';
        constituent.replaceChildren();
        transfers.replaceChildren();
        continue;
      }
      status.textContent = `${slot.target_date} 開盤 · ${states[slot.state]}`;
      score.textContent = [
        scoreLabel(slot.constituents,50,slot.matured,'成分股'),
        scoreLabel(slot.transfers,5,slot.matured,'移轉標的'),
      ].join('｜');
      constituent.replaceChildren(...slot.constituents.map(cell=>tableRow(cell,'constituents',slot.matured)));
      transfers.replaceChildren(...slot.transfers.map(cell=>tableRow(cell,'transfers',slot.matured)));
    }
  }

  selector.addEventListener('change',()=>{
    preference = selector.value;
    show(preference);
  });

  async function refresh() {
    try {
      const response = await fetch('/api/preopen-results',{cache:'no-store'});
      if (!response.ok) throw new Error('results_unavailable');
      const {results} = await response.json();
      daily = new Map();
      for (const slot of results) {
        if (!daily.has(slot.date)) daily.set(slot.date,[]);
        daily.get(slot.date).push(slot);
      }
      const dates = [...daily.keys()].sort().reverse();
      selector.replaceChildren(...dates.map(anchor=>{
        const opening = daily.get(anchor).find(row=>row.target === '1')?.target_date;
        return new Option(`${opening ?? anchor} · 基準日 ${anchor}`,anchor);
      }));
      const selected = daily.has(preference) ? preference : dates[0];
      if (selected) selector.value = selected;
      selector.closest('label').hidden = !dates.length;
      const synced = Math.max(...results.map(row=>Date.parse(row.updated_at)).filter(Number.isFinite));
      if (Number.isFinite(synced)) {
        $('last-sync').dateTime = new Date(synced).toISOString();
        $('last-sync').textContent = taipeiTime.format(synced);
      }
      show(selected);
    } catch {
      $('latest-caption').textContent = '目前無法更新發報紀錄';
    }
  }

  refresh();
  setInterval(refresh,60_000);
}

if (typeof document !== 'undefined') mount();
