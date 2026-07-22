const state = {
  urls: { client: '', simulation: '' },
  frames: {
    client: document.querySelector('#client-frame'),
    simulation: document.querySelector('#simulation-frame'),
  },
};

const serviceElements = Object.fromEntries(
  [...document.querySelectorAll('[data-service]')].map((element) => [element.dataset.service, element]),
);

function setServiceState(name, live) {
  const element = serviceElements[name];
  if (!element) return;
  element.classList.toggle('live', live);
  element.classList.toggle('offline', !live);
  element.querySelector('b').textContent = live ? '运行中' : '未就绪';
  const pane = name === 'client'
    ? document.querySelector('.inference-pane')
    : name === 'simulation'
      ? document.querySelector('.simulation-pane')
      : null;
  pane?.classList.toggle('service-live', live);
}

function reloadFrame(name) {
  const frame = state.frames[name];
  const loading = document.querySelector(`[data-loading="${name}"]`);
  loading?.classList.remove('hidden');
  frame.src = state.urls[name];
}

async function updateStatus() {
  try {
    const response = await fetch('/api/status', { cache: 'no-store' });
    if (!response.ok) throw new Error(`${response.status}`);
    const status = await response.json();
    Object.entries(status).forEach(([name, live]) => setServiceState(name, Boolean(live)));
  } catch {
    Object.keys(serviceElements).forEach((name) => setServiceState(name, false));
  }
}

function setupDivider() {
  const workspace = document.querySelector('#workspace');
  const divider = document.querySelector('#divider');
  const applyPosition = (clientX) => {
    const bounds = workspace.getBoundingClientRect();
    const percent = ((clientX - bounds.left) / bounds.width) * 100;
    workspace.style.setProperty('--left-pane', `${Math.min(65, Math.max(34, percent))}%`);
  };

  divider.addEventListener('pointerdown', (event) => {
    divider.setPointerCapture(event.pointerId);
    divider.classList.add('dragging');
    applyPosition(event.clientX);
  });
  divider.addEventListener('pointermove', (event) => {
    if (divider.hasPointerCapture(event.pointerId)) applyPosition(event.clientX);
  });
  divider.addEventListener('pointerup', (event) => {
    divider.releasePointerCapture(event.pointerId);
    divider.classList.remove('dragging');
  });
  divider.addEventListener('keydown', (event) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    const current = Number.parseFloat(getComputedStyle(workspace).getPropertyValue('--left-pane')) || 46;
    const delta = event.key === 'ArrowLeft' ? -2 : 2;
    workspace.style.setProperty('--left-pane', `${Math.min(65, Math.max(34, current + delta))}%`);
  });
}

async function start() {
  const response = await fetch('/api/config', { cache: 'no-store' });
  if (!response.ok) throw new Error(`无法读取工作台配置：${response.status}`);
  const config = await response.json();
  state.urls.client = config.client_url;
  state.urls.simulation = config.simulation_url;
  document.querySelector('#client-address').textContent = config.client_url;
  document.querySelector('#simulation-address').textContent = config.simulation_url;

  Object.entries(state.frames).forEach(([name, frame]) => {
    frame.addEventListener('load', () => document.querySelector(`[data-loading="${name}"]`)?.classList.add('hidden'));
    frame.src = state.urls[name];
  });

  document.querySelectorAll('[data-reload]').forEach((button) => {
    button.addEventListener('click', () => reloadFrame(button.dataset.reload));
  });
  document.querySelectorAll('[data-open]').forEach((button) => {
    button.addEventListener('click', () => window.open(state.urls[button.dataset.open], '_blank', 'noopener,noreferrer'));
  });
  document.querySelector('#reload-all').addEventListener('click', () => {
    reloadFrame('client');
    reloadFrame('simulation');
    updateStatus();
  });
  setupDivider();
  await updateStatus();
  window.setInterval(updateStatus, 3000);
}

start().catch((error) => {
  console.error(error);
  Object.keys(serviceElements).forEach((name) => setServiceState(name, false));
});
