import './style.css';
import {
  createIcons,
  Menu,
  Zap,
  BatteryCharging,
  ShieldCheck,
  ArrowLeftRight,
  Cpu,
  Play,
  Download,
  Boxes,
  ShieldAlert,
  X,
  Cloud,
  LayoutDashboard,
  Server,
  BarChart3,
  TrendingUp,
  Square,
  Upload,
  Settings,
  FileCode2,
} from 'lucide';
import { api, getApiBaseUrl, sanitizeBaseUrl, TelemetrySocket } from './api.js';
import { DashboardCharts } from './charts.js';

const APP_ICONS = {
  Menu,
  Zap,
  BatteryCharging,
  ShieldCheck,
  ArrowLeftRight,
  Cpu,
  Play,
  Download,
  Boxes,
  ShieldAlert,
  X,
  Cloud,
  LayoutDashboard,
  Server,
  BarChart3,
  TrendingUp,
  Square,
  Upload,
  Settings,
  FileCode2,
};

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------
const state = {
  activeView: 'overview',
  algorithm: 'MaskablePPO',
  workload: 'sinusoidal',
  isRunning: false,
  backendOnline: false,
  modelLoaded: false,
  uploadedTraces: [],
  expandedHosts: new Set(),
  latestFrame: null,
  benchmarkResults: null,
  trainingHistory: null,
  hasAutoStarted: false,
};

const charts = new DashboardCharts();
let wsClient = null;

// ---------------------------------------------------------------------------
// Safe Formatters & Toast Helper
// ---------------------------------------------------------------------------
function fmt(val, digits = 1, fallback = '--') {
  const n = Number(val);
  return Number.isFinite(n) ? n.toFixed(digits) : fallback;
}

function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const colorMap = {
    success: 'border-emerald-200 bg-emerald-50 text-emerald-800',
    error: 'border-rose-200 bg-rose-50 text-rose-800',
    info: 'border-blue-200 bg-blue-50 text-blue-800',
  };
  const el = document.createElement('div');
  el.className = `pointer-events-auto px-4 py-2.5 rounded-xl border text-xs font-medium shadow-md transition-all ${colorMap[type] || colorMap.info}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    setTimeout(() => el.remove(), 250);
  }, 3800);
}

function refreshIcons() {
  createIcons({ icons: APP_ICONS });
}

// ---------------------------------------------------------------------------
// Shared Sidebar Template (mounted to both Desktop Fixed Aside & Mobile Drawer)
// ---------------------------------------------------------------------------
function buildSidebarHtml() {
  const apiBase = getApiBaseUrl();
  return `
    <div class="p-5 flex items-center gap-3">
      <div class="w-9 h-9 rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 flex items-center justify-center text-white shadow-sm shrink-0">
        <i data-lucide="cloud" class="w-5 h-5"></i>
      </div>
      <div class="min-w-0">
        <div class="text-sm font-bold tracking-tight text-slate-900">CloudSim DRL</div>
        <div class="text-[11px] text-slate-500 truncate">Dynamic VM Scheduler</div>
      </div>
    </div>

    <nav class="px-3 space-y-1 flex-1 overflow-y-auto" aria-label="Sidebar navigation">
      ${navButton('overview', 'layout-dashboard', 'Overview')}
      ${navButton('datacenter', 'server', 'Live Datacenter')}
      ${navButton('benchmark', 'bar-chart-3', 'Benchmark Suite')}
      ${navButton('training', 'trending-up', 'Training Convergence')}
      ${navButton('mdp', 'cpu', 'MDP Architecture')}

      <div class="pt-4 px-1">
        <button type="button" data-sim-toggle
          class="w-full py-2.5 px-4 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold flex items-center justify-center gap-2 shadow-sm transition cursor-pointer whitespace-nowrap">
          <i data-lucide="play" class="w-3.5 h-3.5 fill-current"></i>
          <span data-sim-label>Execute Simulation</span>
        </button>
      </div>

      <div class="pt-3 px-1">
        <div data-dropzone tabindex="0" role="button" aria-label="Upload workload trace CSV or JSON"
          class="border-2 border-dashed border-slate-200 hover:border-blue-400 bg-[#F7F9FC] rounded-2xl p-4 text-center cursor-pointer transition flex flex-col items-center gap-2">
          <div class="w-9 h-9 rounded-full bg-slate-900 text-white flex items-center justify-center">
            <i data-lucide="upload" class="w-4 h-4"></i>
          </div>
          <div class="text-xs font-semibold text-slate-800">Upload Workload Trace</div>
          <div class="text-[11px] text-slate-500">Drag & drop .csv / .json</div>
          <div data-trace-badge class="hidden text-[11px] font-medium text-blue-700 bg-blue-50 px-2 py-0.5 rounded-full max-w-full truncate"></div>
        </div>
      </div>
    </nav>

    <div class="p-3 border-t border-[#E8EDF4] space-y-1 text-xs">
      <button type="button" data-open-api-settings
        class="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-slate-600 hover:bg-slate-100 hover:text-slate-900 font-medium transition cursor-pointer">
        <i data-lucide="settings" class="w-4 h-4 text-slate-400"></i>
        <span>API Settings</span>
      </button>
      <a data-swagger-anchor href="${apiBase}/docs" target="_blank" rel="noopener noreferrer"
        class="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-slate-600 hover:bg-slate-100 hover:text-slate-900 font-medium transition">
        <i data-lucide="file-code-2" class="w-4 h-4 text-slate-400"></i>
        <span>Swagger Docs</span>
      </a>
    </div>
  `;
}

function navButton(viewId, iconName, label) {
  return `
    <button type="button" data-nav="${viewId}"
      class="nav-item w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-xs font-medium text-slate-600 hover:bg-slate-100/80 hover:text-slate-900 transition cursor-pointer whitespace-nowrap">
      <i data-lucide="${iconName}" class="w-4 h-4 shrink-0"></i>
      <span>${label}</span>
    </button>
  `;
}

function mountSidebars() {
  const html = buildSidebarHtml();
  const desktopHost = document.getElementById('desktop-sidebar-host');
  const mobileHost = document.getElementById('mobile-sidebar-host');
  if (desktopHost) desktopHost.innerHTML = html;
  if (mobileHost) mobileHost.innerHTML = html;
  refreshIcons();
}

// ---------------------------------------------------------------------------
// Mobile Drawer (<dialog> + scroll-snap + fallback per Modern Web Guidance)
// ---------------------------------------------------------------------------
function initMobileDrawer() {
  const drawer = document.getElementById('mobile-drawer');
  const openBtn = document.getElementById('drawer-open-btn');
  const closeBtn = document.getElementById('drawer-close-btn');
  if (!drawer || !openBtn) return;

  const scroller = drawer.querySelector('.Drawer-scroller');
  const sheet = drawer.querySelector('.Drawer-sheet');

  async function openDrawer() {
    drawer.showModal();
    if (!CSS.supports('scroll-initial-target', 'nearest')) {
      scroller.scrollTo({ left: scroller.offsetWidth, behavior: 'instant' });
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    }
    scroller.scrollTo({ left: 0, behavior: 'auto' });
  }

  function closeDrawer() {
    if (!drawer.open) return;
    scroller.scrollTo({ left: scroller.offsetWidth, behavior: 'auto' });
  }

  if (!CSS.supports('animation-timeline: scroll()')) {
    scroller.addEventListener('scroll', () => {
      const ratio = Math.max(0, Math.min(1, 1 - scroller.scrollLeft / Math.max(1, sheet.offsetWidth)));
      drawer.style.setProperty('--drawer-backdrop', String(ratio));
    });
  }

  const threshold = Math.max(0.01, 1 / Math.max(320, window.innerWidth));
  const observer = new IntersectionObserver(
    (entries) => {
      const entry = entries[entries.length - 1];
      if (!entry) return;
      if (entry.intersectionRatio < threshold && drawer.open) {
        drawer.close();
        openBtn.setAttribute('aria-expanded', 'false');
      } else if (entry.intersectionRatio >= 0.99) {
        openBtn.setAttribute('aria-expanded', 'true');
      }
    },
    { root: drawer, threshold: [threshold, 0.99] }
  );
  observer.observe(sheet);

  openBtn.addEventListener('click', openDrawer);
  closeBtn?.addEventListener('click', closeDrawer);
  drawer.addEventListener('click', (e) => {
    if (!sheet.contains(e.target)) closeDrawer();
  });
  drawer.addEventListener('cancel', (e) => {
    if (e.cancelable) {
      e.preventDefault();
      closeDrawer();
    }
  });

  // Expose helper to auto-close when a mobile nav item is clicked
  drawer._closeDrawer = closeDrawer;
}

// ---------------------------------------------------------------------------
// Dialog Light-Dismiss Fallback (Modern Web Guidance)
// ---------------------------------------------------------------------------
function initModalLightDismiss() {
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener('pointerdown', (e) => {
        pressedOutside = outside(e, dialog);
      });
      dialog.addEventListener('pointerup', (e) => {
        if (pressedOutside && outside(e, dialog)) dialog.close();
      });
    }
  }
}

// ---------------------------------------------------------------------------
// View Navigation & UI Synchronization
// ---------------------------------------------------------------------------
const PAGE_TITLES = {
  overview: 'Overview',
  datacenter: 'Live Datacenter',
  benchmark: 'Benchmark Suite',
  training: 'Training Convergence',
  mdp: 'MDP Architecture',
};

function switchView(viewId) {
  state.activeView = viewId;
  document.getElementById('page-title').textContent = PAGE_TITLES[viewId] || 'Overview';

  // Sync sidebar active link states
  document.querySelectorAll('[data-nav]').forEach((btn) => {
    const active = btn.getAttribute('data-nav') === viewId;
    btn.className = active
      ? 'nav-item w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-xs font-semibold bg-blue-50 text-blue-700 transition cursor-pointer whitespace-nowrap'
      : 'nav-item w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-xs font-medium text-slate-600 hover:bg-slate-100/80 hover:text-slate-900 transition cursor-pointer whitespace-nowrap';
  });

  const overviewSec = document.getElementById('view-overview');
  const rackStrip = document.getElementById('live-rack-strip');
  const benchSec = document.getElementById('view-benchmark');
  const trainSec = document.getElementById('view-training');
  const mdpSec = document.getElementById('view-mdp');

  overviewSec.classList.add('hidden');
  benchSec.classList.add('hidden');
  trainSec.classList.add('hidden');
  mdpSec.classList.add('hidden');

  if (viewId === 'overview') {
    overviewSec.classList.remove('hidden');
    rackStrip.classList.add('hidden');
  } else if (viewId === 'datacenter') {
    overviewSec.classList.remove('hidden');
    rackStrip.classList.remove('hidden');
  } else if (viewId === 'benchmark') {
    benchSec.classList.remove('hidden');
    if (!state.benchmarkResults && state.backendOnline) {
      executeBenchmark();
    }
  } else if (viewId === 'training') {
    trainSec.classList.remove('hidden');
    loadTrainingHistory();
  } else if (viewId === 'mdp') {
    mdpSec.classList.remove('hidden');
  }

  const drawer = document.getElementById('mobile-drawer');
  if (drawer?.open && drawer._closeDrawer) drawer._closeDrawer();
}

function updateStatusPill(mode) {
  const pill = document.getElementById('status-pill');
  const dot = document.getElementById('status-dot');
  const text = document.getElementById('status-text');
  if (!pill || !dot || !text) return;

  if (mode === 'live') {
    pill.className = 'inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-emerald-200 bg-emerald-50 text-emerald-700 text-xs font-semibold shrink-0 whitespace-nowrap';
    dot.className = 'w-2 h-2 rounded-full bg-emerald-500 animate-pulse';
    text.textContent = 'Live';
  } else if (mode === 'connecting') {
    pill.className = 'inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-amber-200 bg-amber-50 text-amber-700 text-xs font-semibold shrink-0 whitespace-nowrap';
    dot.className = 'w-2 h-2 rounded-full bg-amber-500 animate-pulse';
    text.textContent = 'Connecting';
  } else {
    pill.className = 'inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-slate-200 bg-slate-100 text-slate-600 text-xs font-semibold shrink-0 whitespace-nowrap';
    dot.className = 'w-2 h-2 rounded-full bg-slate-400';
    text.textContent = 'Offline';
  }
}

function updateSimButtons(running) {
  state.isRunning = running;
  document.querySelectorAll('[data-sim-toggle]').forEach((btn) => {
    const label = btn.querySelector('[data-sim-label]');
    const icon = btn.querySelector('svg, i');
    if (running) {
      btn.className = 'w-full py-2.5 px-4 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold flex items-center justify-center gap-2 shadow-sm transition cursor-pointer whitespace-nowrap';
      if (label) label.textContent = 'Stop Simulation';
      if (icon) icon.setAttribute('data-lucide', 'square');
    } else {
      btn.className = 'w-full py-2.5 px-4 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold flex items-center justify-center gap-2 shadow-sm transition cursor-pointer whitespace-nowrap';
      if (label) label.textContent = 'Execute Simulation';
      if (icon) icon.setAttribute('data-lucide', 'play');
    }
  });
  refreshIcons();
}

function syncSelectors(algo, workload) {
  if (algo) state.algorithm = algo;
  if (workload) state.workload = workload;
  const ids = [
    ['header-algo-select', state.algorithm],
    ['mobile-algo-select', state.algorithm],
    ['header-workload-select', state.workload],
    ['mobile-workload-select', state.workload],
  ];
  for (const [id, val] of ids) {
    const el = document.getElementById(id);
    if (el && Array.from(el.options).some((o) => o.value === val)) {
      el.value = val;
    }
  }
}

function appendTraceOption(traceRecord) {
  const selects = ['header-workload-select', 'mobile-workload-select'];
  for (const id of selects) {
    const sel = document.getElementById(id);
    if (!sel) continue;
    let opt = Array.from(sel.options).find((o) => o.value === traceRecord.trace_id);
    if (!opt) {
      opt = document.createElement('option');
      opt.value = traceRecord.trace_id;
      sel.appendChild(opt);
    }
    opt.textContent = `Trace: ${traceRecord.filename} (${traceRecord.datapoints} pts)`;
    sel.value = traceRecord.trace_id;
  }
  state.workload = traceRecord.trace_id;
  document.querySelectorAll('[data-trace-badge]').forEach((el) => {
    el.classList.remove('hidden');
    el.textContent = `${traceRecord.filename} (${traceRecord.datapoints} pts)`;
  });
}

// ---------------------------------------------------------------------------
// Live Telemetry Rendering (KPIs, Charts, Rack Pills, Host Table, VM Matrix)
// ---------------------------------------------------------------------------
function renderTelemetryFrame(frame) {
  if (!frame || frame.type === 'pong') return;

  if (frame.type === 'connection') {
    updateSimButtons(Boolean(frame.is_running));
    if (frame.latest_frame) {
      renderTelemetryFrame(frame.latest_frame);
    }
    return;
  }

  if (frame.type === 'status') {
    updateSimButtons(Boolean(frame.is_running));
    return;
  }

  state.latestFrame = frame;
  updateSimButtons(true);

  // KPIs
  document.getElementById('kpi-power').textContent = fmt(frame.power_watts, 1);
  document.getElementById('kpi-power-saved').textContent = `${fmt(frame.power_saved_pct, 1, '0.0')}% saved`;
  document.getElementById('kpi-energy').textContent = fmt(frame.cumulative_energy_kwh, 4, '0.0000');
  document.getElementById('kpi-edp').textContent = `EDP ${fmt(frame.edp_mjs, 2, '0.00')} MJ·s`;
  document.getElementById('kpi-sla').textContent = `${fmt(frame.sla_percent, 2, '0.00')}%`;
  document.getElementById('kpi-sla-count').textContent = `${Number(frame.sla_violations || 0)} breaches`;
  document.getElementById('kpi-migrations').textContent = String(Number(frame.total_migrations ?? 0));
  document.getElementById('kpi-host-ratio').textContent = `${Number(frame.active_hosts ?? 0)} / ${Number(frame.active_shutdowns ?? 0)} Active·Sleep`;
  document.getElementById('sim-step-badge').textContent = `Step ${frame.step || 0} / ${frame.total_steps || 60}`;

  // Charts
  charts.updateLiveFrame(frame);

  // Rack Strip + Hosts Table + VM Matrix
  if (Array.isArray(frame.hosts)) {
    renderRackPills(frame.hosts);
    renderHostsTable(frame.hosts);
  }
  if (Array.isArray(frame.vms)) {
    renderVmMatrix(frame.vms, frame.recent_migrations || []);
  }
}

function renderRackPills(hosts) {
  const renderCard = (h) => {
    const statusTone =
      h.status === 'SLEEPING'
        ? 'bg-slate-50 border-slate-200 text-slate-500'
        : h.status === 'RAM-MASKED'
        ? 'bg-amber-50 border-amber-200 text-amber-800'
        : h.status === 'SLA-THROTTLED'
        ? 'bg-rose-50 border-rose-200 text-rose-800'
        : 'bg-emerald-50/70 border-emerald-200 text-emerald-800';
    return `
      <div class="rounded-xl border p-2 text-center ${statusTone}">
        <div class="text-[11px] font-bold font-mono-tabular">H${String(h.id).padStart(2, '0')}</div>
        <div class="text-[10px] font-mono-tabular mt-0.5">${fmt(h.cpu_percent, 0)}% CPU</div>
        <div class="text-[10px] font-mono-tabular">${fmt(h.power_watts, 0)}W</div>
      </div>
    `;
  };
  const rackA = document.getElementById('rack-a-pills');
  const rackB = document.getElementById('rack-b-pills');
  if (rackA) rackA.innerHTML = hosts.filter((h) => h.id < 5).map(renderCard).join('');
  if (rackB) rackB.innerHTML = hosts.filter((h) => h.id >= 5).map(renderCard).join('');
}

function statusBadgeHtml(status) {
  if (status === 'ACTIVE') {
    return '<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200/70">ACTIVE</span>';
  }
  if (status === 'RAM-MASKED') {
    return '<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-50 text-amber-700 border border-amber-200/70">RAM-MASKED ≥95%</span>';
  }
  if (status === 'SLA-THROTTLED') {
    return '<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-rose-50 text-rose-700 border border-rose-200/70">SLA-THROTTLED</span>';
  }
  return '<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-slate-100 text-slate-600 border border-slate-200">SLEEPING</span>';
}

function renderHostsTable(hosts) {
  const tbody = document.getElementById('hosts-table-body');
  if (!tbody) return;

  tbody.innerHTML = hosts
    .map((h) => {
      const isExpanded = state.expandedHosts.has(h.id);
      const vmPills =
        Array.isArray(h.vms) && h.vms.length > 0
          ? h.vms.map((v) => `<span class="px-2 py-0.5 rounded-md bg-blue-50 border border-blue-200/70 text-blue-700 font-mono-tabular text-[11px]">VM-${String(v).padStart(2, '0')}</span>`).join('')
          : '<span class="text-slate-400 italic">No VMs assigned (sleeping idle)</span>';

      return `
        <tr class="host-main-row hover:bg-slate-50/70 transition-colors">
          <th scope="row" class="py-3 px-4 font-semibold text-slate-900 font-mono-tabular whitespace-nowrap">
            <div>Host-${String(h.id).padStart(2, '0')}</div>
            <div class="text-[10px] font-sans font-normal text-slate-500">${h.id < 5 ? 'Rack A · Type A' : 'Rack B · Type B'}</div>
          </th>
          <td data-label="CPU %" class="py-3 px-3 font-mono-tabular">
            <div class="flex items-center gap-2">
              <div class="w-16 h-1.5 bg-slate-100 rounded-full overflow-hidden">
                <div class="h-full ${h.cpu_percent >= 90 ? 'bg-rose-500' : 'bg-blue-600'}" style="width:${Math.min(100, h.cpu_percent)}%"></div>
              </div>
              <span>${fmt(h.cpu_percent, 1)}%</span>
            </div>
          </td>
          <td data-label="RAM %" class="py-3 px-3 font-mono-tabular">
            <span class="${h.ram_percent >= 95 ? 'text-amber-700 font-bold' : 'text-slate-700'}">${fmt(h.ram_percent, 1)}%</span>
          </td>
          <td data-label="Network" class="py-3 px-3 font-mono-tabular text-slate-600">${fmt(h.bw_percent, 1)}%</td>
          <td data-label="Queue" class="py-3 px-3 font-mono-tabular text-slate-600">${fmt(h.queue_percent, 1)}% (${h.vm_count})</td>
          <td data-label="Power" class="py-3 px-3 font-mono-tabular font-semibold text-slate-900">${fmt(h.power_watts, 1)} W</td>
          <td data-label="Status" class="py-3 px-3">${statusBadgeHtml(h.status)}</td>
          <td data-label="Actions" class="py-3 px-4 text-right">
            <button type="button" data-toggle-host="${h.id}" aria-expanded="${isExpanded}"
              class="px-2.5 py-1 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-[11px] font-semibold text-slate-700 cursor-pointer transition">
              ${isExpanded ? 'Hide Details' : 'Details'}
            </button>
          </td>
        </tr>
        ${
          isExpanded
            ? `<tr class="bg-slate-50/70">
                <td colspan="8" class="px-5 py-3.5 text-xs">
                  <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div class="space-y-1">
                      <div class="font-semibold text-slate-800">${h.type}</div>
                      <div class="text-slate-500 font-mono-tabular">RAM: ${h.ram_used_mb ?? 0} / ${h.ram_total_mb ?? 16384} MB · CPU ${fmt(h.cpu_percent, 1)}% · Net ${fmt(h.bw_percent, 1)}% · Queue ${fmt(h.queue_percent, 1)}%</div>
                    </div>
                    <div class="flex flex-wrap items-center gap-1.5">${vmPills}</div>
                  </div>
                </td>
              </tr>`
            : ''
        }
      `;
    })
    .join('');
}

function renderVmMatrix(vms, recentMigrations) {
  const grid = document.getElementById('vm-matrix-grid');
  const badge = document.getElementById('recent-migration-badge');
  if (!grid) return;

  if (badge) {
    badge.textContent = `${recentMigrations.length} migration${recentMigrations.length === 1 ? '' : 's'} this tick`;
  }

  grid.innerHTML = vms
    .map((v) => {
      const migrated = Boolean(v.migrated);
      const sizeShort = v.id < 8 ? 'S' : v.id < 16 ? 'M' : 'L';
      const routeText = migrated
        ? `H${String(v.previous_host).padStart(2, '0')} → H${String(v.allocated_host).padStart(2, '0')}`
        : `Host-${String(v.allocated_host).padStart(2, '0')}`;

      return `
        <div class="rounded-xl border p-2.5 text-center transition ${
          migrated
            ? 'vm-migrated border-blue-400 bg-blue-50/90'
            : 'border-[#E8EDF4] bg-[#F7F9FC] hover:border-slate-300'
        }">
          <div class="flex items-center justify-between text-[10px] font-mono-tabular mb-1">
            <span class="font-bold text-slate-900">VM-${String(v.id).padStart(2, '0')}</span>
            <span class="px-1.5 py-0.2 rounded bg-white border border-slate-200 text-slate-600 font-semibold">${sizeShort}</span>
          </div>
          <div class="text-[11px] font-mono-tabular font-semibold ${migrated ? 'text-blue-700' : 'text-slate-600'}">
            ${routeText}
          </div>
        </div>
      `;
    })
    .join('');
}

// ---------------------------------------------------------------------------
// Actions: Simulation Start/Stop, Upload Trace, Benchmark, Single Inference
// ---------------------------------------------------------------------------
async function toggleSimulation() {
  if (state.isRunning) {
    try {
      await api.stopSimulation();
      wsClient?.send({ action: 'STOP' });
      updateSimButtons(false);
      showToast('Simulation stopped cleanly.', 'info');
    } catch (err) {
      showToast(`Failed to stop simulation: ${err.message}`, 'error');
    }
    return;
  }

  charts.resetPowerSeries();
  if (state.activeView !== 'overview' && state.activeView !== 'datacenter') {
    switchView('overview');
  }
  updateSimButtons(true);
  try {
    await api.startSimulation({
      algorithm: state.algorithm,
      workload: state.workload,
      total_steps: 120,
      delay_ms: 100,
    });
    showToast(`Running ${state.algorithm} on ${state.workload} workload.`, 'success');
  } catch (err) {
    updateSimButtons(false);
    showToast(`Failed to start simulation: ${err.message}`, 'error');
  }
}

async function handleTraceFile(file) {
  if (!file) return;
  try {
    const res = await api.uploadTrace(file);
    appendTraceOption(res);
    showToast(`Uploaded ${res.filename} (${res.datapoints} points).`, 'success');
  } catch (err) {
    showToast(`Trace upload failed: ${err.message}`, 'error');
  }
}

async function executeBenchmark() {
  const btn = document.getElementById('btn-run-benchmark');
  const exportBtn = document.getElementById('btn-export-csv');
  const tbody = document.getElementById('benchmark-table-body');
  const steps = Number(document.getElementById('benchmark-steps-select')?.value || 60);

  if (btn) btn.disabled = true;
  if (exportBtn) exportBtn.disabled = true;
  if (tbody) {
    tbody.innerHTML = `
      <tr><td colspan="7" class="p-4"><div class="space-y-2"><div class="h-8 skeleton w-full"></div><div class="h-8 skeleton w-full"></div></div></td></tr>
    `;
  }

  try {
    const data = await api.runBenchmark({
      steps_per_policy: steps,
      workload: state.workload,
      seed: 42,
    });
    state.benchmarkResults = data.results || [];
    renderBenchmarkTable(state.benchmarkResults);
    charts.renderBenchmarkCharts(state.benchmarkResults, {
      energy: document.getElementById('bench-energy-chart'),
      edp: document.getElementById('bench-edp-chart'),
      migrations: document.getElementById('bench-migrations-chart'),
      sla: document.getElementById('bench-sla-chart'),
      curve: document.getElementById('bench-curve-chart'),
    });
    if (exportBtn) exportBtn.disabled = false;
    showToast(`Benchmark completed across 4 algorithms (${steps} steps each).`, 'success');
  } catch (err) {
    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="7" class="py-6 text-center text-rose-600 font-sans">Benchmark failed: ${err.message}</td></tr>`;
    }
    showToast(`Benchmark failed: ${err.message}`, 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderBenchmarkTable(results) {
  const tbody = document.getElementById('benchmark-table-body');
  if (!tbody) return;
  tbody.innerHTML = results
    .map((r, idx) => {
      const isOurs = idx === 0 || (r.algorithm || '').includes('MaskablePPO');
      return `
        <tr class="${isOurs ? 'bg-blue-50/40' : 'bg-white'} hover:bg-slate-50 transition-colors">
          <th scope="row" class="py-3.5 px-4 font-sans font-semibold text-slate-900">
            <div class="flex items-center gap-2">
              <span>${r.algorithm || r.policy}</span>
              ${isOurs ? '<span class="px-2 py-0.5 rounded-full text-[10px] bg-blue-100 text-blue-700 font-semibold">DRL Agent</span>' : ''}
            </div>
          </th>
          <td class="py-3.5 px-3">${fmt(r.avg_power_watts, 2)} W <span class="text-[11px] text-emerald-600">(-${fmt(r.power_saved_pct, 1)}%)</span></td>
          <td class="py-3.5 px-3">${fmt(r.energy_kwh ?? r.cumulative_energy_kwh, 5)}</td>
          <td class="py-3.5 px-3">${fmt(r.edp_mjs, 4)}</td>
          <td class="py-3.5 px-3">${Number(r.migrations ?? r.total_vm_migrations ?? 0)}</td>
          <td class="py-3.5 px-3">${fmt(r.sla_violation_pct ?? r.avg_sla_percent, 3)}%</td>
          <td class="py-3.5 px-4">${fmt(r.avg_sleeping_hosts, 1)} / 10</td>
        </tr>
      `;
    })
    .join('');
}

function exportBenchmarkCsv() {
  if (!state.benchmarkResults || !state.benchmarkResults.length) return;
  const headers = ['Algorithm', 'Workload', 'AvgPower_W', 'PowerSaved_Pct', 'Energy_kWh', 'EDP_MJs', 'VM_Migrations', 'SLA_Violation_Pct', 'Avg_Sleeping_Hosts'];
  const rows = state.benchmarkResults.map((r) => [
    `"${r.algorithm || r.policy}"`,
    `"${r.workload || state.workload}"`,
    fmt(r.avg_power_watts, 2, '0'),
    fmt(r.power_saved_pct, 1, '0'),
    fmt(r.energy_kwh ?? r.cumulative_energy_kwh, 5, '0'),
    fmt(r.edp_mjs, 4, '0'),
    Number(r.migrations ?? r.total_vm_migrations ?? 0),
    fmt(r.sla_violation_pct ?? r.avg_sla_percent, 3, '0'),
    fmt(r.avg_sleeping_hosts, 1, '0'),
  ]);
  const csvContent = [headers.join(','), ...rows.map((row) => row.join(','))].join('\n');
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `cloudsim_drl_benchmark_${state.workload}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast('Exported benchmark CSV.', 'success');
}

async function inspectSingleInference() {
  const modal = document.getElementById('inference-modal');
  const body = document.getElementById('inference-modal-body');
  const quickLat = document.getElementById('quick-inf-latency');
  if (!modal || !body) return;

  body.innerHTML = `<div class="space-y-3"><div class="h-10 skeleton w-full"></div><div class="h-28 skeleton w-full"></div><div class="h-28 skeleton w-full"></div></div>`;
  modal.showModal();

  try {
    const payload = {
      algorithm: 'MaskablePPO',
      deterministic: true,
      observation: state.latestFrame?.observation || undefined,
    };
    const res = await api.runInference(payload);
    if (quickLat) quickLat.textContent = `${fmt(res.inference_latency_ms, 2)} ms`;

    const obs = res.observation || [];
    const hostMask = res.host_mask || [];
    const chosen = res.chosen_hosts || [];
    const probs = res.probabilities || [];

    const hostMaskHtml = hostMask
      .map((allowed, h) => {
        const ramVal = fmt((obs[10 + h] || 0) * 100, 0);
        return `
          <div class="rounded-xl border p-2 text-center ${
            allowed ? 'border-emerald-200 bg-emerald-50/70 text-emerald-800' : 'border-rose-200 bg-rose-50 text-rose-800'
          }">
            <div class="text-[11px] font-bold font-mono-tabular">H${String(h).padStart(2, '0')}</div>
            <div class="text-[10px] font-semibold mt-0.5">${allowed ? 'MASK = 1' : 'MASK = 0'}</div>
            <div class="text-[10px] font-mono-tabular text-slate-600">${ramVal}% RAM</div>
          </div>
        `;
      })
      .join('');

    const vectorGroups = [
      { title: 'CPU [0..9]', slice: obs.slice(0, 10), color: 'text-blue-700' },
      { title: 'RAM [10..19]', slice: obs.slice(10, 20), color: 'text-violet-700' },
      { title: 'Net BW [20..29]', slice: obs.slice(20, 30), color: 'text-emerald-700' },
      { title: 'Queue [30..39]', slice: obs.slice(30, 40), color: 'text-amber-700' },
    ];

    const vectorHtml = vectorGroups
      .map(
        (g) => `
        <div class="bg-white rounded-xl border border-[#E8EDF4] p-3">
          <div class="text-[11px] font-bold ${g.color} mb-2">${g.title}</div>
          <div class="grid grid-cols-5 gap-1.5 text-[10px] font-mono-tabular text-center">
            ${g.slice.map((v, i) => `<div class="rounded bg-[#F7F9FC] py-1 text-slate-700">H${i}: ${fmt(v, 2)}</div>`).join('')}
          </div>
        </div>`
      )
      .join('');

    const vmProbHtml = chosen
      .map((targetH, vmId) => {
        const vmProbs = probs[vmId] || [];
        const pChosen = Number(vmProbs[targetH] || 0) * 100;
        return `
          <div class="rounded-xl border border-[#E8EDF4] bg-white p-2.5 flex flex-col gap-1">
            <div class="flex items-center justify-between text-[11px] font-mono-tabular">
              <span class="font-bold text-slate-900">VM-${String(vmId).padStart(2, '0')}</span>
              <span class="font-semibold text-blue-700">→ Host-${String(targetH).padStart(2, '0')}</span>
            </div>
            <div class="w-full h-1.5 rounded-full bg-slate-100 overflow-hidden">
              <div class="h-full bg-blue-600" style="width:${Math.min(100, pChosen).toFixed(1)}%"></div>
            </div>
            <div class="text-[10px] font-mono-tabular text-slate-500">p=${fmt(pChosen, 1)}%</div>
          </div>
        `;
      })
      .join('');

    body.innerHTML = `
      <div class="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
        <div class="bg-white rounded-xl border border-[#E8EDF4] p-3">
          <div class="text-slate-500">Forward Pass Latency</div>
          <div class="text-lg font-bold font-mono-tabular text-slate-900 mt-0.5">${fmt(res.inference_latency_ms, 3)} ms</div>
        </div>
        <div class="bg-white rounded-xl border border-[#E8EDF4] p-3">
          <div class="text-slate-500">Policy Mode</div>
          <div class="text-lg font-bold text-slate-900 mt-0.5">${res.model_loaded ? 'PyTorch MaskablePPO' : 'Masked Fallback'}</div>
        </div>
        <div class="bg-white rounded-xl border border-[#E8EDF4] p-3">
          <div class="text-slate-500">95% RAM Fallback Guard</div>
          <div class="text-sm font-semibold mt-1 ${res.safe_fallback_triggered ? 'text-amber-700' : 'text-emerald-700'}">
            ${res.safe_fallback_triggered ? res.fallback_reason : 'Nominal (Headroom Available)'}
          </div>
        </div>
      </div>

      <div class="space-y-2">
        <h2 class="text-xs font-bold uppercase tracking-wider text-slate-600">95% RAM Safety Action Mask (Host-00 to Host-09)</h2>
        <div class="grid grid-cols-2 sm:grid-cols-5 gap-2">${hostMaskHtml}</div>
      </div>

      <div class="space-y-2">
        <h2 class="text-xs font-bold uppercase tracking-wider text-slate-600">40-D Normalized State Vector</h2>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">${vectorHtml}</div>
      </div>

      <div class="space-y-2">
        <h2 class="text-xs font-bold uppercase tracking-wider text-slate-600">Chosen Host Actions & Masked Softmax Probabilities</h2>
        <div class="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 gap-2">${vmProbHtml}</div>
      </div>
    `;
  } catch (err) {
    body.innerHTML = `<div class="p-6 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-700">Inference request failed: ${err.message}</div>`;
  }
}

async function loadTrainingHistory() {
  if (state.trainingHistory) {
    charts.renderTrainingCharts(
      state.trainingHistory,
      document.getElementById('training-reward-chart'),
      document.getElementById('training-power-chart')
    );
    return;
  }
  try {
    const history = await api.getTrainingHistory();
    state.trainingHistory = history;
    const lbl = document.getElementById('training-source-label');
    if (lbl) lbl.textContent = `Source: ${history.source || 'TensorBoard logs'} (${(history.steps || []).length} logged evaluations)`;
    charts.renderTrainingCharts(
      history,
      document.getElementById('training-reward-chart'),
      document.getElementById('training-power-chart')
    );
  } catch (err) {
    showToast(`Failed to load training history: ${err.message}`, 'error');
  }
}

// ---------------------------------------------------------------------------
// Backend Health & WebSocket Lifecycle
// ---------------------------------------------------------------------------
async function connectBackend() {
  updateStatusPill('connecting');
  try {
    const health = await api.getHealth();
    state.backendOnline = true;
    state.modelLoaded = Boolean(health.model_loaded);
    updateSimButtons(Boolean(health.active_simulation));

    // Sync Swagger Docs links cleanly
    const apiBase = getApiBaseUrl();
    document.querySelectorAll('[data-swagger-anchor]').forEach((a) => {
      a.href = `${apiBase}/docs`;
    });

    // Load previously uploaded traces
    try {
      const traceList = await api.listTraces();
      if (Array.isArray(traceList.traces)) {
        traceList.traces.forEach(appendTraceOption);
      }
    } catch (_) {}

    // Initialize WebSocket stream
    if (!wsClient) {
      wsClient = new TelemetrySocket({
        onStatusChange: (s) => updateStatusPill(s),
        onMessage: (frame) => renderTelemetryFrame(frame),
      });
    }
    wsClient.connect();

    // Auto-start a real 60-step live simulation on first connect if idle so the 60-pt chart streams live immediately
    if (!health.active_simulation && !state.hasAutoStarted) {
      state.hasAutoStarted = true;
      await api.startSimulation({
        algorithm: state.algorithm,
        workload: state.workload,
        total_steps: 60,
        delay_ms: 90,
      });
    }
  } catch (err) {
    state.backendOnline = false;
    updateStatusPill('offline');
    showToast(`Backend unreachable (${err.message}). Check API Settings.`, 'error');
  }
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
function bindEvents() {
  // Delegated sidebar events (works for both desktop sidebar and mobile drawer)
  document.addEventListener('click', (e) => {
    const navBtn = e.target.closest('[data-nav]');
    if (navBtn) {
      switchView(navBtn.getAttribute('data-nav'));
      return;
    }

    if (e.target.closest('[data-sim-toggle]')) {
      toggleSimulation();
      return;
    }

    if (e.target.closest('[data-dropzone]')) {
      const input = document.getElementById('hidden-trace-input');
      input?.click();
      return;
    }

    if (e.target.closest('[data-open-api-settings]')) {
      const modal = document.getElementById('api-settings-modal');
      const input = document.getElementById('api-url-input');
      if (input) input.value = getApiBaseUrl();
      modal?.showModal();
      return;
    }

    const hostToggle = e.target.closest('[data-toggle-host]');
    if (hostToggle) {
      const hid = Number(hostToggle.getAttribute('data-toggle-host'));
      if (state.expandedHosts.has(hid)) state.expandedHosts.delete(hid);
      else state.expandedHosts.add(hid);
      if (state.latestFrame?.hosts) renderHostsTable(state.latestFrame.hosts);
    }
  });

  // Hidden shared file input + drag-and-drop on dropzones
  const fileInput = document.createElement('input');
  fileInput.id = 'hidden-trace-input';
  fileInput.type = 'file';
  fileInput.accept = '.csv,.json';
  fileInput.className = 'hidden';
  fileInput.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) handleTraceFile(file);
    fileInput.value = '';
  });
  document.body.appendChild(fileInput);

  document.addEventListener('dragover', (e) => {
    const dz = e.target.closest('[data-dropzone]');
    if (dz) {
      e.preventDefault();
      dz.classList.add('border-blue-500', 'bg-blue-50/60');
    }
  });
  document.addEventListener('dragleave', (e) => {
    const dz = e.target.closest('[data-dropzone]');
    if (dz) dz.classList.remove('border-blue-500', 'bg-blue-50/60');
  });
  document.addEventListener('drop', (e) => {
    const dz = e.target.closest('[data-dropzone]');
    if (dz) {
      e.preventDefault();
      dz.classList.remove('border-blue-500', 'bg-blue-50/60');
      const file = e.dataTransfer?.files?.[0];
      if (file) handleTraceFile(file);
    }
  });

  // Algorithm & Workload Selectors (Desktop + Mobile synced)
  for (const id of ['header-algo-select', 'mobile-algo-select']) {
    document.getElementById(id)?.addEventListener('change', (e) => {
      syncSelectors(e.target.value, null);
    });
  }
  for (const id of ['header-workload-select', 'mobile-workload-select']) {
    document.getElementById(id)?.addEventListener('change', (e) => {
      syncSelectors(null, e.target.value);
    });
  }

  document.getElementById('chart-compare-select')?.addEventListener('change', async (e) => {
    const algo = e.target.value;
    if (!algo) {
      charts.setHeuristicOverlay('', null);
      return;
    }
    try {
      const bm = await api.runBenchmark({
        steps_per_policy: 60,
        workload: state.workload,
        algorithms: [algo],
        seed: 42,
      });
      const row = (bm.results || [])[0];
      if (row && row.power_series) {
        charts.setHeuristicOverlay(algo, row.power_series);
        showToast(`Overlaying ${algo} power curve on live chart.`, 'info');
      }
    } catch (err) {
      showToast(`Could not load overlay: ${err.message}`, 'error');
    }
  });

  // Buttons & Modals
  document.getElementById('btn-inspect-inference')?.addEventListener('click', inspectSingleInference);
  document.getElementById('close-inference-modal')?.addEventListener('click', () => {
    document.getElementById('inference-modal')?.close();
  });

  document.getElementById('btn-run-benchmark')?.addEventListener('click', executeBenchmark);
  document.getElementById('btn-export-csv')?.addEventListener('click', exportBenchmarkCsv);

  document.getElementById('close-api-modal')?.addEventListener('click', () => {
    document.getElementById('api-settings-modal')?.close();
  });
  document.getElementById('cancel-api-modal')?.addEventListener('click', () => {
    document.getElementById('api-settings-modal')?.close();
  });
  document.getElementById('reset-api-url-btn')?.addEventListener('click', () => {
    localStorage.removeItem('CLOUDSIM_API_URL');
    document.getElementById('api-url-input').value = getApiBaseUrl();
    document.getElementById('api-settings-modal')?.close();
    connectBackend();
  });
  document.getElementById('api-settings-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    const raw = document.getElementById('api-url-input')?.value || '';
    const sanitized = sanitizeBaseUrl(raw);
    if (sanitized) localStorage.setItem('CLOUDSIM_API_URL', sanitized);
    document.getElementById('api-settings-modal')?.close();
    state.hasAutoStarted = false;
    connectBackend();
  });
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------
window.addEventListener('DOMContentLoaded', () => {
  mountSidebars();
  initMobileDrawer();
  initModalLightDismiss();
  charts.initLiveCharts(
    document.getElementById('power-area-chart'),
    document.getElementById('host-grouped-chart')
  );
  bindEvents();
  switchView('overview');
  connectBackend();
});
