/**
 * Backend REST & WebSocket Client for CloudSim DRL Scheduler
 * Supports VITE_API_URL / NEXT_PUBLIC_API_URL, automatic wss:// in production,
 * and exponential-backoff WebSocket reconnection.
 */

const DEFAULT_PROD_API_URL = 'https://cloudsim-drl-backend.onrender.com';

export function sanitizeBaseUrl(raw) {
  let clean = (raw || '').trim().replace(/\/+$/, '');
  if (!clean) return '';
  if (
    typeof window !== 'undefined' &&
    window.location.protocol === 'https:' &&
    clean.startsWith('http://') &&
    !clean.includes('localhost') &&
    !clean.includes('127.0.0.1')
  ) {
    clean = clean.replace(/^http:\/\//, 'https://');
  }
  return clean;
}

export function getApiBaseUrl() {
  const stored = localStorage.getItem('CLOUDSIM_API_URL');
  if (stored && stored.trim()) {
    return sanitizeBaseUrl(stored);
  }

  const envUrl =
    (typeof import.meta !== 'undefined' &&
      import.meta.env &&
      (import.meta.env.VITE_API_URL || import.meta.env.NEXT_PUBLIC_API_URL)) ||
    '';

  const host = typeof window !== 'undefined' ? window.location.hostname : '';
  const port = typeof window !== 'undefined' ? window.location.port : '';

  if (host === 'localhost' || host === '127.0.0.1') {
    // If served by FastAPI (any port other than Vite/Next dev ports 5173/3000), use same origin
    if (port && port !== '5173' && port !== '3000') {
      return window.location.origin;
    }
    if (envUrl && (envUrl.includes('localhost') || envUrl.includes('127.0.0.1'))) {
      return sanitizeBaseUrl(envUrl);
    }
    return `${window.location.protocol}//${host}:8000`;
  }

  // If served directly from FastAPI / Render domain, same-origin works cleanly
  if (typeof window !== 'undefined' && host.includes('onrender.com')) {
    return window.location.origin;
  }

  if (envUrl) return sanitizeBaseUrl(envUrl);
  return DEFAULT_PROD_API_URL;
}

export function getWebSocketUrl() {
  const apiBase = getApiBaseUrl();
  const parsed = new URL(apiBase, window.location.origin);
  const useSecure = window.location.protocol === 'https:' || parsed.protocol === 'https:';
  return `${useSecure ? 'wss:' : 'ws:'}//${parsed.host}/ws/telemetry`;
}

async function apiFetch(path, options = {}) {
  const base = getApiBaseUrl();
  const url = `${base}${path}`;
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs || 15000;
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errJson = await res.json();
        detail = errJson.detail || errJson.error || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

export const api = {
  getHealth: () => apiFetch('/health', { timeoutMs: 8000 }),
  startSimulation: (payload) =>
    apiFetch('/api/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  stopSimulation: () =>
    apiFetch('/api/stop', {
      method: 'POST',
    }),
  uploadTrace: async (file) => {
    const form = new FormData();
    form.append('file', file);
    return apiFetch('/api/upload-trace', {
      method: 'POST',
      body: form,
      timeoutMs: 20000,
    });
  },
  listTraces: () => apiFetch('/api/traces', { timeoutMs: 6000 }),
  runBenchmark: (payload) =>
    apiFetch('/api/benchmark', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      timeoutMs: 60000,
    }),
  runInference: (payload = {}) =>
    apiFetch('/api/inference', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      timeoutMs: 12000,
    }),
  getTrainingHistory: () => apiFetch('/api/training-history', { timeoutMs: 10000 }),
};

/**
 * Exponential-backoff WebSocket Manager for /ws/telemetry
 */
export class TelemetrySocket {
  constructor({ onStatusChange, onMessage }) {
    this.onStatusChange = onStatusChange;
    this.onMessage = onMessage;
    this.ws = null;
    this.retryCount = 0;
    this.reconnectTimer = null;
    this.pingTimer = null;
    this.shouldReconnect = true;
  }

  connect() {
    this.shouldReconnect = true;
    this._clearTimers();
    if (this.ws) {
      try {
        this.ws.onclose = null;
        this.ws.close();
      } catch (_) {}
      this.ws = null;
    }

    const wsUrl = getWebSocketUrl();
    this.onStatusChange('connecting');

    try {
      const sock = new WebSocket(wsUrl);
      this.ws = sock;

      sock.onopen = () => {
        this.retryCount = 0;
        this.onStatusChange('live');
        this.pingTimer = setInterval(() => {
          if (sock.readyState === WebSocket.OPEN) {
            sock.send(JSON.stringify({ action: 'PING' }));
          }
        }, 20000);
      };

      sock.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          this.onMessage(payload);
        } catch (err) {
          console.error('Failed to parse telemetry payload:', err);
        }
      };

      sock.onerror = () => {
        // Closed handler handles backoff cleanly
      };

      sock.onclose = () => {
        this._clearTimers();
        if (!this.shouldReconnect) {
          this.onStatusChange('offline');
          return;
        }
        const baseDelay = Math.min(15000, 1000 * Math.pow(2, this.retryCount));
        const jitter = Math.floor(Math.random() * 400);
        this.retryCount += 1;
        this.onStatusChange('offline');
        this.reconnectTimer = setTimeout(() => this.connect(), baseDelay + jitter);
      };
    } catch (_) {
      this.onStatusChange('offline');
    }
  }

  send(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(obj));
      return true;
    }
    return false;
  }

  disconnect() {
    this.shouldReconnect = false;
    this._clearTimers();
    if (this.ws) {
      try {
        this.ws.close();
      } catch (_) {}
      this.ws = null;
    }
  }

  _clearTimers() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.pingTimer) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }
}
