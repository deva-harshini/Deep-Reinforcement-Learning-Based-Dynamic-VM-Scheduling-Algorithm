/**
 * Chart.js Visualizers for CloudSim DRL Dashboard
 * Smooth gradient area chart (60+ rolling points), compact host grouped bar chart,
 * comparative benchmark suite charts, and TensorBoard training convergence charts.
 */

import {
  Chart,
  LineController,
  LineElement,
  PointElement,
  BarController,
  BarElement,
  CategoryScale,
  LinearScale,
  Filler,
  Tooltip,
  Legend,
} from 'chart.js';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  BarController,
  BarElement,
  CategoryScale,
  LinearScale,
  Filler,
  Tooltip,
  Legend
);

Chart.defaults.font.family = '"Inter", -apple-system, BlinkMacSystemFont, sans-serif';
Chart.defaults.color = '#64748B';

const MAX_ROLLING_POINTS = 60;

export class DashboardCharts {
  constructor() {
    this.powerChart = null;
    this.utilChart = null;
    this.benchEnergyChart = null;
    this.benchEdpChart = null;
    this.benchMigChart = null;
    this.benchSlaChart = null;
    this.benchCurveChart = null;
    this.trainRewardChart = null;
    this.trainPowerChart = null;
    this.overlaySeries = null;
    this.overlayName = '';
  }

  setHeuristicOverlay(name, series) {
    this.overlayName = name || '';
    this.overlaySeries = Array.isArray(series) && series.length > 0 ? series : null;
    if (!this.powerChart) return;
    const ds = this.powerChart.data.datasets[2];
    if (!ds) return;
    if (!this.overlaySeries) {
      ds.hidden = true;
      ds.data = [];
      ds.label = 'Heuristic Overlay';
    } else {
      ds.hidden = false;
      ds.label = `${this.overlayName} (W)`;
      const len = this.powerChart.data.labels.length;
      ds.data = this.powerChart.data.labels.map((_, idx) => this.overlaySeries[idx % this.overlaySeries.length]);
      if (len === 0) ds.data = [];
    }
    this.powerChart.update('none');
  }

  initLiveCharts(powerCanvas, utilCanvas) {
    if (this.powerChart) this.powerChart.destroy();
    if (this.utilChart) this.utilChart.destroy();

    const ctxP = powerCanvas.getContext('2d');
    const gradPrimary = ctxP.createLinearGradient(0, 0, 0, 290);
    gradPrimary.addColorStop(0, 'rgba(99, 102, 241, 0.34)');
    gradPrimary.addColorStop(0.55, 'rgba(59, 130, 246, 0.16)');
    gradPrimary.addColorStop(1, 'rgba(59, 130, 246, 0.01)');

    const gradBaseline = ctxP.createLinearGradient(0, 0, 0, 290);
    gradBaseline.addColorStop(0, 'rgba(148, 163, 184, 0.12)');
    gradBaseline.addColorStop(1, 'rgba(148, 163, 184, 0.0)');

    this.powerChart = new Chart(ctxP, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'Active Scheduler Power (W)',
            data: [],
            borderColor: '#4F46E5',
            backgroundColor: gradPrimary,
            borderWidth: 2.5,
            fill: true,
            tension: 0.4,
            pointRadius: 0,
            pointHoverRadius: 5,
            pointHoverBackgroundColor: '#4F46E5',
            pointHoverBorderColor: '#FFFFFF',
            pointHoverBorderWidth: 2,
          },
          {
            label: 'Static Baseline (1250W)',
            data: [],
            borderColor: '#CBD5E1',
            backgroundColor: gradBaseline,
            borderWidth: 1.75,
            borderDash: [6, 5],
            fill: false,
            tension: 0,
            pointRadius: 0,
          },
          {
            label: 'Heuristic Overlay',
            data: [],
            borderColor: '#F59E0B',
            backgroundColor: 'transparent',
            borderWidth: 2,
            borderDash: [3, 3],
            fill: false,
            tension: 0.35,
            pointRadius: 0,
            hidden: true,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            display: true,
            position: 'top',
            align: 'start',
            labels: {
              usePointStyle: true,
              boxWidth: 8,
              boxHeight: 8,
              padding: 16,
              font: { size: 12, weight: '500' },
            },
          },
          tooltip: {
            backgroundColor: '#0F172A',
            titleColor: '#F8FAFC',
            bodyColor: '#E2E8F0',
            padding: 10,
            cornerRadius: 10,
            displayColors: true,
          },
        },
        scales: {
          x: {
            grid: { color: '#F1F5F9', drawBorder: false },
            ticks: { maxTicksLimit: 8, font: { size: 11 } },
          },
          y: {
            suggestedMin: 400,
            suggestedMax: 1400,
            grid: { color: '#F1F5F9', drawBorder: false },
            ticks: {
              font: { size: 11 },
              callback: (v) => `${v} W`,
            },
          },
        },
      },
    });

    const ctxU = utilCanvas.getContext('2d');
    this.utilChart = new Chart(ctxU, {
      type: 'bar',
      data: {
        labels: Array.from({ length: 10 }, (_, i) => `H${String(i).padStart(2, '0')}`),
        datasets: [
          {
            label: 'CPU %',
            data: Array(10).fill(0),
            backgroundColor: '#3B82F6',
            borderRadius: 4,
            barPercentage: 0.78,
          },
          {
            label: 'RAM %',
            data: Array(10).fill(0),
            backgroundColor: '#8B5CF6',
            borderRadius: 4,
            barPercentage: 0.78,
          },
          {
            label: 'Net %',
            data: Array(10).fill(0),
            backgroundColor: '#10B981',
            borderRadius: 4,
            barPercentage: 0.78,
          },
          {
            label: 'Queue %',
            data: Array(10).fill(0),
            backgroundColor: '#F59E0B',
            borderRadius: 4,
            barPercentage: 0.78,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            position: 'bottom',
            labels: {
              usePointStyle: true,
              boxWidth: 7,
              boxHeight: 7,
              padding: 12,
              font: { size: 11, weight: '500' },
            },
          },
          tooltip: {
            backgroundColor: '#0F172A',
            padding: 10,
            cornerRadius: 10,
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: { font: { size: 10, weight: '600' } },
          },
          y: {
            min: 0,
            max: 100,
            grid: { color: '#F1F5F9', drawBorder: false },
            ticks: {
              stepSize: 25,
              font: { size: 10 },
              callback: (v) => `${v}%`,
            },
          },
        },
      },
    });
  }

  resetPowerSeries() {
    if (!this.powerChart) return;
    this.powerChart.data.labels = [];
    this.powerChart.data.datasets[0].data = [];
    this.powerChart.data.datasets[1].data = [];
    if (this.powerChart.data.datasets[2]) {
      this.powerChart.data.datasets[2].data = [];
    }
    this.powerChart.update('none');
  }

  updateLiveFrame(frame) {
    if (!frame) return;

    if (this.powerChart && frame.power_watts !== undefined) {
      const stepNum = Number(frame.step || this.powerChart.data.labels.length + 1);
      const label = frame.step ? `T${frame.step}` : frame.timestamp || new Date().toLocaleTimeString();
      const baseline = Number(frame.static_baseline_watts || 1250.0);
      const power = Number(frame.power_watts);

      if (Number.isFinite(power)) {
        this.powerChart.data.datasets[0].label = `${frame.algorithm || frame.policy || 'Scheduler'} Power (W)`;
        this.powerChart.data.labels.push(label);
        this.powerChart.data.datasets[0].data.push(power);
        this.powerChart.data.datasets[1].data.push(baseline);

        const overlayDs = this.powerChart.data.datasets[2];
        if (overlayDs && this.overlaySeries && this.overlaySeries.length > 0) {
          overlayDs.data.push(this.overlaySeries[(stepNum - 1) % this.overlaySeries.length]);
        }

        while (this.powerChart.data.labels.length > MAX_ROLLING_POINTS) {
          this.powerChart.data.labels.shift();
          this.powerChart.data.datasets[0].data.shift();
          this.powerChart.data.datasets[1].data.shift();
          if (overlayDs && overlayDs.data.length > 0) {
            overlayDs.data.shift();
          }
        }
        this.powerChart.update('none');
      }
    }

    if (this.utilChart && Array.isArray(frame.hosts) && frame.hosts.length === 10) {
      this.utilChart.data.datasets[0].data = frame.hosts.map((h) => Number(h.cpu_percent || 0));
      this.utilChart.data.datasets[1].data = frame.hosts.map((h) => Number(h.ram_percent || 0));
      this.utilChart.data.datasets[2].data = frame.hosts.map((h) => Number(h.bw_percent || 0));
      this.utilChart.data.datasets[3].data = frame.hosts.map((h) => Number(h.queue_percent || 0));
      this.utilChart.update('none');
    }
  }

  renderBenchmarkCharts(results, canvases) {
    const labels = results.map((r) => r.algorithm || r.policy);
    const palette = ['#2563EB', '#10B981', '#F59E0B', '#EC4899'];

    const makeBar = (existing, canvas, title, values, unit) => {
      if (existing) existing.destroy();
      return new Chart(canvas.getContext('2d'), {
        type: 'bar',
        data: {
          labels,
          datasets: [
            {
              label: title,
              data: values,
              backgroundColor: labels.map((_, idx) => palette[idx % palette.length]),
              borderRadius: 8,
              barPercentage: 0.58,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              backgroundColor: '#0F172A',
              cornerRadius: 10,
              callbacks: {
                label: (ctx) => `${ctx.parsed.y} ${unit}`,
              },
            },
          },
          scales: {
            x: { grid: { display: false }, ticks: { font: { size: 11, weight: '600' } } },
            y: {
              beginAtZero: true,
              grid: { color: '#F1F5F9' },
              ticks: { font: { size: 11 } },
            },
          },
        },
      });
    };

    this.benchEnergyChart = makeBar(
      this.benchEnergyChart,
      canvases.energy,
      'Energy (kWh)',
      results.map((r) => Number(r.energy_kwh ?? r.cumulative_energy_kwh ?? 0)),
      'kWh'
    );
    this.benchEdpChart = makeBar(
      this.benchEdpChart,
      canvases.edp,
      'EDP (MJ·s)',
      results.map((r) => Number(r.edp_mjs ?? 0)),
      'MJ·s'
    );
    this.benchMigChart = makeBar(
      this.benchMigChart,
      canvases.migrations,
      'VM Migrations',
      results.map((r) => Number(r.migrations ?? r.total_vm_migrations ?? 0)),
      'migrations'
    );
    this.benchSlaChart = makeBar(
      this.benchSlaChart,
      canvases.sla,
      'SLA Violation Rate (%)',
      results.map((r) => Number(r.sla_violation_pct ?? r.avg_sla_percent ?? 0)),
      '%'
    );

    if (this.benchCurveChart) this.benchCurveChart.destroy();
    const maxLen = Math.max(...results.map((r) => (r.power_series || []).length), 0);
    const stepLabels = Array.from({ length: maxLen }, (_, i) => `T${i + 1}`);
    this.benchCurveChart = new Chart(canvases.curve.getContext('2d'), {
      type: 'line',
      data: {
        labels: stepLabels,
        datasets: results.map((r, idx) => ({
          label: r.algorithm || r.policy,
          data: r.power_series || [],
          borderColor: palette[idx % palette.length],
          backgroundColor: 'transparent',
          borderWidth: idx === 0 ? 2.6 : 1.9,
          tension: 0.35,
          pointRadius: 0,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            position: 'top',
            labels: { usePointStyle: true, boxWidth: 8, padding: 14, font: { size: 12, weight: '500' } },
          },
          tooltip: { backgroundColor: '#0F172A', cornerRadius: 10 },
        },
        scales: {
          x: { grid: { color: '#F1F5F9' }, ticks: { maxTicksLimit: 10 } },
          y: {
            grid: { color: '#F1F5F9' },
            ticks: { callback: (v) => `${v} W` },
          },
        },
      },
    });
  }

  renderTrainingCharts(history, rewardCanvas, powerCanvas) {
    if (this.trainRewardChart) this.trainRewardChart.destroy();
    if (this.trainPowerChart) this.trainPowerChart.destroy();

    const stepLabels = (history.steps || []).map((s) => `${(s / 1000).toFixed(1)}k`);

    const ctxR = rewardCanvas.getContext('2d');
    const gradR = ctxR.createLinearGradient(0, 0, 0, 260);
    gradR.addColorStop(0, 'rgba(37, 99, 235, 0.25)');
    gradR.addColorStop(1, 'rgba(37, 99, 235, 0.01)');

    this.trainRewardChart = new Chart(ctxR, {
      type: 'line',
      data: {
        labels: stepLabels,
        datasets: [
          {
            label: 'Mean Step Reward (TensorBoard)',
            data: history.mean_reward || [],
            borderColor: '#2563EB',
            backgroundColor: gradR,
            fill: true,
            tension: 0.35,
            borderWidth: 2.2,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: { position: 'top', labels: { usePointStyle: true } } },
        scales: {
          x: { grid: { color: '#F1F5F9' }, ticks: { maxTicksLimit: 10 } },
          y: { grid: { color: '#F1F5F9' } },
        },
      },
    });

    const ctxP = powerCanvas.getContext('2d');
    const gradP = ctxP.createLinearGradient(0, 0, 0, 260);
    gradP.addColorStop(0, 'rgba(16, 185, 129, 0.25)');
    gradP.addColorStop(1, 'rgba(16, 185, 129, 0.01)');

    this.trainPowerChart = new Chart(ctxP, {
      type: 'line',
      data: {
        labels: stepLabels,
        datasets: [
          {
            label: 'Mean Power Draw (W)',
            data: history.mean_power_watts || history.power_watts || [],
            borderColor: '#10B981',
            backgroundColor: gradP,
            fill: true,
            tension: 0.35,
            borderWidth: 2.2,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: { position: 'top', labels: { usePointStyle: true } } },
        scales: {
          x: { grid: { color: '#F1F5F9' }, ticks: { maxTicksLimit: 10 } },
          y: { grid: { color: '#F1F5F9' }, ticks: { callback: (v) => `${v} W` } },
        },
      },
    });
  }
}
