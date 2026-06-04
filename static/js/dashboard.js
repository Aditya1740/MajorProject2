'use strict';

const socket = io();
let heatmapOn = false;
let currentTab = 'live';

// Chart instances
let chartLatency, chartConfidence, chartPRF1, chartFeatXGB, chartFeatRACES;

const MODEL_COLORS = ['#00e676', '#00d4ff', '#7c3aed'];
const MODEL_LABELS = ['MobileNet-SSD', 'YOLOv5s', 'YOLOv8s'];

// ── Tab switching ─────────────────────────────────────────────────────────────
function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tab-content').forEach(el => el.classList.add('hidden'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + tab).classList.remove('hidden');
  document.querySelectorAll('.tab-btn').forEach(btn => {
    if (btn.textContent.toLowerCase().includes(tab === 'live' ? 'live' : 'analyt')) {
      btn.classList.add('active');
    }
  });
  if (tab === 'analytics') loadAnalytics();
}

// ── Socket events ─────────────────────────────────────────────────────────────
socket.on('connect', () => {
  document.getElementById('liveBadge').style.opacity = '1';
});

socket.on('disconnect', () => {
  document.getElementById('liveBadge').style.opacity = '0.3';
});

socket.on('frame_update', (data) => {
  // Video
  document.getElementById('videoFeed').src = 'data:image/jpeg;base64,' + data.frame;

  // Badges
  document.getElementById('modelBadge').textContent = data.model_name;
  document.getElementById('personCount').textContent = data.person_count + ' persons';

  // Metrics
  document.getElementById('metFPS').textContent = data.fps.toFixed(1);
  document.getElementById('metLatency').textContent = data.latency;
  document.getElementById('metConf').textContent = data.confidence + '%';
  document.getElementById('metCPU').textContent = data.cpu + '%';

  // Crowd
  document.getElementById('crowdCount').textContent = data.person_count;
  const pct = Math.min(data.person_count / 20, 1) * 100;
  document.getElementById('densityFill').style.width = pct + '%';
  let tier = 'LOW', color = '#00e676';
  if (data.person_count > 8) { tier = 'HIGH'; color = '#ff5252'; }
  else if (data.person_count > 3) { tier = 'MEDIUM'; color = '#ffd740'; }
  document.getElementById('crowdTier').textContent = tier;
  document.getElementById('crowdTier').style.color = color;
  document.getElementById('crowdCount').style.color = color;

  // Model buttons
  for (let i = 0; i < 3; i++) {
    document.getElementById('btnModel' + i).classList.toggle('active', i === data.model_index);
  }

  // Switch log
  const log = document.getElementById('switchLog');
  log.innerHTML = '';
  (data.switch_log || []).forEach(entry => {
    const div = document.createElement('div');
    div.className = 'log-entry';
    div.innerHTML = `<span class="time">${entry.time}</span>${entry.from} → ${entry.to}`;
    log.appendChild(div);
  });

  // Heatmap button sync
  if (data.heatmap_enabled !== heatmapOn) {
    heatmapOn = data.heatmap_enabled;
    syncHeatmapBtn();
  }
});

socket.on('benchmark_update', (data) => {
  updateBenchmarkCharts(data);
});

// ── Controls ─────────────────────────────────────────────────────────────────
function toggleHeatmap() {
  heatmapOn = !heatmapOn;
  syncHeatmapBtn();
  socket.emit('toggle_heatmap', { enabled: heatmapOn });
}

function syncHeatmapBtn() {
  const btn = document.getElementById('btnHeatmap');
  btn.textContent = heatmapOn ? 'Heatmap ON' : 'Heatmap OFF';
  btn.classList.toggle('on', heatmapOn);
}

function toggleAutoSwitch() {
  const enabled = document.getElementById('autoSwitch').checked;
  socket.emit('toggle_auto_switch', { enabled });
}

function selectModel(idx) {
  document.getElementById('autoSwitch').checked = false;
  socket.emit('toggle_auto_switch', { enabled: false });
  socket.emit('set_model', { index: idx });
  for (let i = 0; i < 3; i++) {
    document.getElementById('btnModel' + i).classList.toggle('active', i === idx);
  }
}

function setSwitcherMode() {
  const mode = document.getElementById('switcherMode').value;
  socket.emit('set_switcher_mode', { mode });
}

// ── Analytics ─────────────────────────────────────────────────────────────────
function loadAnalytics() {
  fetch('/api/ml-eval')
    .then(r => r.json())
    .then(data => {
      if (data.xgboost) renderXGBoostCharts(data.xgboost);
      if (data.races) renderRACESCharts(data.races);
    })
    .catch(err => console.warn('No eval data yet. Train models first.', err));
}

function renderXGBoostCharts(d) {
  // Confusion matrix
  renderConfusionMatrix(d.confusion_matrix, d.accuracy, 'confusionMatrix', 'cmAccuracy');

  // P/R/F1 chart
  renderPRF1Chart(d.precision, d.recall, d.f1);

  // Feature importance
  const labels = ['person_count', 'avg_confidence', 'frame_complexity', 'current_fps', 'cpu_usage', 'inference_time'];
  const vals = labels.map(k => d.feature_importance[k] || 0);
  renderFeatureChart('chartFeatXGB', labels, vals, 'rgba(0,212,255,0.7)');
}

function renderRACESCharts(d) {
  if (d.feature_sensitivity) {
    const labels = Object.keys(d.feature_sensitivity);
    const vals = labels.map(k => d.feature_sensitivity[k]);
    renderFeatureChart('chartFeatRACES', labels, vals, 'rgba(124,58,237,0.7)');
  }
}

function renderConfusionMatrix(cm, acc, containerId, badgeId) {
  const container = document.getElementById(containerId);
  if (!cm) return;
  const names = ['MobileNet', 'YOLOv5', 'YOLOv8'];
  let html = '';
  // Header row
  html += '<div class="cm-row">';
  html += '<div class="cm-cell cm-header"></div>';
  names.forEach(n => html += `<div class="cm-cell cm-header">${n}</div>`);
  html += '</div>';
  cm.forEach((row, i) => {
    html += '<div class="cm-row">';
    html += `<div class="cm-cell cm-header">${names[i]}</div>`;
    row.forEach((val, j) => {
      let cls = val === 0 ? 'cm-zero' : (i === j ? 'cm-diagonal' : 'cm-off');
      html += `<div class="cm-cell ${cls}">${val}</div>`;
    });
    html += '</div>';
  });
  container.innerHTML = html;

  if (badgeId && acc) {
    document.getElementById(badgeId).textContent = 'Accuracy: ' + (acc * 100).toFixed(1) + '%';
  }
}

function renderPRF1Chart(precision, recall, f1) {
  const ctx = document.getElementById('chartPRF1').getContext('2d');
  if (chartPRF1) chartPRF1.destroy();
  chartPRF1 = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: MODEL_LABELS,
      datasets: [
        { label: 'Precision', data: precision.map(v => +(v * 100).toFixed(1)), backgroundColor: 'rgba(0,230,118,0.7)' },
        { label: 'Recall', data: recall.map(v => +(v * 100).toFixed(1)), backgroundColor: 'rgba(0,212,255,0.7)' },
        { label: 'F1-Score', data: f1.map(v => +(v * 100).toFixed(1)), backgroundColor: 'rgba(124,58,237,0.7)' },
      ]
    },
    options: chartOptions('Per-Class Classification Metrics (%)', 100)
  });
}

function renderFeatureChart(canvasId, labels, values, color) {
  const ctx = document.getElementById(canvasId).getContext('2d');
  const existing = canvasId === 'chartFeatXGB' ? chartFeatXGB : chartFeatRACES;
  if (existing) existing.destroy();

  const ch = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels.map(l => l.replace('_', ' ')),
      datasets: [{ label: 'Score', data: values.map(v => +(v * 100).toFixed(1)), backgroundColor: color }]
    },
    options: { ...chartOptions('Feature Score (%)', 100), indexAxis: 'y' }
  });
  if (canvasId === 'chartFeatXGB') chartFeatXGB = ch;
  else chartFeatRACES = ch;
}

function updateBenchmarkCharts(data) {
  const labels = data.model_labels || MODEL_LABELS;
  const lats = data.latencies || [0, 0, 0];
  const confs = data.confidences || [0, 0, 0];

  const latCtx = document.getElementById('chartLatency').getContext('2d');
  const confCtx = document.getElementById('chartConfidence').getContext('2d');

  if (chartLatency) chartLatency.destroy();
  chartLatency = new Chart(latCtx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'Avg Latency (ms)', data: lats.map(v => +v.toFixed(1)), backgroundColor: MODEL_COLORS }]
    },
    options: chartOptions('Average Inference Latency (ms)')
  });

  if (chartConfidence) chartConfidence.destroy();
  chartConfidence = new Chart(confCtx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'Avg Confidence (%)', data: confs.map(v => +v.toFixed(1)), backgroundColor: MODEL_COLORS }]
    },
    options: chartOptions('Average Detection Confidence (%)', 100)
  });
}

async function runBenchmark() {
  const btn = document.querySelector('.btn-benchmark');
  btn.textContent = 'Running...';
  btn.disabled = true;

  try {
    const res = await fetch('/api/benchmark');
    const data = await res.json();
    const tbody = document.getElementById('benchBody');
    tbody.innerHTML = '';
    data.forEach((row, i) => {
      tbody.innerHTML += `<tr>
        <td><span class="model-dot dot-${i}"></span>${row.model}</td>
        <td>${row.persons}</td>
        <td>${row.latency_ms}</td>
        <td>${row.avg_confidence}%</td>
      </tr>`;
    });
  } catch(e) {
    document.getElementById('benchBody').innerHTML = '<tr><td colspan="4" style="text-align:center;color:#ff5252">Error running benchmark</td></tr>';
  }

  btn.textContent = 'Run Benchmark';
  btn.disabled = false;
}

function chartOptions(title, maxY) {
  return {
    responsive: true,
    plugins: {
      legend: { labels: { color: '#7a8499', font: { size: 11 } } },
      title: { display: false }
    },
    scales: {
      x: { ticks: { color: '#7a8499', font: { size: 11 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
      y: {
        ticks: { color: '#7a8499', font: { size: 11 } },
        grid: { color: 'rgba(255,255,255,0.05)' },
        max: maxY
      }
    }
  };
}

// Load analytics on first visit if already on that tab
window.addEventListener('load', () => {
  if (currentTab === 'analytics') loadAnalytics();
});
