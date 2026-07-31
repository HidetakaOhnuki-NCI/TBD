const annotation_complete = 'complete';
const state = {
  project: null, current: null, document: null, image: null,
  tool: 'exclude', mode: 'paint', zoom: 1, drawing: false,
  currentStroke: null, redo: [], dirty: false, processing: false,
  rgbGains: {red: 1, green: 1, blue: 1}, rgbFrame: null,
  analysisStatus: {state: 'idle', progress: 0},
  foxo1UnionStatus: {state: 'not_started', progress: 0},
};
const $ = id => document.getElementById(id);
const canvas = $('canvas');
const ctx = canvas.getContext('2d');
const previewSourceCanvas = document.createElement('canvas');
const previewAdjustedCanvas = document.createElement('canvas');
const layerCanvases = {
  exclude: document.createElement('canvas'),
  retina: document.createElement('canvas'),
};

async function api(url, options = {}) {
  const response = await fetch(url, {headers: {'Content-Type': 'application/json'}, ...options});
  const payload = await response.json();
  if (!response.ok) throw Error(payload.error || response.statusText);
  return payload;
}

function rgbStorageKey() {
  return state.current ? `ib4-preview-rgb:${state.current.image_id}` : null;
}

function setRgbControls(gains) {
  state.rgbGains = gains;
  for (const channel of ['red', 'green', 'blue']) {
    $(`${channel}-gain`).value = gains[channel];
    $(`${channel}-gain-value`).textContent = `${gains[channel].toFixed(1)}×`;
  }
}

function loadRgbGains() {
  const defaults = {red: 1, green: 1, blue: 1};
  try {
    const saved = JSON.parse(localStorage.getItem(rgbStorageKey()));
    for (const channel of ['red', 'green', 'blue']) {
      const value = Number(saved?.[channel]);
      if (!Number.isFinite(value) || value < 0 || value > 3) return defaults;
      defaults[channel] = value;
    }
  } catch (_) {
    // Invalid or unavailable browser storage uses neutral display gains.
  }
  return defaults;
}

function saveRgbGains() {
  if (!rgbStorageKey()) return;
  try {
    localStorage.setItem(rgbStorageKey(), JSON.stringify(state.rgbGains));
  } catch (_) {
    // Display adjustment still works when browser storage is unavailable.
  }
}

function applyRgbGains() {
  if (!previewSourceCanvas.width) return;
  const width = previewSourceCanvas.width;
  const height = previewSourceCanvas.height;
  const source = previewSourceCanvas.getContext('2d').getImageData(0, 0, width, height);
  const adjusted = new ImageData(new Uint8ClampedArray(source.data), width, height);
  const data = adjusted.data;
  for (let index = 0; index < data.length; index += 4) {
    data[index] = Math.min(255, Math.round(data[index] * state.rgbGains.red));
    data[index + 1] = Math.min(255, Math.round(data[index + 1] * state.rgbGains.green));
    data[index + 2] = Math.min(255, Math.round(data[index + 2] * state.rgbGains.blue));
  }
  previewAdjustedCanvas.width = width;
  previewAdjustedCanvas.height = height;
  previewAdjustedCanvas.getContext('2d').putImageData(adjusted, 0, 0);
}

function scheduleRgbRedraw() {
  if (state.rgbFrame !== null) return;
  state.rgbFrame = requestAnimationFrame(() => {
    state.rgbFrame = null;
    applyRgbGains();
    redraw();
  });
}

function sourceX(clientX) {
  const rect = canvas.getBoundingClientRect();
  return Math.max(0, Math.min(state.current.width, (clientX - rect.left) * state.current.width / rect.width));
}
function sourceY(clientY) {
  const rect = canvas.getBoundingClientRect();
  return Math.max(0, Math.min(state.current.height, (clientY - rect.top) * state.current.height / rect.height));
}

function renderProject() {
  const box = $('image-list');
  box.innerHTML = '';
  let done = 0;
  let selected = 0;
  for (const image of state.project.images) {
    if (image.selected) {
      selected++;
      if (image.annotation_status === annotation_complete) done++;
    }
    const row = document.createElement('div');
    row.className = 'image-row';
    const check = document.createElement('input');
    check.type = 'checkbox';
    check.checked = image.selected;
    check.disabled = state.processing;
    check.onchange = async () => {
      state.project = await api('/api/selection', {
        method: 'POST',
        body: JSON.stringify({image_id: image.image_id, selected: check.checked}),
      });
      renderProject();
    };
    const name = document.createElement('div');
    name.className = 'image-name ' + image.annotation_status;
    name.textContent = `${image.name} [${image.source_dtype}] — ${image.annotation_status}`;
    name.onclick = () => { if (!state.processing) openImage(image.image_id); };
    row.append(check, name);
    box.append(row);
  }
  $('progress').textContent = `Completed ${done} / ${selected}`;
  renderWorkflow(done, selected);
  renderHistogramResults();
}

function renderHistogramResults(force = false) {
  const panel = $('histogram-results');
  const gallery = $('histogram-gallery');
  const histograms = state.project?.histograms || [];
  const analysisRunning = ['queued', 'running'].includes(state.analysisStatus.state);
  panel.hidden = !histograms.length || analysisRunning;
  if (!histograms.length || analysisRunning) return;
  const signature = histograms.map(item => item.url).join('|');
  if (!force && gallery.dataset.signature === signature) return;
  gallery.dataset.signature = signature;
  gallery.replaceChildren(...histograms.map(item => {
    const link = document.createElement('a');
    link.className = 'histogram-card';
    link.href = item.url;
    link.target = '_blank';
    const image = document.createElement('img');
    image.src = `${item.url}?t=${Date.now()}`;
    image.alt = `Raw and normalized IB4 intensity histogram for ${item.name}`;
    const label = document.createElement('span');
    label.textContent = item.name;
    link.append(image, label);
    return link;
  }));
}

function renderWorkflow(done, selected) {
  const analysisRunning = ['queued', 'running'].includes(state.analysisStatus.state);
  const unionRunning = ['queued', 'running'].includes(state.foxo1UnionStatus.state);
  const analysisComplete = state.analysisStatus.state === 'complete' || state.project.ib4_results_ready;
  const unionComplete = state.foxo1UnionStatus.state === 'complete' || state.project.foxo1_union_ready;
  const ready = state.project.analysis_allowed && !analysisRunning && !state.processing;
  const setStep = (id, current, complete) => {
    $(id).classList.toggle('current', current);
    $(id).classList.toggle('complete-step', complete);
  };
  setStep('step-select', selected === 0, selected > 0);
  setStep('step-annotate', selected > 0 && done < selected, selected > 0 && done === selected);
  setStep('step-analyze', state.project.analysis_allowed && !analysisComplete, analysisComplete);
  setStep('step-foxo1-union', analysisComplete && !unionComplete, unionComplete);
  setStep('step-results', unionComplete, unionComplete);
  $('analyze').disabled = state.processing || analysisRunning || !state.project.analysis_allowed;
  $('analyze').classList.toggle('analysis-ready', ready);
  $('analysis-action').classList.toggle('ready', ready);
  $('foxo1-union-run').disabled = state.processing || analysisRunning || unionRunning || !state.project.ib4_results_ready;
  $('foxo1-union-action').classList.toggle('ready', state.project.ib4_results_ready && !unionRunning);
  if (unionRunning) {
    $('foxo1-union-guidance').textContent = 'Processing one Retina at a time. The run can be resumed after interruption.';
  } else if (unionComplete) {
    $('foxo1-union-guidance').textContent = 'Validated outputs are ready. Leave overwrite unchecked to reuse matching Retina results.';
  } else if (state.project.ib4_results_ready) {
    $('foxo1-union-guidance').textContent = 'Ready: 100 um rolling-ball per Z, maximum-intensity projection, and per-Retina 3-component GMM.';
  } else {
    $('foxo1-union-guidance').textContent = 'Complete the per-retina IB4 analysis first.';
  }
  if (analysisRunning) {
    $('analysis-heading').textContent = 'Analysis is running';
    $('analysis-guidance').textContent = 'Progress is shown below. No additional clicks are needed.';
  } else if (analysisComplete) {
    $('analysis-heading').textContent = 'Analysis complete - results are ready';
    $('analysis-guidance').textContent = 'You can run the analysis again if annotations change.';
  } else if (state.project.analysis_allowed) {
    $('analysis-heading').textContent = 'Ready for per-retina GMM analysis';
    $('analysis-guidance').textContent = 'All selected images are complete. Start normalization and mask generation.';
  } else {
    const remaining = Math.max(selected - done, 0);
    $('analysis-heading').textContent = 'Complete annotations to enable analysis';
    $('analysis-guidance').textContent = remaining
      ? `${remaining} selected image${remaining === 1 ? '' : 's'} still need completion.`
      : 'Select at least one image and complete its annotation.';
  }
}

async function refreshProject() {
  state.project = await api('/api/project');
  renderProject();
}

function setAnalysisStatus(status) {
  state.analysisStatus = status;
  const active = ['queued', 'running'].includes(status.state);
  $('analysis-progress').hidden = !(active || status.state === 'failed');
  const progress = Number(status.progress || 0);
  $('analysis-progress-bar').value = progress;
  $('analysis-percent').textContent = `${progress}%`;
  $('analysis-stage').textContent = status.stage || 'Starting analysis';
  $('analysis-detail').textContent = status.error || status.detail || 'Please wait.';
  if (state.project) renderProject();
}

function setFoxo1UnionStatus(status) {
  state.foxo1UnionStatus = status;
  const active = ['queued', 'running'].includes(status.state);
  $('foxo1-union-progress').hidden = !(active || status.state === 'failed');
  const progress = Number(status.progress || 0);
  $('foxo1-union-progress-bar').value = progress;
  $('foxo1-union-percent').textContent = `${progress}%`;
  $('foxo1-union-stage').textContent = status.stage || 'Waiting';
  $('foxo1-union-detail').textContent = status.error || status.detail || 'Please wait.';
  const failures = status.failed_retinas || {};
  $('foxo1-union-failures').replaceChildren(...Object.entries(failures).map(([retina, error]) => {
    const item = document.createElement('li');
    item.textContent = `${retina}: ${error}`;
    return item;
  }));
  if (state.project) renderProject();
}

function metric(value, digits = 3) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : 'NA';
}

async function renderFoxo1UnionResults() {
  try {
    const results = await api('/api/foxo1-union-results');
    const rows = [...results.rows].sort((a, b) => a.retina_id.localeCompare(b.retina_id));
    $('foxo1-union-results').hidden = false;
    $('foxo1-union-output').textContent = results.output_dir;
    $('foxo1-union-gallery').replaceChildren(...rows.flatMap(row => {
      const link = document.createElement('a');
      link.className = 'foxo1-qc-card';
      link.href = row.qc_url;
      link.target = '_blank';
      const image = document.createElement('img');
      image.src = `${row.qc_url}?t=${Date.now()}`;
      image.alt = `FOXO1 and 2D IB4 union QC for ${row.retina_id}`;
      const label = document.createElement('span');
      label.textContent = `${row.retina_id} — FOXO1+ QC`;
      link.append(image, label);
      const histogram = document.createElement('a');
      histogram.className = 'foxo1-qc-card';
      histogram.href = row.histogram_url;
      histogram.target = '_blank';
      const histogramImage = document.createElement('img');
      histogramImage.src = `${row.histogram_url}?t=${Date.now()}`;
      histogramImage.alt = `FOXO1 3-component GMM histogram for ${row.retina_id}`;
      const histogramLabel = document.createElement('span');
      histogramLabel.textContent = `${row.retina_id} — FOXO1 GMM`;
      histogram.append(histogramImage, histogramLabel);
      return [link, histogram];
    }));
    const body = $('foxo1-union-table').querySelector('tbody');
    body.replaceChildren(...rows.map(row => {
      const tr = document.createElement('tr');
      const values = [
        row.retina_id, row.z_plane_count, row.backend_used, metric(row.ib4_union_area_um2),
        metric(row.foxo1_threshold), metric(row.foxo1_positive_area_um2),
        metric(row.foxo1_positive_ib4_fraction, 4), metric(row.foxo1_positive_integrated_intensity, 1),
        metric(row.foxo1_positive_mean_intensity), metric(row.foxo1_positive_median_intensity),
        metric(row.foxo1_positive_maximum_intensity), metric(row.total_seconds, 1),
      ];
      values.forEach((value, index) => {
        const td = document.createElement('td');
        td.textContent = value;
        if (index === 5 || index === 7) td.className = 'primary-metric';
        tr.append(td);
      });
      return tr;
    }));
  } catch (error) {
    if (state.foxo1UnionStatus.state === 'complete') $('message').textContent = `Could not load FOXO1 results: ${error.message}`;
  }
}

function setProcessing(active, status = {}) {
  state.processing = active;
  $('processing-panel').hidden = !active;
  const progress = Number(status.progress || 0);
  $('completion-progress').value = progress;
  $('processing-percent').textContent = `${progress}%`;
  $('processing-stage').textContent = status.stage || 'Submitting annotation';
  $('processing-detail').textContent = status.detail || 'Please wait. Do not click Complete again.';
  $('complete').disabled = active;
  $('complete').textContent = active ? 'Processing…' : 'Complete and next';
  for (const id of ['undo', 'redo', 'clear-layer', 'exclude-tool', 'retina-tool', 'eraser', 'brush-width', 'brush-width-number']) {
    $(id).disabled = active;
  }
  if (state.project) renderProject();
}

async function openImage(id) {
  if (state.processing) return;
  if (state.dirty && !confirm('Discard unsaved changes?')) return;
  state.current = state.project.images.find(image => image.image_id === id);
  state.document = await api('/api/annotation/' + id);
  state.redo = [];
  state.image = new Image();
  state.image.onload = () => {
    canvas.width = state.image.naturalWidth;
    canvas.height = state.image.naturalHeight;
    previewSourceCanvas.width = canvas.width;
    previewSourceCanvas.height = canvas.height;
    previewSourceCanvas.getContext('2d').drawImage(state.image, 0, 0);
    setRgbControls(loadRgbGains());
    applyRgbGains();
    fit();
    redraw();
  };
  const previewUrl = state.current.preview_url + '?t=' + Date.now();
  state.image.onerror = async () => {
    let detail = `Could not load ${state.current.name}`;
    try {
      const response = await fetch(previewUrl);
      const payload = await response.json();
      if (payload.error) detail = payload.error;
    } catch (_) {
      // Retain the filename-specific fallback when the server response is unavailable.
    }
    $('message').textContent = 'Preview error: ' + detail;
  };
  state.image.src = previewUrl;
  state.dirty = false;
  $('message').textContent = state.current.name;
  const job = await api('/api/annotation-status/' + id);
  if (job.state === 'queued' || job.state === 'running') {
    setProcessing(true, job);
    pollAnnotationCompletion(id);
  }
}

function drawStroke(stroke, targetCtx) {
  const sx = canvas.width / state.current.width;
  const sy = canvas.height / state.current.height;
  targetCtx.save();
  targetCtx.globalCompositeOperation = stroke.mode === 'erase' ? 'destination-out' : 'source-over';
  targetCtx.strokeStyle = stroke.layer === 'exclude' ? 'rgba(255,35,65,.75)' : 'rgba(0,235,255,.55)';
  targetCtx.fillStyle = targetCtx.strokeStyle;
  targetCtx.lineCap = 'round';
  targetCtx.lineJoin = 'round';
  targetCtx.lineWidth = stroke.width * (sx + sy) / 2;
  targetCtx.beginPath();
  const points = stroke.points;
  if (points.length === 1) {
    targetCtx.arc(points[0][0] * sx, points[0][1] * sy, targetCtx.lineWidth / 2, 0, Math.PI * 2);
    targetCtx.fill();
  } else {
    targetCtx.moveTo(points[0][0] * sx, points[0][1] * sy);
    for (let i = 1; i < points.length; i++) targetCtx.lineTo(points[i][0] * sx, points[i][1] * sy);
    targetCtx.stroke();
  }
  targetCtx.restore();
}

function redraw() {
  if (!state.image) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(previewAdjustedCanvas, 0, 0);
  for (const layer of ['retina', 'exclude']) {
    const surface = layerCanvases[layer];
    if (surface.width !== canvas.width || surface.height !== canvas.height) {
      surface.width = canvas.width;
      surface.height = canvas.height;
    }
    const layerCtx = surface.getContext('2d');
    layerCtx.clearRect(0, 0, surface.width, surface.height);
    for (const stroke of state.document.strokes) if (stroke.layer === layer) drawStroke(stroke, layerCtx);
    if (state.currentStroke?.layer === layer) drawStroke(state.currentStroke, layerCtx);
    if ($(layer === 'exclude' ? 'show-exclude' : 'show-retina').checked) ctx.drawImage(surface, 0, 0);
  }
}

function pointerDown(event) {
  if (!state.current || state.processing) return;
  state.drawing = true;
  state.currentStroke = {
    layer: state.tool,
    mode: state.mode,
    width: Number($('brush-width-number').value),
    points: [[sourceX(event.clientX), sourceY(event.clientY)]],
  };
  canvas.setPointerCapture(event.pointerId);
}
function pointerMove(event) {
  if (!state.drawing) return;
  state.currentStroke.points.push([sourceX(event.clientX), sourceY(event.clientY)]);
  redraw();
}
function pointerUp() {
  if (!state.drawing) return;
  state.drawing = false;
  state.document.strokes.push(state.currentStroke);
  state.currentStroke = null;
  state.redo = [];
  state.dirty = true;
  redraw();
}

async function openNextIncomplete(completedImageId) {
  const selected = state.project.images.filter(image => image.selected);
  const currentIndex = selected.findIndex(image => image.image_id === completedImageId);
  const next = selected.slice(currentIndex + 1).find(image => image.annotation_status !== annotation_complete);
  if (next) await openImage(next.image_id);
}

async function pollAnnotationCompletion(imageId) {
  try {
    const job = await api('/api/annotation-status/' + imageId);
    if (job.state === 'queued' || job.state === 'running') {
      setProcessing(true, job);
      setTimeout(() => pollAnnotationCompletion(imageId), 600);
      return;
    }
    if (job.state === 'complete') {
      setProcessing(true, job);
      state.dirty = false;
      await refreshProject();
      $('message').textContent = 'Annotation masks saved successfully.';
      setProcessing(false);
      await openNextIncomplete(imageId);
      return;
    }
    if (job.state === 'failed') {
      setProcessing(true, job);
      $('processing-detail').textContent = job.error || job.detail;
      $('message').textContent = 'Error: ' + (job.error || 'mask generation failed');
      setProcessing(false);
    }
  } catch (error) {
    $('message').textContent = 'Error while checking progress: ' + error.message;
    setProcessing(false);
  }
}

async function completeAnnotation() {
  if (!state.current || state.processing) return;
  state.document.complete = true;
  setProcessing(true, {stage: 'Submitting annotation', progress: 0, detail: 'Saving strokes and starting mask generation.'});
  $('message').textContent = 'Processing started. Please wait; no additional clicks are needed.';
  try {
    await api('/api/annotation/' + state.current.image_id, {
      method: 'POST',
      body: JSON.stringify(state.document),
    });
    state.dirty = false;
    pollAnnotationCompletion(state.current.image_id);
  } catch (error) {
    $('message').textContent = 'Error: ' + error.message;
    setProcessing(false);
  }
}

function setTool(layer, mode = 'paint') {
  state.tool = layer;
  state.mode = mode;
  for (const id of ['exclude-tool', 'retina-tool', 'eraser']) $(id).classList.remove('active');
  $(mode === 'erase' ? 'eraser' : layer + '-tool').classList.add('active');
}
function setZoom(zoom) {
  state.zoom = Math.max(.1, Math.min(8, zoom));
  canvas.style.width = (canvas.width * state.zoom) + 'px';
  canvas.style.height = (canvas.height * state.zoom) + 'px';
}
function fit() {
  const viewport = $('viewport');
  if (!canvas.width) return;
  setZoom(Math.min(viewport.clientWidth / canvas.width, viewport.clientHeight / canvas.height, 1));
}

canvas.addEventListener('pointerdown', pointerDown);
canvas.addEventListener('pointermove', pointerMove);
canvas.addEventListener('pointerup', pointerUp);
canvas.addEventListener('pointercancel', pointerUp);
$('exclude-tool').onclick = () => setTool('exclude');
$('retina-tool').onclick = () => setTool('retina');
$('eraser').onclick = () => setTool(state.tool, 'erase');
$('brush-width').oninput = event => $('brush-width-number').value = event.target.value;
$('brush-width-number').oninput = event => $('brush-width').value = Math.min(2000, event.target.value);
$('undo').onclick = () => { if (state.document?.strokes.length) { state.redo.push(state.document.strokes.pop()); state.dirty = true; redraw(); } };
$('redo').onclick = () => { if (state.redo.length) { state.document.strokes.push(state.redo.pop()); state.dirty = true; redraw(); } };
$('show-exclude').onchange = redraw;
$('show-retina').onchange = redraw;
for (const channel of ['red', 'green', 'blue']) {
  $(`${channel}-gain`).oninput = event => {
    state.rgbGains[channel] = Number(event.target.value);
    $(`${channel}-gain-value`).textContent = `${state.rgbGains[channel].toFixed(1)}×`;
    saveRgbGains();
    scheduleRgbRedraw();
  };
}
$('reset-rgb').onclick = () => {
  setRgbControls({red: 1, green: 1, blue: 1});
  saveRgbGains();
  scheduleRgbRedraw();
};
$('clear-layer').onclick = () => {
  if (!state.document) return;
  if (!confirm('Clear the active ' + (state.tool === 'exclude' ? 'exclusion' : 'retina ROI') + ' layer?')) return;
  state.document.strokes = state.document.strokes.filter(stroke => stroke.layer !== state.tool);
  state.redo = [];
  state.dirty = true;
  redraw();
};
$('zoom-in').onclick = () => setZoom(state.zoom * 1.25);
$('zoom-out').onclick = () => setZoom(state.zoom / 1.25);
$('fit').onclick = fit;
$('complete').onclick = completeAnnotation;

async function pollAnalysis() {
  try {
    const status = await api('/api/analysis-status');
    setAnalysisStatus(status);
    if (status.state === 'running' || status.state === 'queued') {
      $('message').textContent = `${status.stage}: ${status.detail}`;
      setTimeout(pollAnalysis, 800);
    } else if (status.state === 'complete') {
      $('message').textContent = 'IB4 analysis completed. FOXO1 union quantification is now available.';
      await refreshProject();
      renderHistogramResults(true);
    } else if (status.state === 'failed') {
      $('message').textContent = 'Analysis error: ' + status.error;
    }
  } catch (error) {
    $('message').textContent = 'Could not read analysis progress: ' + error.message;
    setTimeout(pollAnalysis, 1500);
  }
}
$('analyze').onclick = async () => {
  try {
    setAnalysisStatus({state: 'running', stage: 'Starting analysis', progress: 0, detail: 'Preparing the per-retina GMM workflow.'});
    await api('/api/analyze', {method: 'POST', body: '{}'});
    $('message').textContent = 'Per-retina GMM analysis started.';
    pollAnalysis();
  } catch (error) {
    $('message').textContent = 'Error: ' + error.message;
    const status = await api('/api/analysis-status');
    setAnalysisStatus(status);
  }
};

async function pollFoxo1Union() {
  try {
    const status = await api('/api/foxo1-union-status');
    setFoxo1UnionStatus(status);
    if (['queued', 'running'].includes(status.state)) {
      $('message').textContent = `${status.stage}: ${status.detail}`;
      setTimeout(pollFoxo1Union, 1000);
    } else if (status.state === 'complete') {
      $('message').textContent = 'FOXO1 union quantification completed.';
      await refreshProject();
      await renderFoxo1UnionResults();
    } else if (status.state === 'failed') {
      $('message').textContent = `FOXO1 union error: ${status.error}`;
      await renderFoxo1UnionResults();
    }
  } catch (error) {
    $('message').textContent = `Could not read FOXO1 union progress: ${error.message}`;
    setTimeout(pollFoxo1Union, 1500);
  }
}

$('foxo1-union-run').onclick = async () => {
  try {
    const overwrite = $('foxo1-union-overwrite').checked;
    setFoxo1UnionStatus({state: 'queued', stage: 'Starting FOXO1 union quantification', progress: 0, detail: 'Validating selected Retina inputs.'});
    await api('/api/foxo1-union', {method: 'POST', body: JSON.stringify({overwrite})});
    $('message').textContent = 'FOXO1 union quantification started.';
    pollFoxo1Union();
  } catch (error) {
    $('message').textContent = `Error: ${error.message}`;
    setFoxo1UnionStatus(await api('/api/foxo1-union-status'));
  }
};

window.addEventListener('beforeunload', event => {
  if (state.dirty || state.processing) {
    event.preventDefault();
    event.returnValue = '';
  }
});
async function initialize() {
  await refreshProject();
  const status = await api('/api/analysis-status');
  setAnalysisStatus(status);
  if (status.state === 'running' || status.state === 'queued') pollAnalysis();
  const unionStatus = await api('/api/foxo1-union-status');
  setFoxo1UnionStatus(unionStatus);
  if (['running', 'queued'].includes(unionStatus.state)) pollFoxo1Union();
  if (unionStatus.state === 'complete' || unionStatus.state === 'failed') renderFoxo1UnionResults();
}
initialize();
