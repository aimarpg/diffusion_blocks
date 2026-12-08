const byId = id => document.getElementById(id);
const panels = [];
let catalogue;
let activePanel;
let running = false;
let evidence;
let evidenceRequest;
const speedFormat = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 3});

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : 'Check the generation settings and try again.');
  }
  return data;
}

function updatePanels() {
  const tabs = byId('panel-tabs');
  tabs.replaceChildren();
  for (const panel of panels) {
    const tab = element('button', catalogue.models.find(model => model.id === panel.select.value).label);
    tab.type = 'button';
    tab.setAttribute('aria-controls', panel.node.id);
    tab.addEventListener('click', () => showPanel(panel));
    panel.tab = tab;
    tabs.append(tab);
    panel.select.disabled = running;
    panel.remove.disabled = running || panels.length === 1;
  }
  showPanel(activePanel);
  byId('controls').disabled = running || panels.length === 0;
  byId('add-panel').disabled = running || !nextModel() || panels.length >= catalogue.max_panels;
  updateSpeedCharts();
}

function showPanel(selected) {
  activePanel = selected;
  for (const panel of panels) {
    const current = panel === selected;
    panel.node.classList.toggle('active', current);
    panel.tab.setAttribute('aria-pressed', String(current));
  }
}

function nextModel() {
  return catalogue.models.find(model => model.available && !panels.some(panel => panel.select.value === model.id));
}

function describeModel(panel, model) {
  const availability = model.ready ? 'Ready.' : 'Downloads on first use.';
  panel.description.textContent = model.description + ' ' + availability;
}

function resetResult(panel, message = 'Ready for a story opening.') {
  panel.state.textContent = message;
  panel.state.hidden = false;
  delete panel.state.dataset.error;
  panel.speed = null;
  panel.speedValue.textContent = 'Measured after generation';
  panel.speedBar.style.width = '0%';
  for (const node of [panel.text, panel.timing, panel.savedMetric, panel.speedAxis]) node.hidden = true;
}

let panelNumber = 0;
function addPanel(model) {
  const node = byId('panel-template').content.firstElementChild.cloneNode(true);
  node.id = 'model-panel-' + ++panelNumber;
  const panel = {
    node, select: node.querySelector('select'), remove: node.querySelector('.remove'),
    state: node.querySelector('.state'), text: node.querySelector('.continuation'),
    timing: node.querySelector('.timing'), savedMetric: node.querySelector('.saved-metric'),
    description: node.querySelector('.description'),
    speedAxis: node.querySelector('.speed-axis'), speedValue: node.querySelector('.speed-value'),
    speedBar: node.querySelector('.speed-bar'), speedMax: node.querySelector('.speed-max'),
  };
  const groups = new Map();
  for (const option of catalogue.models.filter(item => item.available)) {
    if (!groups.has(option.group)) {
      const group = element('optgroup');
      group.label = option.group || 'Checkpoints';
      groups.set(option.group, group);
      panel.select.append(group);
    }
    groups.get(option.group).append(new Option(option.label, option.id));
  }
  panel.select.value = model.id;
  describeModel(panel, model);
  panel.select.addEventListener('change', () => {
    describeModel(panel, catalogue.models.find(item => item.id === panel.select.value));
    resetResult(panel);
    updatePanels();
  });
  panel.remove.addEventListener('click', () => {
    const index = panels.indexOf(panel);
    panels.splice(index, 1);
    panel.node.remove();
    if (activePanel === panel) activePanel = panels[Math.min(index, panels.length - 1)];
    updatePanels();
    activePanel.select.focus();
  });
  panels.push(panel);
  activePanel = panel;
  resetResult(panel);
  byId('panels').append(node);
  updatePanels();
}

function metricLabel(metric) {
  return metric === 'next_token_ce' ? 'Next-token cross-entropy' : 'Diffusion loss_sigma_max';
}

function updateSpeedCharts() {
  const peak = Math.max(0, ...panels.map(panel => panel.speed ?? 0));
  if (!peak) return;
  const step = 10 ** Math.floor(Math.log10(peak));
  const scale = Math.ceil(peak / step) * step;
  for (const panel of panels) {
    if (panel.speed === null) continue;
    panel.speedValue.textContent = speedFormat.format(panel.speed) + ' tokens/s';
    panel.speedBar.style.width = (100 * panel.speed / scale) + '%';
    panel.speedMax.textContent = speedFormat.format(scale) + ' tokens/s';
    panel.speedAxis.hidden = false;
  }
}

function renderResult(panel, result) {
  panel.state.hidden = Boolean(result.continuation);
  panel.state.textContent = result.first_eos_index === 0 ? 'The model ended the story immediately.' : 'No visible text.';
  panel.text.textContent = result.continuation;
  panel.text.hidden = !result.continuation;
  const timing = [
    result.method === 'baseline' ? 'Autoregressive' : 'Diffusion',
    result.seconds.toFixed(2) + ' s generation',
  ];
  if (result.load_seconds !== null) timing.push(result.load_seconds.toFixed(2) + ' s loading');
  if (result.first_eos_index !== null) timing.push('EOS after ' + result.first_eos_index + ' visible tokens');
  panel.timing.textContent = timing.join(' · ');
  panel.timing.hidden = false;
  if (Number.isFinite(result.tokens_per_second) && result.tokens_per_second > 0) {
    panel.speed = result.tokens_per_second;
    updateSpeedCharts();
  }
  const match = evidence?.metrics.find(row => row.sha256 === result.checkpoint_sha256);
  if (match) {
    panel.savedMetric.textContent = 'Saved evaluation · ' + metricLabel(match.metric) + ' ' + match.value.toFixed(3);
    panel.savedMetric.hidden = false;
  }
}

function watchDownload(panel, model) {
  let active = true;
  let timer;
  async function check() {
    try {
      const data = await request('/api/models');
      if (!active) return;
      const status = data.models.find(item => item.id === model.id);
      if (status.download) {
        const {received, total} = status.download;
        const percent = Math.floor(100 * received / total);
        panel.state.textContent = percent === 100 ? 'Verifying checkpoint…' : 'Downloading checkpoint · ' + percent + '%';
      } else if (status.ready) {
        panel.state.textContent = 'Preparing or generating with checkpoint…';
      }
    } catch {
      // Generation reports any server errors in the result panel.
    }
    if (active) timer = setTimeout(check, 1000);
  }
  timer = setTimeout(check, 1000);
  return () => {
    active = false;
    clearTimeout(timer);
  };
}

const prompt = byId('prompt');
prompt.addEventListener('keydown', event => {
  if (event.key !== 'Tab' || event.shiftKey || event.altKey || event.ctrlKey || event.metaKey || prompt.value) return;
  event.preventDefault();
  prompt.value = prompt.placeholder;
});

byId('composer').addEventListener('submit', async event => {
  event.preventDefault();
  if (running || !panels.length) return;
  const settings = {prompt: prompt.value, seed: Number(byId('seed').value),
    max_new_tokens: Number(byId('tokens').value)};
  if (!settings.prompt.trim()) {
    byId('notice').textContent = 'Enter a story opening.';
    prompt.focus();
    return;
  }
  running = true;
  updatePanels();
  byId('notice').textContent = 'Running one checkpoint at a time…';
  for (const panel of panels) resetResult(panel, 'Queued');
  let completed = 0;
  for (const panel of panels) {
    const model = catalogue.models.find(item => item.id === panel.select.value);
    resetResult(panel, model.ready ? 'Preparing or generating with checkpoint…' : 'Preparing download…');
    const stopWatching = model.release ? watchDownload(panel, model) : null;
    try {
      const result = await request('/api/generate', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({...settings, model_id: panel.select.value}),
      });
      model.ready = true;
      for (const item of panels.filter(item => item.select.value === model.id)) describeModel(item, model);
      renderResult(panel, result);
      completed++;
    } catch (error) {
      resetResult(panel, error.message);
      panel.state.dataset.error = '';
      panel.speedValue.textContent = 'Unavailable';
    } finally {
      stopWatching?.();
    }
  }
  byId('notice').textContent = completed + ' of ' + panels.length + ' models finished.';
  running = false;
  updatePanels();
});

byId('add-panel').addEventListener('click', () => {
  addPanel(nextModel());
  activePanel.select.focus();
});

function variantLabel(column) {
  const [group, ...variant] = column.split('_');
  const label = {baseline: 'Baseline', diffusion_original: 'Diffusion · original noise',
    diffusion_adjusted: 'Diffusion · adjusted noise'}[variant.join('_')];
  return group + ' · ' + label;
}

function renderEvidence() {
  const content = byId('evidence-content');
  const samples = element('article', undefined, 'surface evidence-card');
  const selector = element('select');
  selector.id = 'saved-opening';
  const label = element('label', 'Story opening');
  label.htmlFor = selector.id;
  const opening = element('blockquote');
  const examples = element('div', undefined, 'saved-examples');
  evidence.examples.forEach((example, index) => selector.add(new Option(example.prompt, index)));
  function selectExample() {
    const example = evidence.examples[Number(selector.value)];
    opening.textContent = example.prompt;
    examples.replaceChildren();
    for (const metric of evidence.metrics) {
      const card = element('div', undefined, 'saved-example');
      card.append(element('h3', variantLabel(metric.column)),
        element('p', example[metric.column] || 'No visible continuation.', 'continuation'));
      examples.append(card);
    }
  }
  selector.addEventListener('change', selectExample);
  selectExample();
  samples.append(element('h2', 'Matched continuations'), label, selector, opening, examples);
  content.replaceChildren(samples);
}

function getEvidence() {
  if (!evidenceRequest) {
    evidenceRequest = request('/api/evidence').then(data => {
      evidence = data;
      renderEvidence();
    }).catch(error => {
      evidenceRequest = undefined;
      byId('evidence-content').textContent = error.message;
    });
  }
}

for (const button of document.querySelectorAll('.view-button')) {
  button.addEventListener('click', () => {
    const showEvidence = button.dataset.view === 'evidence';
    byId('compare').hidden = showEvidence;
    byId('evidence').hidden = !showEvidence;
    for (const item of document.querySelectorAll('.view-button')) {
      item.setAttribute('aria-pressed', String(item === button));
    }
    if (showEvidence) getEvidence();
  });
}

async function start() {
  try {
    catalogue = await request('/api/models');
    byId('runtime').textContent = catalogue.device.toUpperCase() + ' · ' + catalogue.precision.toUpperCase();
    byId('seed').value = catalogue.generation.seed;
    byId('tokens').value = catalogue.generation.max_new_tokens;
    byId('tokens').max = catalogue.generation.max_total_tokens - 1;
    if (catalogue.max_prompt_chars) prompt.maxLength = catalogue.max_prompt_chars;
    const available = catalogue.models.filter(model => model.available);
    const unavailable = catalogue.models.filter(model => !model.available);
    byId('availability').hidden = !unavailable.length;
    for (const model of unavailable) {
      byId('unavailable-list').append(element('li', model.label + ' · ' + model.unavailable_reason));
    }
    const priority = [...new Set([...catalogue.preferred_models, ...available.map(model => model.id)])];
    const defaults = priority.map(id => available.find(model => model.id === id)).filter(Boolean)
      .sort((a, b) => Number(b.ready) - Number(a.ready));
    for (const model of defaults.slice(0, Math.min(2, catalogue.max_panels))) addPanel(model);
    if (panels.length) showPanel(panels[0]);
    byId('notice').textContent = available.length ? '' :
      'No live checkpoints are available. Open Project results to see the saved comparisons.';
    getEvidence();
  } catch (error) {
    byId('notice').textContent = error.message;
  }
}

start();
