const byId = id => document.getElementById(id);
const panels = [];
let catalogue;
let activePanel;
let running = false;
let evidence;
let evidenceRequest;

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
    const tab = element('button', panel.select.value);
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

function resetResult(panel, message = 'Ready for a story opening.') {
  panel.state.textContent = message;
  panel.state.hidden = false;
  delete panel.state.dataset.error;
  for (const node of [panel.text, panel.timing, panel.savedMetric]) node.hidden = true;
}

let panelNumber = 0;
function addPanel(model) {
  const node = byId('panel-template').content.firstElementChild.cloneNode(true);
  node.id = 'model-panel-' + ++panelNumber;
  const panel = {
    node, select: node.querySelector('select'), remove: node.querySelector('.remove'),
    state: node.querySelector('.state'), text: node.querySelector('.continuation'),
    timing: node.querySelector('.timing'), savedMetric: node.querySelector('.saved-metric'),
  };
  const description = node.querySelector('.description');
  for (const option of catalogue.models.filter(item => item.available)) {
    panel.select.add(new Option(option.id + ' · ' + option.label, option.id));
  }
  panel.select.value = model.id;
  description.textContent = model.description;
  panel.select.addEventListener('change', () => {
    description.textContent = catalogue.models.find(item => item.id === panel.select.value).description;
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

function renderResult(panel, result) {
  panel.state.hidden = Boolean(result.continuation);
  panel.state.textContent = result.first_eos_index === 0 ? 'The model ended the story immediately.' : 'No visible text.';
  panel.text.textContent = result.continuation;
  panel.text.hidden = !result.continuation;
  const timing = [
    result.method === 'baseline' ? 'Autoregressive' : 'Diffusion',
    result.seconds.toFixed(2) + ' s generation',
    result.tokens_per_second.toFixed(1) + ' computed tokens/s',
  ];
  if (result.load_seconds !== null) timing.push(result.load_seconds.toFixed(2) + ' s loading');
  if (result.first_eos_index !== null) timing.push('EOS after ' + result.first_eos_index + ' visible tokens');
  panel.timing.textContent = timing.join(' · ');
  panel.timing.hidden = false;
  const match = evidence?.metrics.find(row => row.sha256 === result.checkpoint_sha256);
  if (match) {
    panel.savedMetric.textContent = 'Saved evaluation · ' + metricLabel(match.metric) + ' ' + match.value.toFixed(3);
    panel.savedMetric.hidden = false;
  }
}

byId('composer').addEventListener('submit', async event => {
  event.preventDefault();
  if (running || !panels.length) return;
  const settings = {prompt: byId('prompt').value, seed: Number(byId('seed').value),
    max_new_tokens: Number(byId('tokens').value)};
  if (!settings.prompt.trim()) {
    byId('notice').textContent = 'Enter a story opening.';
    byId('prompt').focus();
    return;
  }
  running = true;
  updatePanels();
  byId('notice').textContent = 'Running one checkpoint at a time…';
  for (const panel of panels) resetResult(panel, 'Queued');
  let completed = 0;
  for (const panel of panels) {
    resetResult(panel, 'Waiting for checkpoint…');
    try {
      const result = await request('/api/generate', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({...settings, model_id: panel.select.value}),
      });
      renderResult(panel, result);
      completed++;
    } catch (error) {
      resetResult(panel, error.message);
      panel.state.dataset.error = '';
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
  const summary = element('article', undefined, 'surface evidence-card');
  summary.append(element('h2', 'Quick evaluation'));
  const settings = evidence.settings;
  summary.append(element('p', [
    settings.precision.toUpperCase(), settings.prompt_count + ' prompts',
    settings.max_new_tokens + ' new tokens', 'seed ' + settings.seeds.join(', '),
  ].join(' · ')));
  const table = element('table');
  const header = table.createTHead().insertRow();
  for (const title of ['Checkpoint', 'Metric', 'Value', 'Perplexity']) {
    const cell = element('th', title);
    cell.scope = 'col';
    header.append(cell);
  }
  const body = table.createTBody();
  for (const metric of evidence.metrics) {
    const row = body.insertRow();
    const cell = row.insertCell();
    const hash = element('small', metric.sha256.slice(0, 12));
    hash.title = metric.sha256;
    cell.append(variantLabel(metric.column), hash);
    row.insertCell().textContent = metricLabel(metric.metric);
    row.insertCell().textContent = metric.value.toFixed(3);
    row.insertCell().textContent = metric.perplexity === null ? '—' : metric.perplexity.toFixed(3);
  }
  const caveats = element('details');
  const limitations = element('ul');
  for (const item of evidence.limitations) limitations.append(element('li', item));
  caveats.append(element('summary', 'Evaluation limitations'), limitations);
  summary.append(table, caveats);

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
  content.replaceChildren(summary, samples);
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
    if (catalogue.max_prompt_chars) byId('prompt').maxLength = catalogue.max_prompt_chars;
    const available = catalogue.models.filter(model => model.available);
    const unavailable = catalogue.models.filter(model => !model.available);
    byId('availability').hidden = !unavailable.length;
    for (const model of unavailable) {
      byId('unavailable-list').append(element('li', model.id + ' · ' + model.unavailable_reason));
    }
    const priority = [...new Set([...catalogue.preferred_models, ...available.map(model => model.id)])];
    const defaults = priority.map(id => available.find(model => model.id === id)).filter(Boolean);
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
