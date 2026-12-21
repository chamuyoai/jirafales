const healthStamp = document.getElementById('health-stamp');
const healthMeta = document.getElementById('health-meta');
const pyOut = document.getElementById('py-output');
const driveFiles = document.getElementById('drive-files');
const driveHint = document.getElementById('drive-hint');
const driveOAuthLink = document.getElementById('drive-oauth-link');
const driveDisconnect = document.getElementById('drive-disconnect');
const evoGroups = document.getElementById('evolution-groups');
const modFilter = document.getElementById('mod-filter');

const ROLE_MAP = {
  '__init__.py': ['Core Runtime', 'Package entry · 0.1.0'],
  'cli.py': ['Core Runtime', 'Command dispatcher'],
  'drive_bus.py': ['Core Runtime', 'Drive REST v3 bridge'],
  'gemini_live.py': ['Core Runtime', 'Live Gemini REST client'],
  'ai_studio_runtime.py': ['Core Runtime', 'Stateless runtime config'],
  'local_eval.py': ['Evaluation & Stats', 'Offline rubric & gate runner'],
  'real_evaluator.py': ['Evaluation & Stats', 'Paired evaluator'],
  'eval_scoring.py': ['Evaluation & Stats', '5-axis & Pareto scoring'],
  'stats_gate.py': ['Evaluation & Stats', 'Statistical promotion gate'],
  'checks.py': ['Evaluation & Stats', 'Deterministic checks'],
  'strands_eval_suite.py': ['Evaluation & Stats', 'Cascade suite runner'],
  'validation_lab.py': ['Evaluation & Stats', 'Split validation harness'],
  'macro_evolver.py': ['Evolution Engines', 'Multi-round prompt evolver'],
  'gepa_asi.py': ['Evolution Engines', 'Reflective Pareto search'],
  'openevolve.py': ['Evolution Engines', 'Open-ended mutation loop'],
  'ratchet.py': ['Evolution Engines', 'Monotonic keep/revert gate'],
  'drift_watch.py': ['Evolution Engines', 'Regression & drift detector'],
  'memory_decay.py': ['Evolution Engines', 'Outcome aging & pruning'],
  'ecosystem_review.py': ['Evolution Engines', 'Cross-skill audit'],
  'routing_lab.py': ['Evolution Engines', 'Skill routing experiments'],
  'research_primitives.py': ['Evolution Engines', 'Hypothesis & ablation helpers'],
  'catalog.py': ['Data & Suites', 'Skill/module registry'],
  'chamuyo_eval_suite.json': ['Data & Suites', 'Pinned evaluation cases'],
  'chamuyo_gravity_bank.json': ['Data & Suites', 'Banned default clichés'],
};

let allFiles = [];
let activeFolderId = '';
let driveConnected = false;

function renderModules(filterText = '') {
  const q = filterText.trim().toLowerCase();
  const buckets = new Map();
  for (const name of allFiles) {
    const [group, desc] = ROLE_MAP[name] || ['Other', 'Runner file'];
    if (q && !name.toLowerCase().includes(q) && !desc.toLowerCase().includes(q) && !group.toLowerCase().includes(q)) continue;
    if (!buckets.has(group)) buckets.set(group, []);
    buckets.get(group).push([name, desc]);
  }
  const order = ['Core Runtime', 'Evaluation & Stats', 'Evolution Engines', 'Data & Suites', 'Other'];
  evoGroups.innerHTML = order
    .filter((g) => buckets.has(g))
    .map((g) => `
      <div class="group">
        <h3>${g} (${buckets.get(g).length})</h3>
        ${buckets.get(g).map(([n, d]) => `<div class="mod-row"><code>${n}</code><span>${d}</span></div>`).join('')}
      </div>
    `).join('') || '<p class="hint">No modules match that filter.</p>';
}

async function pullDrive(folderId = activeFolderId) {
  activeFolderId = folderId;
  driveFiles.innerHTML = '<li class="empty">Fetching from Google Drive…</li>';
  try {
    const res = await fetch('/api/drive/list', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folderId }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Drive request failed');
    if (!data.files.length) {
      driveFiles.innerHTML = '<li class="empty">No matching files in this folder.</li>';
      return;
    }
    driveFiles.innerHTML = data.files.map((f) => {
      const prefix = f.mimeType === 'application/vnd.google-apps.folder' ? '[DIR] ' : '';
      return `<li><a href="${f.webViewLink || '#'}" target="_blank" rel="noreferrer">${prefix}${f.name}</a><span>${(f.modifiedTime || '').slice(0, 10)}</span></li>`;
    }).join('');
  } catch (err) {
    driveFiles.innerHTML = `<li class="empty">${err.message}</li>`;
  }
}

async function loadHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    driveConnected = Boolean(data.drive_connected);
    healthStamp.textContent = data.python_available ? 'BRIDGE READY' : 'STATIC / DRIVE';
    healthStamp.className = 'stamp ok';
    healthMeta.textContent = `stateless · ${new Date(data.timestamp).toLocaleTimeString()}`;
    document.getElementById('st-py').textContent = data.python_version;
    document.getElementById('st-node').textContent = data.node;
    document.getElementById('st-auth').textContent = data.auth_mode;

    if (driveConnected) {
      driveOAuthLink.hidden = true;
      driveDisconnect.hidden = data.auth_mode === 'env_token';
      driveHint.textContent = `Connected via server (${data.auth_mode}). Zero credentials exposed to the browser.`;
      pullDrive('');
    } else if (data.oauth_configured) {
      driveOAuthLink.hidden = false;
      driveDisconnect.hidden = true;
      driveHint.textContent = 'Click Connect Google Drive once—tokens stay server-side with automatic refresh.';
      driveFiles.innerHTML = '<li class="empty">Not connected yet.</li>';
    } else {
      driveOAuthLink.hidden = false;
      driveDisconnect.hidden = true;
      driveHint.textContent = 'Set GOOGLE_CLIENT_ID + GOOGLE_CLIENT_SECRET (or GOOGLE_DRIVE_ACCESS_TOKEN) in server secrets.';
      driveFiles.innerHTML = '<li class="empty">Waiting for server OAuth secrets.</li>';
    }
  } catch (err) {
    healthStamp.textContent = 'OFFLINE';
    healthMeta.textContent = err.message;
  }
}

async function loadLocalModules() {
  try {
    const res = await fetch('/api/local-files');
    const data = await res.json();
    allFiles = data.files || [];
    document.getElementById('st-mods').textContent = `${allFiles.length} files`;
    renderModules();
  } catch {
    document.getElementById('st-mods').textContent = 'Drive only';
  }
}

document.querySelectorAll('button[data-task]').forEach((btn) => {
  btn.addEventListener('click', async () => {
    const task = btn.dataset.task;
    pyOut.textContent = `$ python3 (${task}) …`;
    try {
      const res = await fetch('/api/run-python', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ task }),
      });
      const data = await res.json();
      pyOut.textContent = `[exit ${data.exitCode} · ${data.durationMs}ms]
${(data.stdout || '') + (data.stderr || '')}`.trim();
    } catch (err) {
      pyOut.textContent = `Bridge error: ${err.message}`;
    }
  });
});

document.getElementById('drive-refresh').addEventListener('click', () => pullDrive(activeFolderId));
driveDisconnect.addEventListener('click', async () => {
  await fetch('/auth/logout', { method: 'POST' });
  loadHealth();
});
document.querySelectorAll('button.link-btn').forEach((btn) => {
  btn.addEventListener('click', () => pullDrive(btn.dataset.folder));
});
modFilter.addEventListener('input', (e) => renderModules(e.target.value));

loadHealth();
loadLocalModules();
