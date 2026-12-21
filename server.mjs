import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, 'public');
const RUNNER_DIR = path.join(__dirname, 'runner');
const PORT = Number(process.env.PORT || 8080);

// Server-side-only auth state (never serialized to the browser).
const oauthState = {
  accessToken: process.env.GOOGLE_DRIVE_ACCESS_TOKEN || '',
  refreshToken: process.env.GOOGLE_REFRESH_TOKEN || '',
  expiresAt: process.env.GOOGLE_DRIVE_ACCESS_TOKEN ? Date.now() + 3600_000 : 0,
  pendingCsrf: new Set(),
};

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
};

const ALLOWED_PYTHON_TASKS = {
  version: ['-c', 'import sys; sys.path.insert(0, "runner"); import jirafales; print(getattr(jirafales, "__version__", "0.1.0"))'],
  cli_help: ['-m', 'jirafales.cli', '--help'],
  eval_smoke: [path.join('runner', 'jirafales', 'local_eval.py'), '--help'],
};

function sendJson(res, status, payload) {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(JSON.stringify(payload, null, 2));
}

function redirect(res, location) {
  res.writeHead(302, { Location: location, 'Cache-Control': 'no-store' });
  res.end();
}

function getRedirectUri(req) {
  if (process.env.GOOGLE_REDIRECT_URI) return process.env.GOOGLE_REDIRECT_URI;
  const proto = req.headers['x-forwarded-proto'] || 'http';
  const host = req.headers['x-forwarded-host'] || req.headers.host || `localhost:${PORT}`;
  return `${proto}://${host}/auth/callback`;
}

function oauthConfigured() {
  return Boolean(process.env.GOOGLE_CLIENT_ID && process.env.GOOGLE_CLIENT_SECRET);
}

function getAuthMode() {
  if (process.env.GOOGLE_DRIVE_ACCESS_TOKEN) return 'env_token';
  if (oauthState.refreshToken && oauthConfigured()) return 'refresh_token';
  if (oauthState.accessToken && Date.now() < oauthState.expiresAt) return 'oauth_session';
  return 'unconfigured';
}

async function getValidDriveToken() {
  if (process.env.GOOGLE_DRIVE_ACCESS_TOKEN) return process.env.GOOGLE_DRIVE_ACCESS_TOKEN;
  if (oauthState.accessToken && Date.now() < oauthState.expiresAt - 60_000) {
    return oauthState.accessToken;
  }
  if (oauthState.refreshToken && oauthConfigured()) {
    const body = new URLSearchParams({
      client_id: process.env.GOOGLE_CLIENT_ID,
      client_secret: process.env.GOOGLE_CLIENT_SECRET,
      refresh_token: oauthState.refreshToken,
      grant_type: 'refresh_token',
    });
    const resp = await fetch('https://oauth2.googleapis.com/token', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body,
    });
    const data = await resp.json();
    if (resp.ok && data.access_token) {
      oauthState.accessToken = data.access_token;
      oauthState.expiresAt = Date.now() + Number(data.expires_in || 3600) * 1000;
      return oauthState.accessToken;
    }
  }
  return '';
}

function runPython(args, timeoutMs = 10000) {
  return new Promise((resolve) => {
    const start = Date.now();
    let stdout = '';
    let stderr = '';
    const child = spawn('python3', args, {
      cwd: __dirname,
      env: { ...process.env, PYTHONPATH: RUNNER_DIR },
    });
    const timer = setTimeout(() => { child.kill('SIGTERM'); }, timeoutMs);
    child.stdout.on('data', (d) => { stdout += d.toString(); });
    child.stderr.on('data', (d) => { stderr += d.toString(); });
    child.on('error', (err) => {
      clearTimeout(timer);
      resolve({ ok: false, exitCode: -1, durationMs: Date.now() - start, stdout: '', stderr: err.message });
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      resolve({ ok: code === 0, exitCode: code, durationMs: Date.now() - start, stdout, stderr });
    });
  });
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let raw = '';
    req.on('data', (c) => {
      raw += c.toString();
      if (raw.length > 1_000_000) reject(new Error('Body too large'));
    });
    req.on('end', () => {
      try { resolve(raw ? JSON.parse(raw) : {}); }
      catch (e) { reject(e); }
    });
    req.on('error', reject);
  });
}

async function handleAuth(req, res, url) {
  if (url.pathname === '/auth/google' && req.method === 'GET') {
    if (!oauthConfigured()) {
      return sendJson(res, 503, {
        error: 'OAuth not configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in server secrets.',
      });
    }
    const state = crypto.randomBytes(16).toString('hex');
    oauthState.pendingCsrf.add(state);
    const params = new URLSearchParams({
      client_id: process.env.GOOGLE_CLIENT_ID,
      redirect_uri: getRedirectUri(req),
      response_type: 'code',
      scope: 'https://www.googleapis.com/auth/drive',
      access_type: 'offline',
      prompt: 'consent',
      state,
    });
    return redirect(res, `https://accounts.google.com/o/oauth2/v2/auth?${params.toString()}`);
  }

  if (url.pathname === '/auth/callback' && req.method === 'GET') {
    const code = url.searchParams.get('code');
    const state = url.searchParams.get('state');
    if (!code || !state || !oauthState.pendingCsrf.has(state)) {
      return redirect(res, '/?drive=auth_failed');
    }
    oauthState.pendingCsrf.delete(state);
    const body = new URLSearchParams({
      code,
      client_id: process.env.GOOGLE_CLIENT_ID,
      client_secret: process.env.GOOGLE_CLIENT_SECRET,
      redirect_uri: getRedirectUri(req),
      grant_type: 'authorization_code',
    });
    try {
      const resp = await fetch('https://oauth2.googleapis.com/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body,
      });
      const data = await resp.json();
      if (!resp.ok || !data.access_token) return redirect(res, '/?drive=token_error');
      oauthState.accessToken = data.access_token;
      oauthState.expiresAt = Date.now() + Number(data.expires_in || 3600) * 1000;
      if (data.refresh_token) {
        oauthState.refreshToken = data.refresh_token;
        console.log('[Jirafales OAuth] Connected. Set GOOGLE_REFRESH_TOKEN in server secrets to persist across restarts.');
      }
      return redirect(res, '/?drive=connected');
    } catch {
      return redirect(res, '/?drive=network_error');
    }
  }

  if (url.pathname === '/auth/logout' && req.method === 'POST') {
    oauthState.accessToken = '';
    oauthState.refreshToken = '';
    oauthState.expiresAt = 0;
    return sendJson(res, 200, { ok: true, drive_connected: false });
  }

  return sendJson(res, 404, { error: 'Not found' });
}

async function handleApi(req, res, url) {
  if (url.pathname === '/api/health' && req.method === 'GET') {
    const py = await runPython(['--version'], 4000);
    const ver = await runPython(ALLOWED_PYTHON_TASKS.version, 4000);
    const authMode = getAuthMode();
    return sendJson(res, 200, {
      service: 'jirafales-diagnostic-app',
      node: process.version,
      python_available: py.ok,
      python_version: (py.stdout || py.stderr).trim() || 'unavailable',
      jirafales_version: ver.ok ? ver.stdout.trim() : '0.1.0',
      runtime: process.env.JIRAFALES_RUNTIME || 'ai_studio_node_bridge',
      stateless: true,
      drive_connected: authMode !== 'unconfigured',
      auth_mode: authMode,
      oauth_configured: oauthConfigured(),
      timestamp: new Date().toISOString(),
    });
  }

  if (url.pathname === '/api/run-python' && req.method === 'POST') {
    let body = {};
    try { body = await readJsonBody(req); } catch { return sendJson(res, 400, { error: 'Invalid JSON' }); }
    const task = body.task || 'cli_help';
    const args = ALLOWED_PYTHON_TASKS[task];
    if (!args) {
      return sendJson(res, 400, { error: 'Unknown task', allowed: Object.keys(ALLOWED_PYTHON_TASKS) });
    }
    const result = await runPython(args);
    return sendJson(res, 200, { task, ...result });
  }

  if (url.pathname === '/api/drive/list' && req.method === 'POST') {
    let body = {};
    try { body = await readJsonBody(req); } catch { return sendJson(res, 400, { error: 'Invalid JSON' }); }
    const token = await getValidDriveToken();
    if (!token) {
      return sendJson(res, 401, {
        error: 'Drive not connected on server. Configure OAuth secrets and click Connect Google Drive.',
      });
    }
    const folderId = String(body.folderId || '').trim();
    const q = folderId
      ? `'${folderId.replace(/'/g, '')}' in parents and trashed = false`
      : `(name = 'chamuyo' or name = 'chamuyazos' or name = 'Jirafales') and trashed = false`;
    const apiUrl = `https://www.googleapis.com/drive/v3/files?q=${encodeURIComponent(q)}&fields=files(id,name,mimeType,modifiedTime,size,webViewLink)&pageSize=50`;
    try {
      const resp = await fetch(apiUrl, { headers: { Authorization: `Bearer ${token}` } });
      const data = await resp.json();
      if (!resp.ok) return sendJson(res, resp.status, { error: data.error?.message || 'Drive API error' });
      return sendJson(res, 200, { files: data.files || [] });
    } catch (err) {
      return sendJson(res, 502, { error: err.message });
    }
  }

  if (url.pathname === '/api/drive/write' && req.method === 'POST') {
    let body = {};
    try { body = await readJsonBody(req); } catch { return sendJson(res, 400, { error: 'Invalid JSON' }); }
    const token = await getValidDriveToken();
    if (!token) {
      return sendJson(res, 401, {
        error: 'Drive not connected on server. Configure OAuth secrets and click Connect Google Drive.',
      });
    }
    const name = String(body.name || '').trim();
    const parentId = String(body.parentId || '').trim();
    const content = typeof body.content === 'string' ? body.content : JSON.stringify(body.content ?? {}, null, 2);
    const mimeType = String(body.mimeType || (name.endsWith('.json') ? 'application/json' : 'text/plain'));
    if (!name || !parentId) {
      return sendJson(res, 400, { error: 'Both name and parentId are required.' });
    }
    const boundary = 'jirafales_' + crypto.randomBytes(8).toString('hex');
    const metadata = JSON.stringify({ name, parents: [parentId] });
    const multipart =
      `--${boundary}\r\n` +
      `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
      `${metadata}\r\n` +
      `--${boundary}\r\n` +
      `Content-Type: ${mimeType}; charset=UTF-8\r\n\r\n` +
      `${content}\r\n` +
      `--${boundary}--`;
    try {
      const resp = await fetch('https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,mimeType,webViewLink', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
          'Content-Type': `multipart/related; boundary=${boundary}`,
        },
        body: multipart,
      });
      const data = await resp.json();
      if (!resp.ok) return sendJson(res, resp.status, { error: data.error?.message || 'Drive upload error' });
      return sendJson(res, 200, { ok: true, file: data });
    } catch (err) {
      return sendJson(res, 502, { error: err.message });
    }
  }

  if (url.pathname === '/api/local-files' && req.method === 'GET') {
    const pkgDir = path.join(RUNNER_DIR, 'jirafales');
    let files = [];
    try {
      files = fs.readdirSync(pkgDir).filter((f) => !f.startsWith('__pycache__')).sort();
    } catch { /* ignore */ }
    return sendJson(res, 200, { count: files.length, files });
  }

  return sendJson(res, 404, { error: 'Not found' });
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
  if (url.pathname.startsWith('/auth/')) return handleAuth(req, res, url);
  if (url.pathname.startsWith('/api/')) return handleApi(req, res, url);
  const safePath = url.pathname === '/' ? '/index.html' : path.normalize(url.pathname).replace(/^(\.\.(\/|\\|$))+/, '');
  const fullPath = path.join(PUBLIC_DIR, safePath);
  if (!fullPath.startsWith(PUBLIC_DIR) || !fs.existsSync(fullPath)) {
    res.writeHead(404, { 'Content-Type': 'text/plain' });
    return res.end('Not found');
  }
  const ext = path.extname(fullPath);
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(fullPath).pipe(res);
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Jirafales diagnostic app listening on http://localhost:${PORT}`);
});
