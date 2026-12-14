/* ═══════════════════════════════════════════════════════════════
   Shared frontend utilities — toast, auth, modal
   ═══════════════════════════════════════════════════════════════ */

// ── Toast notification ────────────────────────────────────────────
function toast(msg, type) {
  type = type || 'error';
  const el = document.createElement('div');
  el.className = 'toast ' + type;
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => { el.style.opacity = '0'; el.style.transition = 'opacity 0.3s'; }, 2500);
  setTimeout(() => el.remove(), 2800);
}

// ── Logout ────────────────────────────────────────────────────────
async function logout() {
  if (!confirm('确定要退出当前账号吗？')) return;
  try {
    await fetch('/api/logout', { method: 'POST' });
    window.location.href = '/login';
  } catch (e) { toast('退出失败', 'error'); }
}

// ── Login ────────────────────────────────────────────────────────
async function doLogin() {
  const username = document.getElementById('login-user').value.trim();
  const password = document.getElementById('login-pass').value;
  const msgEl = document.getElementById('login-msg');

  if (!username) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '请输入用户名'; return; }
  if (!password) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '请输入密码'; return; }

  try {
    const resp = await fetch('/api/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    const data = await resp.json();
    if (data.error) { msgEl.style.color = 'var(--red)'; msgEl.textContent = data.error; return; }
    window.location.href = '/';
  } catch (e) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '网络错误，请重试'; }
}

// ── Register ─────────────────────────────────────────────────────
async function doRegister() {
  const username = document.getElementById('reg-user').value.trim();
  const password = document.getElementById('reg-pass').value;
  const confirm = document.getElementById('reg-confirm').value;
  const msgEl = document.getElementById('reg-msg');

  if (!username) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '请输入用户名'; return; }
  if (username.length < 2 || username.length > 20) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '用户名长度应为2-20个字符'; return; }
  if (!password) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '请输入密码'; return; }
  if (password.length < 6) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '密码长度至少为6位'; return; }
  if (password !== confirm) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '两次输入的密码不一致'; return; }

  try {
    const resp = await fetch('/api/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password, confirm }),
    });
    const data = await resp.json();
    if (data.error) { msgEl.style.color = 'var(--red)'; msgEl.textContent = data.error; return; }
    msgEl.style.color = 'var(--green)';
    msgEl.textContent = '✅ 注册成功！即将跳转登录…';
    setTimeout(() => { document.getElementById('login-user').value = username; showLogin(new Event('click')); }, 1200);
  } catch (e) { msgEl.style.color = 'var(--red)'; msgEl.textContent = '网络错误，请重试'; }
}
