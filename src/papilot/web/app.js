// Simple chat client for the PersonalAgentPilot API. No libraries, no build step.
//
// login   -> POST /auth/token (OAuth2 password flow) -> access token (15 min) +
//            refresh token (60 min), kept in sessionStorage (gone when the tab closes)
// request -> "Authorization: Bearer <access token>"; shortly before the access token
//            expires, POST /auth/refresh swaps the pair for a new one (the old pair is
//            invalid from that moment)
// logout  -> POST /auth/logout invalidates both tokens on the server, then they are forgotten
//
// Everything from the server is written with textContent, never innerHTML, so text
// coming from documents or from the model can never run as code in this page.
"use strict";

const $ = (id) => document.getElementById(id);
const store = window.sessionStorage;
// The access token lives 15 minutes; it is renewed in its 14th minute (one minute early).
const REFRESH_EARLY_MS = 60 * 1000;
// "Active" = typed, clicked, scrolled or touched in the last 14 minutes.
const ACTIVE_WINDOW_MS = 14 * 60 * 1000;
let lastActivity = Date.now(); // last time the person typed, clicked, scrolled or touched
let busy = false;
let refreshing = null; // one refresh at a time: a refresh token works exactly once

// ---------------------------------------------------------------- session
function saveSession(body) {
  store.setItem("access", body.access_token);
  store.setItem("refresh", body.refresh_token);
  store.setItem("accessUntil", String(Date.now() + body.expires_in * 1000));
  store.setItem("user", body.username);
  store.setItem("role", body.role);
}

function clearSession() {
  for (const key of ["access", "refresh", "accessUntil", "user", "role", "model"]) {
    store.removeItem(key);
  }
}

async function refreshSession() {
  if (!refreshing) {
    refreshing = (async () => {
      const response = await fetch("/auth/refresh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: store.getItem("refresh") || "" }),
      });
      if (!response.ok) return false;
      saveSession(await response.json());
      return true;
    })().catch(() => false).finally(() => { refreshing = null; });
  }
  return refreshing;
}

// fetch() with the access token; refreshes it first when it is about to expire, and
// once more if the server says 401. Returns null when the session is over.
async function api(path, options = {}) {
  if (!store.getItem("access")) return null;
  const until = Number(store.getItem("accessUntil") || 0);
  if (Date.now() > until - REFRESH_EARLY_MS && !(await refreshSession())) {
    signOut("Your session has expired. Please sign in again.");
    return null;
  }
  const send = () => fetch(path, {
    ...options,
    headers: { ...(options.headers || {}), Authorization: `Bearer ${store.getItem("access")}` },
  });
  let response = await send();
  if (response.status === 401) {
    if (!(await refreshSession())) {
      signOut("Your session has expired. Please sign in again.");
      return null;
    }
    response = await send();
  }
  return response;
}

async function detail(response) {
  const body = await response.json().catch(() => ({}));
  return typeof body.detail === "string" ? body.detail : `Error ${response.status}`;
}

// ---------------------------------------------------------------- tabs
// Chat | My files | Users: one page at a time, the chat stays as it was underneath.
const TABS = { chat: "chat-tab", files: "files-panel", users: "users-panel" };

function showTab(name) {
  for (const [tab, view] of Object.entries(TABS)) {
    $(view).hidden = tab !== name;
    $(`${tab}-button`).classList.toggle("active", tab === name);
  }
  if (name === "files") loadFiles();
  if (name === "users") { usersMessage("", false); loadUsers(); }
  if (name === "chat") $("question").focus();
}

for (const tab of Object.keys(TABS)) {
  $(`${tab}-button`).addEventListener("click", () => showTab(tab));
}

// ---------------------------------------------------------------- views
function show(view) {
  $("login-view").hidden = view !== "login";
  $("chat-view").hidden = view !== "chat";
  if (view === "login") $("username").focus();
  if (view === "chat") {
    const role = store.getItem("role") || "user";
    $("who").textContent = `${store.getItem("user") || ""} (${role})`;
    $("users-button").hidden = role !== "admin";
    loadModels();
    showTab("chat");
    $("question").focus();
  }
}

function signOut(message) {
  clearSession();
  $("messages").querySelectorAll(".msg").forEach((m) => m.remove());
  $("empty").hidden = false;
  showTab("chat");
  $("password").value = "";
  const error = $("login-error");
  error.textContent = message || "";
  error.hidden = !message;
  show("login");
}

// ---------------------------------------------------------------- login / logout
$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("login-button");
  const error = $("login-error");
  error.hidden = true;
  button.disabled = true;
  button.textContent = "Signing in…";
  try {
    const form = new URLSearchParams({
      grant_type: "password",
      username: $("username").value.trim(),
      password: $("password").value,
    });
    const response = await fetch("/auth/token", { method: "POST", body: form });
    if (!response.ok) throw new Error(await detail(response));
    saveSession(await response.json());
    $("password").value = "";
    show("chat");
  } catch (problem) {
    error.textContent = problem.message || "Could not reach the server.";
    error.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Sign in";
  }
});

$("logout-button").addEventListener("click", async () => {
  const access = store.getItem("access");
  if (access) {
    // tell the server, so the tokens are dead even if somebody copied them
    await fetch("/auth/logout", { method: "POST", headers: { Authorization: `Bearer ${access}` } })
      .catch(() => {});
  }
  signOut("");
});

// ---------------------------------------------------------------- chat
function addMessage(kind, text) {
  $("empty").hidden = true;
  const bubble = document.createElement("div");
  bubble.className = `msg ${kind}`;
  bubble.textContent = text;
  $("messages").append(bubble);
  bubble.scrollIntoView({ block: "end", behavior: "smooth" });
  return bubble;
}

const seconds = (since) => Math.max(0, Math.round((Date.now() - since) / 1000));

// "● ● ●  Thinking…  12 s" - the seconds keep counting until the answer starts.
function setWaiting(bubble, label, since) {
  clearInterval(bubble.ticker);
  bubble.textContent = "";
  const wrap = document.createElement("span");
  wrap.className = "waiting";
  const dots = document.createElement("span");
  dots.className = "dots";
  dots.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
  const text = document.createElement("span");
  text.textContent = label;
  const timer = document.createElement("span");
  timer.className = "timer";
  const tick = () => { timer.textContent = `${seconds(since)} s`; };
  tick();
  bubble.ticker = setInterval(tick, 1000);
  wrap.append(dots, text, timer);
  bubble.append(wrap);
}

// Where an answer came from, as a few quiet words in the line under it.
const ORIGIN = {
  "documents": "from the documents",
  "documents+model": "documents + model's own knowledge",
  "model": "model's own knowledge",
};

function setAnswer(bubble, text, since, verb = "answered", extras = []) {
  clearInterval(bubble.ticker);
  bubble.textContent = text;
  if (since) {
    const took = document.createElement("span");
    took.className = "took";
    took.textContent = [`${verb} in ${seconds(since)} s`, ...extras.filter(Boolean)].join(" · ");
    bubble.append(took);
  }
}

// The models the server offers (GET /models). One model: the box just shows its name.
async function loadModels() {
  const response = await api("/models");
  if (!response || !response.ok) return;
  const body = await response.json();
  const box = $("model");
  const chosen = store.getItem("model") || body.default;
  box.textContent = "";
  for (const name of body.models) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    option.selected = name === chosen;
    box.append(option);
  }
  box.disabled = body.models.length < 2;
}

$("model").addEventListener("change", (event) => store.setItem("model", event.target.value));

function setBusy(state) {
  busy = state;
  $("ask-button").disabled = state;
  $("question").disabled = state;
  $("attach-button").disabled = state;
  if (!state) $("question").focus();
}

// Read a text/event-stream response and call onEvent for every "data: {...}" line.
async function readEvents(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      for (const line of block.split("\n")) {
        if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)));
      }
    }
  }
}

// One request to /chat or /chat/resume, rendered into one answer bubble.
async function run(path, payload, bubble, since) {
  setBusy(true);
  setWaiting(bubble, "Thinking…", since);
  let answer = "";
  let finished = false;
  let paused = false;
  try {
    const response = await api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response) return; // signed out
    if (!response.ok) throw new Error(await detail(response));
    await readEvents(response, (event) => {
      if (event.type === "tool_call") {
        if (!answer) setWaiting(bubble, "Searching the documents…", since);
      } else if (event.type === "token") {
        if (!answer) clearInterval(bubble.ticker);
        answer += event.text; // the answer appears while it is being written
        bubble.textContent = answer;
        bubble.scrollIntoView({ block: "end" });
      } else if (event.type === "final") {
        // final text, citations expanded by the server; footer: time and which model answered
        setAnswer(bubble, event.answer, since, "answered", [event.model, ORIGIN[event.origin]]);
        finished = true;
      } else if (event.type === "confirm") {
        paused = true;
        askApproval(bubble, event, since);
      } else if (event.type === "error") {
        throw new Error(event.detail || "The assistant failed.");
      }
    });
    if (!finished && !paused) throw new Error("The answer was interrupted. Please ask again.");
  } catch (problem) {
    bubble.classList.add("failed");
    setAnswer(bubble, problem.message || "Could not reach the server.");
  } finally {
    if (!paused) setBusy(false);
    bubble.scrollIntoView({ block: "end" });
  }
}

// The assistant wants to read a file on the server: it never does so without a yes.
function askApproval(bubble, event, since) {
  setAnswer(bubble, event.reason || "The assistant asks for permission to continue.");
  const row = document.createElement("div");
  row.className = "approve";
  for (const [label, approved] of [["Allow", true], ["Deny", false]]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    if (!approved) button.className = "quiet";
    button.addEventListener("click", () => {
      run("/chat/resume", { thread_id: event.thread_id, approved }, bubble, since);
    });
    row.append(button);
  }
  bubble.append(row);
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const box = $("question");
  const question = box.value.trim();
  if (!question || busy) return;
  box.value = "";
  box.style.height = "auto";
  addMessage("user", question);
  const payload = { question, model: $("model").value || "" };
  run("/chat", payload, addMessage("bot", ""), Date.now());
});

// Enter sends, Shift+Enter makes a new line; the box grows with its content.
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("ask-form").requestSubmit();
  }
});
$("question").addEventListener("input", (event) => {
  event.target.style.height = "auto";
  event.target.style.height = `${event.target.scrollHeight}px`;
});

// ---------------------------------------------------------------- my files
function row(name, tag, buttonLabel, onClick) {
  const item = document.createElement("li");
  const label = document.createElement("span");
  label.className = "name";
  label.textContent = name;
  const note = document.createElement("span");
  note.className = "tag";
  note.textContent = tag;
  item.append(label, note);
  if (buttonLabel) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "quiet";
    button.textContent = buttonLabel;
    button.addEventListener("click", onClick);
    item.append(button);
  }
  return item;
}

const kilobytes = (bytes) => `${Math.max(1, Math.round(bytes / 1024))} KB`;

async function loadFiles() {
  const response = await api("/files");
  if (!response || !response.ok) return;
  const files = await response.json();
  const list = $("files-list");
  list.textContent = "";
  $("files-empty").hidden = files.length > 0;
  for (const file of files) {
    const tag = `${kilobytes(file.size)} · ${file.searchable ? "searchable" : "stored only"}`;
    list.append(row(file.name, tag, "Delete", async () => {
      const done = await api(`/files/${encodeURIComponent(file.name)}`, { method: "DELETE" });
      if (done) filesMessage(done.ok ? `Deleted ${file.name}.` : await detail(done), !done.ok);
      loadFiles();
    }));
  }
}

$("attach-button").addEventListener("click", () => $("file-input").click());
$("add-files-button").addEventListener("click", () => $("file-input").click());

function filesMessage(text, failed) {
  const line = $("files-message");
  line.textContent = text;
  line.className = failed ? "small error" : "small muted";
}

$("file-input").addEventListener("change", async (event) => {
  const chosen = [...event.target.files];
  event.target.value = "";
  if (!chosen.length || busy) return;
  const since = Date.now();
  const note = addMessage("note", "");
  setWaiting(note, `Adding ${chosen.length} file(s) to My files…`, since);
  filesMessage(`Adding ${chosen.length} file(s)…`, false);
  setBusy(true);
  try {
    const form = new FormData();
    for (const file of chosen) form.append("files", file);
    const response = await api("/files", { method: "POST", body: form });
    if (!response) return;
    if (!response.ok) throw new Error(await detail(response));
    const done = await response.json();
    const parts = [];
    if (done.indexed.length) parts.push(`Added and indexed: ${done.indexed.join(", ")} - you can ask about them now.`);
    if (done.no_text && done.no_text.length) parts.push(`Stored, but no readable text was found in: ${done.no_text.join(", ")} (a scanned PDF, for example, is only images).`);
    if (done.stored_only.length) parts.push(`Stored (images are not searchable): ${done.stored_only.join(", ")}.`);
    setAnswer(note, parts.join(" "), since, "done");
    filesMessage(parts.join(" "), false);
    if (!$("files-panel").hidden) loadFiles();
  } catch (problem) {
    note.classList.add("failed");
    setAnswer(note, problem.message || "Upload failed.");
    filesMessage(problem.message || "Upload failed.", true);
  } finally {
    setBusy(false);
  }
});

// ---------------------------------------------------------------- users (admin)
function usersMessage(text, failed) {
  const line = $("users-message");
  line.textContent = text;
  line.className = failed ? "small error" : "small muted";
}

async function changeUser(username, change) {
  const response = await api(`/users/${encodeURIComponent(username)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(change),
  });
  if (!response) return;
  usersMessage(response.ok ? `Updated ${username}.` : await detail(response), !response.ok);
  loadUsers();
}

async function loadUsers() {
  const response = await api("/users");
  if (!response) return;
  if (!response.ok) { usersMessage(await detail(response), true); return; }
  const list = $("users-list");
  list.textContent = "";
  for (const user of await response.json()) {
    const tag = `${user.role}${user.disabled ? " · disabled" : ""}`;
    const item = row(user.username, tag, user.disabled ? "Enable" : "Disable",
      () => changeUser(user.username, { disabled: !user.disabled }));
    const role = document.createElement("button");
    role.type = "button";
    role.className = "quiet";
    role.textContent = user.role === "admin" ? "Make user" : "Make admin";
    role.addEventListener("click", () =>
      changeUser(user.username, { role: user.role === "admin" ? "user" : "admin" }));
    item.append(role);

    // Set a new password: the button turns into a small field, Enter (or Save) sends it.
    const reset = document.createElement("button");
    reset.type = "button";
    reset.className = "quiet";
    reset.textContent = "Set password";
    reset.addEventListener("click", () => {
      const field = document.createElement("input");
      field.type = "password";
      field.placeholder = "new password (min 8)";
      field.minLength = 8;
      field.autocomplete = "new-password";
      field.setAttribute("aria-label", `New password for ${user.username}`);
      const save = document.createElement("button");
      save.type = "button";
      save.textContent = "Save";
      const send = () => {
        if (field.value.length < 8) {
          usersMessage("The password needs at least 8 characters.", true);
          return;
        }
        changeUser(user.username, { password: field.value });
      };
      save.addEventListener("click", send);
      field.addEventListener("keydown", (event) => { if (event.key === "Enter") send(); });
      reset.replaceWith(field, save);
      field.focus();
    });
    item.append(reset);
    list.append(item);
  }
}

$("user-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const username = $("new-username").value.trim();
  const response = await api("/users", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password: $("new-password").value, role: $("new-role").value }),
  });
  if (!response) return;
  if (response.ok) {
    $("user-form").reset();
    usersMessage(`Created ${username}.`, false);
    loadUsers();
  } else {
    usersMessage(await detail(response), true);
  }
});

// ---------------------------------------------------------------- keep an active session alive
// Requests already refresh the tokens when needed (see api()). This covers the person who is
// using the page without sending anything - reading a long answer, typing a long question:
// while they are active, the tokens are renewed in the background so the session never runs
// out under them: in the token's 14th minute, if they did anything in the last 14 minutes,
// it is renewed. Someone who walks away is not kept signed in: after the refresh token's
// 60 minutes the next request finds it expired and the page returns to the sign-in screen.
for (const kind of ["keydown", "pointerdown", "wheel", "touchstart"]) {
  document.addEventListener(kind, () => { lastActivity = Date.now(); }, { passive: true });
}

async function keepAlive() {
  if (!store.getItem("access") || document.visibilityState !== "visible") return;
  // Not active in the last 14 minutes -> no background renewal; the next request still
  // renews the tokens, as long as it comes within the refresh token's 60 minutes.
  if (Date.now() - lastActivity > ACTIVE_WINDOW_MS) return;
  const until = Number(store.getItem("accessUntil") || 0);
  if (Date.now() > until - REFRESH_EARLY_MS && !(await refreshSession())) {
    signOut("Your session has expired. Please sign in again.");
  }
}

setInterval(keepAlive, 30 * 1000);

// Coming back to the tab after a while: check right away instead of at the next request.
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && store.getItem("access")) {
    lastActivity = Date.now();
    api("/auth/me"); // refreshes the tokens if needed; signs out only if that is impossible
  }
});

show(store.getItem("access") ? "chat" : "login");
