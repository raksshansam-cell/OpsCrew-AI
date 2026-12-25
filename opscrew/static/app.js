const state = {
  catalog: { groq: [], gemini: [] },
  defaults: { groq: "", gemini: "" },
  threadId: null,
  activeTaskId: null,
  pollTimer: null,
};

const els = {
  healthBadge: document.getElementById("health-badge"),
  verifyBtn: document.getElementById("verify-models-btn"),
  providerSelect: document.getElementById("provider-select"),
  modelSelect: document.getElementById("model-select"),
  fallbackToggle: document.getElementById("fallback-toggle"),
  providerStatus: document.getElementById("provider-status-line"),
  taskForm: document.getElementById("task-form"),
  queryInput: document.getElementById("query-input"),
  submitBtn: document.getElementById("submit-btn"),
  newThreadBtn: document.getElementById("new-thread-btn"),
  threadIndicator: document.getElementById("thread-indicator"),
  conversationList: document.getElementById("conversation-list"),
  emailList: document.getElementById("email-list"),
  statusBadge: document.getElementById("task-status-badge"),
  activeModelBadge: document.getElementById("active-model-badge"),
  progressBar: document.getElementById("progress-bar"),
  progressText: document.getElementById("progress-text"),
  iterationText: document.getElementById("iteration-text"),
  agentGrid: document.getElementById("agent-grid"),
  errorBanner: document.getElementById("error-banner"),
  finalResponse: document.getElementById("final-response"),
  structuredOutputs: document.getElementById("structured-outputs"),
  activityFeed: document.getElementById("activity-feed"),
  eventCount: document.getElementById("event-count"),
};

async function fetchJSON(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json();
}

function populateModels() {
  const provider = els.providerSelect.value;
  const models = state.catalog[provider] || [];
  els.modelSelect.innerHTML = "";
  models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    if (m === state.defaults[provider]) opt.selected = true;
    els.modelSelect.appendChild(opt);
  });
}

async function loadInitialData() {
  try {
    const [health, modelsData, emailsData] = await Promise.all([
      fetchJSON("/api/health"),
      fetchJSON("/api/models"),
      fetchJSON("/api/emails"),
    ]);

    els.healthBadge.textContent = health.status === "ok" ? "System Healthy" : "Degraded";
    els.healthBadge.className = `pill ${health.status === "ok" ? "pill-ok" : "pill-warn"}`;

    state.catalog = modelsData.catalog;
    state.defaults = modelsData.defaults;
    populateModels();

    const gOk = modelsData.configured.groq ? "Groq key set" : "Groq key missing/placeholder";
    const mOk = modelsData.configured.gemini ? "Gemini key set" : "Gemini key missing/placeholder";
    els.providerStatus.textContent = `${gOk} · ${mOk}`;

    renderEmails(emailsData.emails || []);
    await loadConversations();
  } catch (err) {
    els.healthBadge.textContent = "Backend Unreachable";
    els.healthBadge.className = "pill pill-err";
    console.error(err);
  }
}

function renderEmails(emails) {
  els.emailList.innerHTML = emails
    .map(
      (e) => `
      <div class="email-item" title="${escapeHtml(e.body)}">
        <div class="email-subject">${escapeHtml(e.subject)}</div>
        <div class="email-meta">${escapeHtml(e.email_id)} · ${escapeHtml(e.sender)}</div>
      </div>`
    )
    .join("");
}

async function loadConversations() {
  const data = await fetchJSON("/api/conversations");
  const list = data.conversations || [];
  if (!list.length) {
    els.conversationList.innerHTML = '<p class="empty-hint">No sessions yet.</p>';
    return;
  }
  els.conversationList.innerHTML = list
    .map(
      (c) => `
      <div class="conv-item ${c.thread_id === state.threadId ? "active" : ""}" data-thread="${c.thread_id}">
        <div class="conv-title">${escapeHtml(c.title)}</div>
        <div class="conv-meta">${c.task_count} task(s) · ${new Date(c.updated_at).toLocaleTimeString()}</div>
      </div>`
    )
    .join("");

  els.conversationList.querySelectorAll(".conv-item").forEach((node) => {
    node.addEventListener("click", () => selectConversation(node.dataset.thread));
  });
}

async function selectConversation(threadId) {
  state.threadId = threadId;
  els.threadIndicator.textContent = threadId;
  const detail = await fetchJSON(`/api/conversations/${threadId}`);
  const tasks = detail.tasks || [];
  if (tasks.length) {
    const latest = tasks[tasks.length - 1];
    state.activeTaskId = latest.task_id;
    renderTask(latest);
    const act = await fetchJSON(`/api/tasks/${latest.task_id}/activity`);
    renderActivity(act.events || []);
  }
  await loadConversations();
}

function renderTask(task) {
  const badgeMap = {
    queued: "pill-muted",
    running: "pill-warn",
    completed: "pill-ok",
    failed: "pill-err",
  };
  els.statusBadge.textContent = task.status;
  els.statusBadge.className = `pill ${badgeMap[task.status] || "pill-muted"}`;

  const modelText = task.active_model
    ? `${task.active_provider}:${task.active_model}${task.fallback_used ? " (fallback)" : ""}`
    : `${task.selected_provider}:${task.selected_model}`;
  els.activeModelBadge.textContent = modelText;

  els.progressBar.style.width = `${task.progress || 0}%`;
  els.progressText.textContent = task.current_agent
    ? `Active node: ${task.current_agent}`
    : `Status: ${task.status}`;
  els.iterationText.textContent = `Iteration ${task.iteration || 0} / ${task.max_iterations || 8}`;

  const completedAgents = new Set(Object.keys(task.agent_outputs || {}));
  els.agentGrid.querySelectorAll(".agent-node").forEach((node) => {
    const name = node.dataset.agent;
    node.classList.remove("active", "completed");
    if (task.current_agent === name && task.status === "running") {
      node.classList.add("active");
    } else if (completedAgents.has(name) || (name === "supervisor" && task.status === "completed")) {
      node.classList.add("completed");
    }
  });

  if (task.error) {
    els.errorBanner.textContent = task.error;
    els.errorBanner.classList.remove("hidden");
  } else {
    els.errorBanner.classList.add("hidden");
  }

  if (task.final_response) {
    els.finalResponse.innerHTML = renderMarkdownSafe(task.final_response);
    els.finalResponse.classList.remove("empty-hint");
  } else if (task.status === "running" || task.status === "queued") {
    els.finalResponse.textContent = "Agents are collaborating...";
    els.finalResponse.classList.add("empty-hint");
  }

  const outputs = task.agent_outputs || {};
  els.structuredOutputs.innerHTML = Object.entries(outputs)
    .map(
      ([agent, data]) => `
      <details class="agent-output">
        <summary>${escapeHtml(agent)} structured output</summary>
        <pre>${escapeHtml(JSON.stringify(data, null, 2))}</pre>
      </details>`
    )
    .join("");
}

function renderActivity(events) {
  els.eventCount.textContent = `${events.length} events`;
  if (!events.length) {
    els.activityFeed.innerHTML = '<p class="empty-hint">No execution events yet.</p>';
    return;
  }
  els.activityFeed.innerHTML = events
    .map((ev) => {
      const cls =
        ev.event_type.includes("error")
          ? "event-error"
          : ev.event_type.includes("fallback")
          ? "event-fallback"
          : "";
      return `
      <div class="event-item ${cls}">
        <div class="event-head">
          <span>${escapeHtml(ev.agent_name)} · ${escapeHtml(ev.event_type)}</span>
          <span class="muted-text">${new Date(ev.created_at).toLocaleTimeString()}</span>
        </div>
        <div>${escapeHtml(ev.summary)}</div>
      </div>`;
    })
    .join("");
}

async function pollTask(taskId) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  const tick = async () => {
    try {
      const [task, act] = await Promise.all([
        fetchJSON(`/api/tasks/${taskId}`),
        fetchJSON(`/api/tasks/${taskId}/activity`),
      ]);
      renderTask(task);
      renderActivity(act.events || []);
      if (task.status === "completed" || task.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        els.submitBtn.disabled = false;
        await loadConversations();
      }
    } catch (err) {
      console.error(err);
    }
  };
  await tick();
  state.pollTimer = setInterval(tick, 900);
}

els.providerSelect.addEventListener("change", populateModels);

els.newThreadBtn.addEventListener("click", () => {
  state.threadId = null;
  state.activeTaskId = null;
  els.threadIndicator.textContent = "New Conversation";
  els.finalResponse.textContent = "Submit a task to start a new conversation.";
  els.finalResponse.classList.add("empty-hint");
  els.structuredOutputs.innerHTML = "";
  els.activityFeed.innerHTML = '<p class="empty-hint">No execution events yet.</p>';
  loadConversations();
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    els.queryInput.value = chip.dataset.prompt;
  });
});

els.verifyBtn.addEventListener("click", async () => {
  els.verifyBtn.disabled = true;
  els.verifyBtn.textContent = "Verifying...";
  try {
    const data = await fetchJSON("/api/models?verify=true");
    const summary = (data.availability || [])
      .map((a) => `${a.provider} (${a.model}): ${a.status}`)
      .join(" | ");
    els.providerStatus.textContent = summary;
  } catch (err) {
    els.providerStatus.textContent = `Verification failed: ${err.message}`;
  } finally {
    els.verifyBtn.disabled = false;
    els.verifyBtn.textContent = "Verify Providers";
  }
});

els.taskForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = els.queryInput.value.trim();
  if (!query) return;

  els.submitBtn.disabled = true;
  try {
    const task = await fetchJSON("/api/tasks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        thread_id: state.threadId,
        provider: els.providerSelect.value,
        model: els.modelSelect.value,
        allow_fallback: els.fallbackToggle.checked,
      }),
    });
    state.threadId = task.thread_id;
    state.activeTaskId = task.task_id;
    els.threadIndicator.textContent = task.thread_id;
    await pollTask(task.task_id);
  } catch (err) {
    els.errorBanner.textContent = err.message;
    els.errorBanner.classList.remove("hidden");
    els.submitBtn.disabled = false;
  }
});

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function sanitizeUrl(url) {
  const trimmed = String(url ?? "").trim();
  if (/^https?:\/\/[^\s"'<>]+$/i.test(trimmed) || /^\/[^\s"'<>]*$/.test(trimmed)) {
    return trimmed;
  }
  return null;
}

function formatInlineMarkdown(raw) {
  const codeTokens = [];
  const withPlaceholders = String(raw ?? "").replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codeTokens.length;
    codeTokens.push(`<code>${escapeHtml(code)}</code>`);
    return `\u0000ICODE_${idx}\u0000`;
  });

  let safe = escapeHtml(withPlaceholders);

  safe = safe.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
    const cleanUrl = sanitizeUrl(url);
    if (!cleanUrl) return `${label} (${url})`;
    return `<a href="${escapeHtml(cleanUrl)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  safe = safe.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  safe = safe.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
  safe = safe.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  safe = safe.replace(/(^|[\s(])_([^_\n]+)_([\s).,!?:;]|$)/g, "$1<em>$2</em>$3");

  return safe.replace(/\u0000ICODE_(\d+)\u0000/g, (_, idx) => codeTokens[Number(idx)] || "");
}

function parseTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function isTableSeparator(line) {
  return /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line) ||
    /^\s*\|\s*:?-{3,}:?\s*\|\s*$/.test(line);
}

function renderMarkdownSafe(markdown) {
  const normalized = String(markdown ?? "").replace(/\r\n?/g, "\n");
  const codeBlocks = [];

  const withoutCode = normalized.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const langAttr = lang ? ` class="language-${escapeHtml(lang)}"` : "";
    codeBlocks.push(`<pre><code${langAttr}>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`);
    return `\n\u0000CODEBLOCK_${idx}\u0000\n`;
  });

  const lines = withoutCode.split("\n");
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) {
      i++;
      continue;
    }

    const cbMatch = line.trim().match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
    if (cbMatch) {
      html.push(codeBlocks[Number(cbMatch[1])] || "");
      i++;
      continue;
    }

    const headingMatch = line.match(/^(#{1,6})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      html.push(`<h${level}>${formatInlineMarkdown(headingMatch[2])}</h${level}>`);
      i++;
      continue;
    }

    if (/^(\*{3,}|-{3,}|_{3,})\s*$/.test(line.trim())) {
      html.push("<hr />");
      i++;
      continue;
    }

    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const headers = parseTableRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
        rows.push(parseTableRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${formatInlineMarkdown(h)}</th>`).join("")}</tr></thead>`;
      const tbody = rows.length
        ? `<tbody>${rows
            .map(
              (r) =>
                `<tr>${headers
                  .map((_, col) => `<td>${formatInlineMarkdown(r[col] ?? "")}</td>`)
                  .join("")}</tr>`
            )
            .join("")}</tbody>`
        : "";
      html.push(`<div class="table-wrap"><table>${thead}${tbody}</table></div>`);
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const quoteLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i++;
      }
      html.push(`<blockquote>${quoteLines.map(formatInlineMarkdown).join("<br />")}</blockquote>`);
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${formatInlineMarkdown(lines[i].replace(/^\s*[-*+]\s+/, ""))}</li>`);
        i++;
      }
      html.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${formatInlineMarkdown(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      html.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^(#{1,6})\s+/.test(lines[i]) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !/^\s*>\s?/.test(lines[i]) &&
      !/^(\*{3,}|-{3,}|_{3,})\s*$/.test(lines[i].trim()) &&
      !/^\u0000CODEBLOCK_\d+\u0000$/.test(lines[i].trim()) &&
      !(lines[i].includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      paraLines.push(formatInlineMarkdown(lines[i]));
      i++;
    }
    html.push(`<p>${paraLines.join("<br />")}</p>`);
  }

  return html.join("\n");
}

loadInitialData();
