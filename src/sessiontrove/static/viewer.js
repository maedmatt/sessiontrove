"use strict";

/* All transcript content is rendered with textContent, never innerHTML. */

const AUTHOR_FILTER_KEY = "sessiontrove.authorFilter";
const AUTHOR_CHOICES = [
  ["all", "All"],
  ["user", "User"],
  ["agents", "Agents"],
  ["system", "System"],
];

function loadAuthorFilter() {
  try {
    const saved = localStorage.getItem(AUTHOR_FILTER_KEY);
    if (AUTHOR_CHOICES.some(([value]) => value === saved)) return saved;
  } catch {
    /* Storage may be unavailable in restricted contexts. */
  }
  return "all";
}

function saveAuthorFilter(value) {
  try {
    localStorage.setItem(AUTHOR_FILTER_KEY, value);
  } catch {
    /* Ignore storage errors. */
  }
}

const state = {
  sessions: [],
  filter: "",
  authorFilter: loadAuthorFilter(),
  agentFilter: "",
  machineFilter: "",
  session: null,
  activeLeaf: null,
  expanded: false,
};

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

async function fetchJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} returned ${response.status}`);
  return response.json();
}

function fmtDate(value) {
  if (!value) return "";
  const date = new Date(value);
  return isNaN(date) ? String(value) : date.toLocaleString();
}

function fmtAge(value) {
  const date = new Date(value);
  if (isNaN(date)) return "";
  const seconds = Math.max(0, (Date.now() - date.getTime()) / 1000);
  const steps = [
    [60, "now"],
    [3600, (s) => `${Math.floor(s / 60)}m`],
    [86400, (s) => `${Math.floor(s / 3600)}h`],
    [604800, (s) => `${Math.floor(s / 86400)}d`],
    [2629800, (s) => `${Math.floor(s / 604800)}w`],
    [31557600, (s) => `${Math.floor(s / 2629800)}mo`],
    [Infinity, (s) => `${Math.floor(s / 31557600)}y`],
  ];
  for (const [limit, label] of steps) {
    if (seconds < limit) return typeof label === "string" ? label : label(seconds);
  }
  return "";
}

/* Session list */

function sessionTitle(summary) {
  if (summary.title) return summary.title;
  if (summary.preview) return summary.preview;
  const cwd = summary.cwd || summary.name || summary.id;
  return cwd.split("/").filter(Boolean).pop() || cwd;
}

function renderAuthorFilter() {
  const box = $("author-filter");
  box.replaceChildren();
  for (const [value, label] of AUTHOR_CHOICES) {
    const button = el("button", "author-chip", label);
    button.dataset.authorFilter = value;
    button.setAttribute("aria-pressed", String(state.authorFilter === value));
    if (state.authorFilter === value) button.classList.add("active");
    button.addEventListener("click", () => {
      if (state.authorFilter === value) return;
      state.authorFilter = value;
      saveAuthorFilter(value);
      renderAuthorFilter();
      renderSessionList();
      if (state.session) showConversation();
    });
    box.append(button);
  }
}

/* Dropdown of the values of one session field, with their counts. */
function renderMenu(menu, field, allLabel, selected, choose) {
  const counts = new Map();
  for (const session of state.sessions) {
    const value = session[field];
    if (value) counts.set(value, (counts.get(value) || 0) + 1);
  }
  menu.hidden = counts.size < 2;
  if (menu.hidden) return;
  const choices = [["", allLabel, state.sessions.length]];
  for (const value of [...counts.keys()].sort()) {
    choices.push([value, value, counts.get(value)]);
  }
  const button = el("button", "menu-button");
  button.setAttribute("aria-haspopup", "listbox");
  button.setAttribute("aria-expanded", "false");
  button.classList.toggle("active", selected !== "");
  const options = el("div", "menu-options");
  options.setAttribute("role", "listbox");
  options.setAttribute("aria-label", field);
  options.hidden = true;
  for (const [value, label, count] of choices) {
    const option = el("button", "menu-option");
    option.append(el("span", "menu-label", label), el("span", "menu-count", count));
    option.setAttribute("role", "option");
    option.setAttribute("aria-selected", String(value === selected));
    option.tabIndex = -1;
    option.addEventListener("click", () => {
      choose(value);
      renderFilters();
      renderSessionList();
      menu.querySelector(".menu-button").focus();
    });
    options.append(option);
    if (value !== selected) continue;
    button.append(el("span", "menu-label", label), el("span", "menu-count", count));
  }
  button.addEventListener("click", () => openMenu(menu, options.hidden));
  menu.replaceChildren(button, options);
}

function openMenu(menu, open) {
  const options = menu.querySelector(".menu-options");
  if (!options) return;
  options.hidden = !open;
  menu.querySelector(".menu-button").setAttribute("aria-expanded", String(open));
  if (open) options.querySelector('[aria-selected="true"]').focus();
}

/* Move through an open menu with the arrow keys, Home, and End. */
function handleMenuKey(event) {
  const menu = event.currentTarget;
  const options = [...menu.querySelectorAll(".menu-option")];
  const isOpen = !menu.querySelector(".menu-options").hidden;
  const last = options.length - 1;
  const current = options.indexOf(document.activeElement);
  const targets = {
    ArrowDown: Math.min(current + 1, last),
    ArrowUp: Math.max(current - 1, 0),
    Home: 0,
    End: last,
  };
  if (isOpen && event.key === "Escape") {
    openMenu(menu, false);
    menu.querySelector(".menu-button").focus();
  } else if (isOpen && event.key in targets) {
    options[targets[event.key]].focus();
  } else if (!isOpen && event.key === "ArrowDown") {
    openMenu(menu, true);
  } else {
    return;
  }
  event.preventDefault();
}

function setUpMenus() {
  const menus = [...document.querySelectorAll(".menu")];
  for (const menu of menus) {
    menu.addEventListener("keydown", handleMenuKey);
    /* Safari does not focus a clicked button, so relatedTarget can be null. */
    menu.addEventListener("focusout", (event) => {
      const next = event.relatedTarget;
      if (next && !menu.contains(next)) openMenu(menu, false);
    });
  }
  document.addEventListener("pointerdown", (event) => {
    for (const menu of menus) {
      if (!menu.contains(event.target)) openMenu(menu, false);
    }
  });
}

function renderFilters() {
  renderMenu($("agent"), "agent", "all harnesses", state.agentFilter, (value) => {
    state.agentFilter = value;
  });
  renderMenu($("machine"), "machine", "all machines", state.machineFilter, (value) => {
    state.machineFilter = value;
  });
}

function renderSessionList() {
  const list = $("session-list");
  list.replaceChildren();
  const needle = state.filter.trim().toLowerCase();
  for (const summary of state.sessions) {
    if (state.authorFilter === "user" && summary.author === "agent") continue;
    if (state.authorFilter === "agents" && summary.author !== "agent") continue;
    if (state.agentFilter && summary.agent !== state.agentFilter) continue;
    if (state.machineFilter && summary.machine !== state.machineFilter) continue;
    const haystack = [
      summary.title,
      summary.cwd,
      summary.preview,
      summary.machine,
      summary.name,
      summary.agent,
      summary.author,
      summary.sender,
    ]
      .join(" ")
      .toLowerCase();
    if (needle && !haystack.includes(needle)) continue;
    const item = el("li", "session-item");
    if (state.session && state.session.id === summary.id) {
      item.classList.add("active");
    }
    const line = el("div", "session-line");
    line.append(el("span", "session-title", sessionTitle(summary)));
    const tag = el("span", "session-agent", summary.agent);
    tag.dataset.agent = summary.agent;
    line.append(tag);
    const activityTime = summary.updated || summary.started;
    const age = el("span", "session-age", fmtAge(activityTime));
    age.title = fmtDate(activityTime);
    line.append(age);
    item.append(line);
    if (summary.preview && summary.title) {
      item.append(el("div", "session-preview", summary.preview));
    }
    item.addEventListener("click", () => openSession(summary.id));
    list.append(item);
  }
  if (!list.children.length) {
    list.append(el("li", "session-empty", "No sessions."));
  }
}

/* Session loading and branch tree */

async function openSession(id) {
  let session;
  try {
    session = await fetchJSON(`/api/session?id=${encodeURIComponent(id)}`);
  } catch (error) {
    $("placeholder").hidden = false;
    $("placeholder").textContent = `Failed to load session: ${error.message}`;
    $("session").hidden = true;
    return;
  }
  state.session = session;
  history.replaceState(null, "", "#" + encodeURIComponent(id));
  indexRecords(session);
  state.activeLeaf = session.byId.has(session.meta.current_node)
    ? session.meta.current_node
    : session.records.length
      ? session.records[session.records.length - 1].id
      : null;
  $("placeholder").hidden = true;
  $("session").hidden = false;
  renderSessionList();
  renderMeta(session);
  renderBranches(session);
  showConversation();
}

/* Switch from the context back to the conversation of the open session. */
function showConversation() {
  state.showsContext = false;
  $("toggle-context").classList.toggle("on", false);
  renderConversation(state.session);
}

async function toggleContext() {
  const session = state.session;
  if (!session) return;
  if (state.showsContext) {
    showConversation();
    return;
  }
  state.showsContext = true;
  $("toggle-context").classList.toggle("on", true);
  let context;
  try {
    context = await fetchJSON(`/api/context?id=${encodeURIComponent(session.id)}`);
  } catch (error) {
    context = null;
  }
  // The user may have opened another session or gone back in the meantime.
  if (state.session !== session || !state.showsContext) return;
  renderContext(context);
}

function renderContext(context) {
  const container = $("conversation");
  container.replaceChildren();
  if (state.expanded) setExpanded(false);
  if (!context) {
    container.append(el("p", "session-empty", "Failed to load the context."));
    return;
  }
  const entries = context.entries;
  if (context.note) container.append(el("p", "context-note", context.note));
  container.append(
    el(
      "p",
      "context-note",
      entries.length
        ? "Added by the agent program, not typed by a person. Only what it saved " +
          "to disk; the model may have received more."
        : "No added context found in this session."
    )
  );
  for (const entry of entries) {
    const facts = [`${entry.chars.toLocaleString("en")} chars`];
    if (entry.times > 1) facts.push(`saved ${entry.times}x`);
    if (entry.versions > 1) facts.push(`${entry.versions} versions`);
    const body = el("div", "tool-body");
    for (const version of entry.texts) {
      if (entry.versions > 1) {
        const when = fmtDate(version.first);
        body.append(el("div", "context-version", `${when}, saved ${version.times}x`));
      }
      body.append(el("pre", "raw", version.text));
    }
    const card = el("article", "record system");
    card.append(collapsible(`${entry.name} (${facts.join(", ")})`, body));
    container.append(card);
  }
}

function indexRecords(session) {
  session.byId = new Map();
  session.order = new Map();
  session.children = new Map();
  session.records.forEach((record, index) => {
    session.byId.set(record.id, record);
    session.order.set(record.id, index);
  });
  for (const record of session.byId.values()) {
    record.parent =
      record.parentId !== record.id && session.byId.has(record.parentId)
        ? record.parentId
        : null;
    if (!session.children.has(record.parent)) {
      session.children.set(record.parent, []);
    }
    session.children.get(record.parent).push(record.id);
  }
}

function pathTo(session, leafId) {
  const path = [];
  const seen = new Set();
  let id = leafId;
  while (id !== null && id !== undefined && !seen.has(id)) {
    const record = session.byId.get(id);
    if (!record) break;
    seen.add(id);
    path.push(record);
    id = record.parent;
  }
  return path.reverse();
}

/* Follow the child written latest in the file, Pi's notion of "current". */
function tipBelow(session, id) {
  const seen = new Set();
  let current = id;
  while (!seen.has(current)) {
    seen.add(current);
    const kids = (session.children.get(current) || []).filter(
      (kid) => !seen.has(kid)
    );
    if (!kids.length) return current;
    current = kids.reduce((a, b) =>
      session.order.get(a) >= session.order.get(b) ? a : b
    );
  }
  return current;
}

function segmentsFrom(session, startIds, seen = new Set()) {
  const result = [];
  for (const startId of startIds) {
    if (seen.has(startId)) continue;
    const records = [];
    let id = startId;
    for (;;) {
      seen.add(id);
      const record = session.byId.get(id);
      if (record) records.push(record);
      const kids = (session.children.get(id) || []).filter(
        (kid) => !seen.has(kid)
      );
      if (kids.length !== 1) {
        result.push({
          records,
          children: segmentsFrom(session, kids, seen),
        });
        break;
      }
      id = kids[0];
    }
  }
  return result;
}

function firstText(record) {
  for (const part of record.parts || []) {
    if (part.type === "text" && part.text) {
      return part.text.replace(/\s+/g, " ").slice(0, 60);
    }
  }
  return "";
}

function userAuthorLabel(record) {
  const author = record.author || "user";
  if (author === "agent") return record.sender || "agent";
  return author;
}

function userAuthorClass(record) {
  const author = record.author || "user";
  if (author === "agent") return "from-agent";
  if (author === "system") return "from-system";
  return "user";
}

function shouldFoldUserRecord(record) {
  const author = record.author || "user";
  if (state.authorFilter === "all") return false;
  if (state.authorFilter === "user") return author !== "user";
  if (state.authorFilter === "agents") return author !== "agent";
  if (state.authorFilter === "system") return author !== "system";
  return false;
}

function segmentLabel(segment) {
  for (const record of segment.records) {
    if (record.kind === "user" && record.author !== "system" && firstText(record)) {
      return `${userAuthorLabel(record)}: ${firstText(record)}`;
    }
  }
  for (const record of segment.records) {
    if (firstText(record)) return firstText(record);
  }
  const first = segment.records[0];
  if (first.kind === "custom") return `custom: ${first.customType || "?"}`;
  return first.kind || "records";
}

function renderBranches(session) {
  const panel = $("branches");
  const body = $("branches-body");
  body.replaceChildren();
  const leaves = session.records.filter(
    (record) => !(session.children.get(record.id) || []).length
  );
  panel.hidden = leaves.length < 2;
  if (panel.hidden) return;
  $("branches-summary").textContent = `branches (${leaves.length})`;
  body.append(
    renderSegments(session, segmentsFrom(session, session.children.get(null) || []))
  );
}

function renderSegments(session, segments) {
  const list = el("ul", "segments");
  const active = new Set(pathTo(session, state.activeLeaf).map((r) => r.id));
  for (const segment of segments) {
    const item = el("li");
    const button = el("button", "segment");
    const onPath = segment.records.some((record) => active.has(record.id));
    if (onPath) button.classList.add("active");
    button.append(
      el("span", "segment-mark", onPath ? "●" : ""),
      el("span", "segment-count", segment.records.length),
      el("span", "segment-label", segmentLabel(segment))
    );
    const tip = segment.records[segment.records.length - 1].id;
    button.addEventListener("click", () => {
      state.activeLeaf = tipBelow(session, tip);
      renderBranches(session);
      showConversation();
    });
    item.append(button);
    if (segment.children.length) {
      item.append(renderSegments(session, segment.children));
    }
    list.append(item);
  }
  return list;
}

/* Metadata */

function renderMeta(session) {
  const meta = $("meta");
  meta.replaceChildren();
  const summaryInfo = state.sessions.find((s) => s.id === session.id);
  const cwd = session.meta.cwd || session.id;
  const title =
    session.meta.title ||
    (summaryInfo && summaryInfo.title) ||
    (summaryInfo && summaryInfo.preview) ||
    cwd.split("/").filter(Boolean).pop() ||
    cwd;
  meta.append(el("h2", "", title));
  meta.append(el("div", "meta-path", cwd));
  const facts = $("facts");
  facts.replaceChildren();
  const add = (label, value, title) => {
    if (value === undefined || value === null || value === "") return;
    const fact = el("span", "fact");
    if (title) fact.title = title;
    fact.append(el("span", "fact-label", label), el("span", "", value));
    facts.append(fact);
  };
  const models = new Set();
  let cost = 0;
  let turns = 0;
  for (const record of session.records) {
    if (record.kind === "user" && record.author !== "system") turns += 1;
    if (record.kind !== "assistant") continue;
    if (record.model) models.add(record.model);
    const total = record.usage && record.usage.cost && record.usage.cost.total;
    if (typeof total === "number") cost += total;
  }
  add("started", fmtDate(session.meta.started));
  if (summaryInfo && summaryInfo.updated) {
    add("updated", fmtDate(summaryInfo.updated));
  }
  add("model", [...models].join(", "));
  add("turns", turns);
  add("records", session.records.length);
  if (cost) add("cost", "$" + cost.toFixed(2));
  if (summaryInfo && summaryInfo.machine) add("machine", summaryInfo.machine);
  add("session", session.meta.session_id, session.id);
  add("note", session.meta.note);
}

/* Conversation */

function renderConversation(session) {
  const container = $("conversation");
  container.replaceChildren();
  if (state.expanded) setExpanded(false);
  let pending = [];
  let sawTurnStart = false;
  const flush = () => {
    if (!pending.length) return;
    if (sawTurnStart) {
      renderTurn(container, pending);
    } else {
      for (const record of pending) container.append(renderRecord(record));
    }
    pending = [];
  };
  for (const record of pathTo(session, state.activeLeaf)) {
    if (record.kind === "user") {
      flush();
      if ((record.author || "user") !== "system") sawTurnStart = true;
      container.append(renderUserRecord(record));
    } else {
      pending.push(record);
    }
  }
  flush();
  if (!container.children.length) {
    container.append(el("p", "session-empty", "No records."));
  }
}

function renderUserRecord(record) {
  const cls = userAuthorClass(record);
  const label = userAuthorLabel(record);
  const card = renderMessage(record, cls, label);
  if (!shouldFoldUserRecord(record)) return card;
  const preview = firstText(record);
  const summary = preview ? `${label} · ${preview}` : label;
  const details = el("details", `collapsible folded-message ${cls}`);
  details.append(el("summary", "", summary));
  details.append(card);
  return details;
}

/* One turn: everything the agent did stays collapsed, the final answer
   gets its own card. */
function renderTurn(container, records) {
  let final = null;
  for (const record of records) {
    const hasText = (record.parts || []).some(
      (part) => part.type === "text" && part.text
    );
    if (record.kind === "assistant" && hasText) final = record;
  }
  const activity = [];
  for (const record of records) {
    if (record === final) {
      const rest = (record.parts || []).filter((part) => part.type !== "text");
      if (rest.length) activity.push({ ...record, parts: rest });
    } else {
      activity.push(record);
    }
  }
  if (activity.length) container.append(renderActivity(activity));
  if (final) {
    const answer = {
      ...final,
      parts: (final.parts || []).filter((part) => part.type === "text"),
    };
    container.append(renderMessage(answer, "agent", final.model || "agent"));
  }
}

function renderActivity(records) {
  let calls = 0;
  let reasoning = 0;
  for (const record of records) {
    if (record.kind !== "assistant") continue;
    for (const part of record.parts || []) {
      if (part.type === "tool_call") calls += 1;
      if (part.type === "thinking") reasoning += 1;
    }
  }
  const bits = [];
  if (calls) bits.push(`${calls} tool call${calls > 1 ? "s" : ""}`);
  if (reasoning) bits.push(`${reasoning} reasoning`);
  if (!bits.length) bits.push(`${records.length} record${records.length > 1 ? "s" : ""}`);
  const duration = spanDuration(records);
  if (duration) bits.push(duration);
  const body = el("div", "activity-body");
  for (const record of records) body.append(renderRecord(record));
  const details = el("details", "collapsible activity");
  details.append(el("summary", "", bits.join(" · ")));
  details.append(body);
  return details;
}

function spanDuration(records) {
  const times = records
    .map((record) => new Date(record.timestamp).getTime())
    .filter((time) => !isNaN(time));
  if (times.length < 2) return "";
  const seconds = Math.round((Math.max(...times) - Math.min(...times)) / 1000);
  if (seconds < 1) return "";
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ${seconds % 60}s`;
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
}

function renderRecord(record) {
  switch (record.kind) {
    case "user":
      return renderUserRecord(record);
    case "assistant":
      return renderMessage(record, "assistant", record.model || "assistant");
    case "tool_result":
      return renderToolResult(record);
    case "model_change":
      return el(
        "div",
        "chip-row",
        `model: ${record.model || "?"}` +
          (record.provider ? ` (${record.provider})` : "")
      );
    case "thinking_level":
      return el("div", "chip-row", `thinking: ${record.level || "?"}`);
    case "compaction":
      return renderCompaction(record);
    case "custom":
      return renderRaw(record, `custom: ${record.customType || "?"}`, record.raw);
    default:
      return renderRaw(record, "unknown record", record.raw);
  }
}

function renderMessage(record, cls, label) {
  const card = el("article", `record ${cls}`);
  const head = el("header", "record-head");
  head.append(el("span", "role", label));
  if (record.timestamp) {
    const date = new Date(record.timestamp);
    const time = el(
      "time",
      "",
      isNaN(date)
        ? ""
        : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    );
    time.title = fmtDate(record.timestamp);
    head.append(time);
  }
  card.append(head);
  appendParts(card, record.parts || [], cls === "agent" || cls === "assistant");
  return card;
}

function renderToolResult(record) {
  const card = el("article", "record tool-result" + (record.isError ? " error" : ""));
  const body = el("div", "tool-body");
  appendParts(body, record.parts || [], false);
  let lines = 0;
  let images = 0;
  for (const part of record.parts || []) {
    if (part.type === "text" && part.text) lines += part.text.split("\n").length;
    if (part.type === "image") images += 1;
  }
  const stats = [
    lines ? `${lines} lines` : "",
    images ? `${images} image${images > 1 ? "s" : ""}` : "",
  ]
    .filter(Boolean)
    .join(", ");
  const label =
    `${record.toolName || "?"} ${record.isError ? "failed" : "output"}` +
    (stats ? ` · ${stats}` : "");
  card.append(collapsible(label, body, "output"));
  return card;
}

function renderCompaction(record) {
  const card = el("article", "record system");
  const label =
    "compaction" +
    (record.tokensBefore ? ` (${record.tokensBefore} tokens before)` : "");
  card.append(collapsible(label, renderMarkdown(record.summary)));
  return card;
}

function renderRaw(record, label, raw) {
  const card = el("article", "record system");
  card.append(collapsible(label, rawPre(raw)));
  return card;
}

function toolCallLabel(part) {
  let args = part.arguments;
  if (typeof args === "string") {
    try {
      args = JSON.parse(args);
    } catch {
      args = null;
    }
  }
  if (args && typeof args === "object") {
    let command = args.command || args.cmd || "";
    if (Array.isArray(command)) command = command.join(" ");
    command = String(command).split("\n")[0];
    if (command) return `$ ${command.slice(0, 120)}`;
    const detail = String(
      args.path || args.file_path || args.pattern || ""
    ).split("\n")[0];
    if (detail) return `${part.name || "tool"} ${detail.slice(0, 120)}`;
  }
  return part.name || "tool";
}

function appendParts(target, parts, markdown) {
  for (const part of parts) {
    if (part.type === "text") {
      target.append(
        markdown ? renderMarkdown(part.text) : el("div", "text", part.text || "")
      );
    } else if (part.type === "thinking") {
      target.append(
        collapsible("reasoning", renderMarkdown(part.text), "thinking")
      );
    } else if (part.type === "tool_call") {
      target.append(
        collapsible(toolCallLabel(part), renderArguments(part.arguments), "call")
      );
    } else if (part.type === "image") {
      target.append(renderImage(part));
    } else if (part.type === "attachment") {
      target.append(renderAttachment(part));
    } else {
      target.append(collapsible("unknown content", rawPre(part.raw ?? part)));
    }
  }
}

function collapsible(label, body, cls) {
  const details = el("details", "collapsible" + (cls ? " " + cls : ""));
  details.append(el("summary", "", label));
  details.append(body);
  return details;
}

function toggleExpand() {
  setExpanded(!state.expanded);
}

function setExpanded(expanded) {
  state.expanded = expanded;
  for (const details of document.querySelectorAll("#conversation details")) {
    details.open = expanded;
  }
  const button = $("toggle-expand");
  button.textContent = expanded ? "collapse all" : "expand all";
  button.classList.toggle("on", expanded);
}

/* Minimal markdown renderer. Builds DOM nodes only, never HTML strings. */

function _matchFence(line) {
  const match = line.match(/^ {0,3}(`{3,}|~{3,})[ \t]*(.*)$/);
  if (!match) return null;
  if (match[1][0] === "`" && match[2].includes("`")) return null;
  const lang = match[2].trim().split(/\s+/)[0] || "";
  return { marker: match[1][0], length: match[1].length, lang };
}

function _isClosingFence(line, fence) {
  const trimmed = line.match(/^ {0,3}(`{3,}|~{3,})[ \t]*$/);
  return Boolean(
    trimmed &&
      trimmed[1][0] === fence.marker &&
      trimmed[1].length >= fence.length
  );
}

function _matchHeading(line) {
  return line.match(/^ {0,3}(#{1,6})[ \t]+(.*)$/);
}

function _isRule(line) {
  return /^\s*([-*_])\s*(\1\s*){2,}$/.test(line);
}

function _isQuote(line) {
  return /^\s*>/.test(line);
}

function _isTable(line) {
  const trimmed = line.trim();
  return trimmed.length >= 2 && trimmed.startsWith("|") && trimmed.endsWith("|");
}

function _startsBlock(line) {
  return Boolean(
    _matchFence(line) ||
      _matchHeading(line) ||
      _isRule(line) ||
      _isQuote(line) ||
      _listItem(line) ||
      _isTable(line)
  );
}

function renderMarkdown(text) {
  const root = el("div", "md");
  const lines = String(text || "").split(/\r\n?|\n/);
  let index = 0;
  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }
    const fence = _matchFence(line);
    if (fence) {
      const body = [];
      index += 1;
      while (index < lines.length && !_isClosingFence(lines[index], fence)) {
        body.push(lines[index]);
        index += 1;
      }
      index += 1;
      const pre = el("pre", "code-block", body.join("\n"));
      if (fence.lang) pre.dataset.lang = fence.lang;
      root.append(pre);
      continue;
    }
    const heading = _matchHeading(line);
    if (heading) {
      const node = el("h" + (Math.min(heading[1].length, 4) + 2));
      inline(node, heading[2]);
      root.append(node);
      index += 1;
      continue;
    }
    if (_isRule(line)) {
      root.append(el("hr"));
      index += 1;
      continue;
    }
    if (_isQuote(line)) {
      const body = [];
      while (index < lines.length && _isQuote(lines[index])) {
        body.push(lines[index].replace(/^\s*>\s?/, ""));
        index += 1;
      }
      const quote = el("blockquote");
      quote.append(renderMarkdown(body.join("\n")));
      root.append(quote);
      continue;
    }
    if (_listItem(line)) {
      index = appendList(root, lines, index);
      continue;
    }
    if (_isTable(line)) {
      index = appendTable(root, lines, index);
      continue;
    }
    const body = [lines[index]];
    index += 1;
    while (
      index < lines.length &&
      lines[index].trim() &&
      !_startsBlock(lines[index])
    ) {
      body.push(lines[index]);
      index += 1;
    }
    const paragraph = el("p");
    inline(paragraph, body.join("\n"));
    root.append(paragraph);
  }
  return root;
}

function _listItem(line) {
  return line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
}

function appendList(root, lines, index) {
  const stack = [];
  let last = null;
  while (index < lines.length) {
    const match = _listItem(lines[index]);
    if (!match) {
      if (last && lines[index].trim() && /^\s+/.test(lines[index])) {
        last.append(" ");
        inline(last, lines[index].trim());
        index += 1;
        continue;
      }
      break;
    }
    const depth = Math.floor(match[1].length / 2);
    const ordered = /\d/.test(match[2]);
    while (stack.length > depth + 1) stack.pop();
    if (stack.length < depth + 1 || !stack.length) {
      const list = el(ordered ? "ol" : "ul");
      (stack.length ? last || stack[stack.length - 1] : root).append(list);
      stack.push(list);
    }
    last = el("li");
    inline(last, match[3]);
    stack[stack.length - 1].append(last);
    index += 1;
  }
  return index;
}

function appendTable(root, lines, index) {
  const rows = [];
  while (index < lines.length && _isTable(lines[index])) {
    rows.push(
      lines[index]
        .trim()
        .replace(/^\||\|$/g, "")
        .split("|")
        .map((cell) => cell.trim())
    );
    index += 1;
  }
  const separator = rows.length > 1 && rows[1].every((c) => /^:?-+:?$/.test(c));
  const table = el("table");
  rows.forEach((cells, rowIndex) => {
    if (separator && rowIndex === 1) return;
    const row = el("tr");
    for (const cell of cells) {
      const node = el(separator && rowIndex === 0 ? "th" : "td");
      inline(node, cell);
      row.append(node);
    }
    table.append(row);
  });
  root.append(table);
  return index;
}

function inline(target, text) {
  const pattern =
    /(?<!`)(`+)(?!`)([\s\S]*?)(?<!`)\1(?!`)|\*\*([^*]+)\*\*|(?<![\w*])\*([^*\n]+)\*|(?<!\w)_([^_\n]+)_|\[([^\[\]\n]+)\]\(([^)\s\[\]]+)\)/g;
  let last = 0;
  let match;
  while ((match = pattern.exec(text))) {
    if (match.index > last) target.append(text.slice(last, match.index));
    if (match[2] !== undefined) {
      target.append(el("code", "", match[2]));
    } else if (match[3] !== undefined) {
      const strong = el("strong");
      inline(strong, match[3]);
      target.append(strong);
    } else if (match[4] !== undefined || match[5] !== undefined) {
      const em = el("em");
      inline(em, match[4] ?? match[5]);
      target.append(em);
    } else {
      target.append(mdLink(match[6], match[7]));
    }
    last = pattern.lastIndex;
  }
  if (last < text.length) target.append(text.slice(last));
}

function mdLink(label, href) {
  if (!/^https?:\/\//i.test(href)) return el("span", "", label);
  const anchor = el("a", "", label);
  anchor.href = href;
  anchor.target = "_blank";
  anchor.rel = "noopener noreferrer";
  return anchor;
}

function rawPre(value) {
  let text;
  try {
    text = JSON.stringify(value, null, 2);
  } catch {
    text = String(value);
  }
  return el("pre", "raw", text);
}

function renderArguments(args) {
  if (typeof args === "string") {
    try {
      args = JSON.parse(args);
    } catch {
      return el("pre", "raw", args);
    }
  }
  return rawPre(args);
}

function assetURL(part) {
  if (!state.session || typeof part.file !== "string") return "";
  const query = new URLSearchParams({
    session: state.session.id,
    file: part.file,
  });
  return `/api/asset?${query}`;
}

function fmtBytes(value) {
  if (typeof value !== "number" || value < 0) return "";
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 ** 2).toFixed(1)} MB`;
}

function renderImage(part) {
  const mime = String(part.mimeType || "");
  let src = assetURL(part);
  if (!src && /^image\/[a-z0-9.+-]+$/i.test(mime) && typeof part.data === "string") {
    src = `data:${mime};base64,${part.data.replace(/[^A-Za-z0-9+/=]/g, "")}`;
  }
  if (!src || !/^image\/[a-z0-9.+-]+$/i.test(mime)) {
    return renderAttachment({ ...part, type: "attachment" });
  }
  const img = el("img", "attachment");
  img.alt = part.name || "attached image";
  img.loading = "lazy";
  img.src = src;
  const link = el("a", "attachment-image");
  link.href = src;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.append(img);
  const details = collapsible(part.name || "image", link);
  details.open = true;
  return details;
}

function renderAttachment(part) {
  const box = el("div", "attachment-file");
  const url = assetURL(part);
  const name = part.name || "attachment";
  if (url) {
    const link = el("a", "attachment-name", name);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    box.append(link);
  } else {
    box.append(el("span", "attachment-name", name));
  }
  const details = [part.mimeType, fmtBytes(part.size)].filter(Boolean);
  if (!url) details.push("not included in export");
  if (details.length) box.append(el("span", "attachment-meta", details.join(" · ")));
  if (url && String(part.mimeType || "").startsWith("audio/")) {
    const audio = el("audio", "attachment-audio");
    audio.controls = true;
    audio.preload = "none";
    audio.src = url;
    box.append(audio);
  }
  return box;
}

/* Start */

async function init() {
  $("search").addEventListener("input", (event) => {
    state.filter = event.target.value;
    renderSessionList();
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input") || event.metaKey || event.ctrlKey) return;
    if (event.key === "e") toggleExpand();
    if (event.key === "c") toggleContext();
  });
  $("toggle-expand").addEventListener("click", toggleExpand);
  $("toggle-context").addEventListener("click", toggleContext);
  setUpMenus();
  try {
    state.sessions = await fetchJSON("/api/sessions");
  } catch (error) {
    $("session-list").replaceChildren(
      el("li", "session-empty", `Failed to load sessions: ${error.message}`)
    );
    return;
  }
  renderAuthorFilter();
  renderFilters();
  renderSessionList();
  const agents = new Set(state.sessions.map((s) => s.agent)).size;
  $("placeholder-stats").textContent = state.sessions.length
    ? `${state.sessions.length} sessions from ` +
      `${agents} agent${agents > 1 ? "s" : ""} in this archive`
    : "This archive holds no sessions yet.";
  if (location.hash.length > 1) {
    openSession(decodeURIComponent(location.hash.slice(1)));
  }
}

init();
