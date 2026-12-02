/* One live instance of each chart, movable between groups and detector views. */
(() => {
  "use strict";
  const workspace = document.querySelector(".workspace");
  const catalog = {
    transverse: { label: "Visão X-Y", draw: () => drawTransverseMini() },
    composition: { label: "Composição", draw: () => drawCompositionMini() },
    statistics: { label: "Estatísticas", draw: () => drawStatisticsMini() },
    heatmap: { label: "Mapa η-φ", draw: () => drawEtaPhi() },
  };
  const groups = new Map();
  const storageKey = "atlas.chart-workspace.v1";
  let serial = 0, redrawPending = false, saveTimer, drag = null;
  const pool = document.createElement("div");
  pool.hidden = true;
  workspace.append(pool);
  const viewName = view => view === "reconstruction" ? "Reconstrução" : "Simulação";
  const detectorView = () => ["simulation", "reconstruction"].includes(APP.view);
  const create = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text) node.textContent = text;
    return node;
  };
  const button = (label, action, cls = "chart-tool") => {
    const node = create("button", cls, label);
    node.type = "button";
    node.addEventListener("click", action);
    return node;
  };
  const original = document.querySelector(".heat-panel");
  for (const [key, chart] of Object.entries(catalog)) {
    chart.pane = original.querySelector(`[data-analytics-pane="${key}"]`);
    const old = original.querySelector(`[data-analytics-tab="${key}"]`);
    chart.tab = old.cloneNode(true); // Replace prototype's global tab listeners.
    old.replaceWith(chart.tab);
    chart.tab.setAttribute("role", "tab");
    chart.tab.id = `chart-tab-${key}`;
    chart.pane.id = `chart-pane-${key}`;
    chart.pane.setAttribute("role", "tabpanel");
    chart.pane.setAttribute("aria-labelledby", chart.tab.id);
    chart.tab.setAttribute("aria-controls", chart.pane.id);
    chart.tab.title = "Arraste para fora para separar; solte em outro grupo para acoplar";
    chart.tab.addEventListener("click", () => { if (!chart.suppressClick) activate(chart.group, key); });
    chart.tab.addEventListener("pointerdown", event => startTabDrag(event, key));
    chart.tab.addEventListener("keydown", event => {
      const group = groups.get(chart.group);
      if (!group) return;
      if (event.altKey && event.key === "Enter") {
        event.preventDefault(); moveChart(key, newGroup(APP.view));
        chart.tab.focus(); announce(`${chart.label} separado em uma janela.`);
      } else if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
        event.preventDefault();
        const offset = event.key === "ArrowRight" ? 1 : -1;
        const next = group.keys[(group.keys.indexOf(key) + offset + group.keys.length) % group.keys.length];
        activate(group.id, next); catalog[next].tab.focus();
      }
    });
  }

  const live = create("div", "chart-announcement");
  live.setAttribute("role", "status"); live.setAttribute("aria-live", "polite");
  workspace.append(live);
  function announce(message) { live.textContent = message; toast(message); }
  function redraw() {
    if (redrawPending) return;
    redrawPending = true;
    requestAnimationFrame(() => { redrawPending = false; drawActiveAnalytics(); });
  }
  drawActiveAnalytics = function drawChartGroups() {
    for (const group of groups.values()) {
      if (!group.node.hidden && !group.node.classList.contains("minimized") && group.active) catalog[group.active].draw();
    }
  };
  const observer = new ResizeObserver(() => { redraw(); saveSoon(); });

  function newGroup(view, node = null, saved = null) {
    const id = saved?.id || `chart-group-${++serial}`;
    while (groups.has(`chart-group-${serial}`)) serial++;
    node = node || create("aside", "hud-panel");
    node.classList.remove("heat-panel"); node.classList.add("chart-group");
    node.dataset.chartGroup = id;
    node.setAttribute("aria-label", "Grupo de gráficos");
    const head = create("div", "panel-head");
    const title = create("span", "chart-group-title", "Grupo de gráficos");
    const actions = create("div", "chart-actions");
    const add = button("+", () => openLibrary(id)); add.title = "Adicionar gráficos a este grupo"; add.setAttribute("aria-label", add.title);
    const detach = button("↗", () => {
      const group = groups.get(id);
      if (!group.active) return;
      const key = group.active;
      moveChart(key, newGroup(group.view)); announce(`${catalog[key].label} separado em uma janela.`);
    });
    detach.title = "Separar aba ativa (Alt+Enter)"; detach.setAttribute("aria-label", "Separar aba ativa");
    const dock = button("⊞", () => {
      const group = groups.get(id);
      const target = [...groups.values()].find(item => item.id !== id && item.view === group.view);
      if (!target) { announce("Arraste outra aba até esta janela para agrupá-las."); return; }
      [...group.keys].forEach(key => moveChart(key, target.id));
      announce("Gráficos acoplados ao outro grupo.");
    });
    dock.title = "Acoplar a outro grupo nesta tela"; dock.setAttribute("aria-label", "Acoplar grupo");
    const transfer = button("⇄", () => {
      const group = groups.get(id);
      group.view = group.view === "simulation" ? "reconstruction" : "simulation";
      refreshGroups(); saveSoon(); announce(`Grupo levado para ${viewName(group.view)}.`);
    });
    transfer.title = "Levar grupo para a outra tela"; transfer.setAttribute("aria-label", transfer.title);
    const minimize = button("−", () => { node.classList.toggle("minimized"); redraw(); saveSoon(); });
    minimize.setAttribute("aria-label", "Minimizar ou restaurar grupo");
    const close = button("×", () => {
      const group = groups.get(id);
      [...group.keys].forEach(key => { catalog[key].group = null; pool.append(catalog[key].tab, catalog[key].pane); });
      removeGroup(id); refreshGroups(); saveSoon();
    });
    close.setAttribute("aria-label", "Fechar grupo de gráficos");
    actions.append(add, detach, dock, transfer, minimize, close); head.append(title, actions);
    node.querySelector(".panel-head")?.remove(); node.prepend(head);
    let body = node.querySelector(".panel-body");
    if (!body) { body = create("div", "panel-body"); node.append(body); }
    let tabs = body.querySelector(".analytics-tabs");
    if (!tabs) { tabs = create("div", "analytics-tabs"); body.prepend(tabs); }
    tabs.setAttribute("role", "tablist"); tabs.setAttribute("aria-label", "Gráficos do grupo");
    workspace.append(node);
    const offset = (groups.size % 4) * 28;
    Object.assign(node.style, { left: `${Math.max(8, workspace.clientWidth - 438 - offset)}px`, top: `${92 + offset}px`, right: "auto", bottom: "auto", zIndex: String(++openWindow.z) });
    if (saved?.rect) {
      for (const prop of ["left", "top", "width", "height"]) if (Number.isFinite(saved.rect[prop])) node.style[prop] = `${saved.rect[prop]}px`;
    }
    const group = { id, node, title, body, tabs, keys: [], active: null, view };
    groups.set(id, group);
    delete node.dataset.draggableReady;
    makeDraggable(node);
    node.addEventListener("pointerdown", () => { node.style.zIndex = String(++openWindow.z); });
    node.addEventListener("pointerup", saveSoon);
    observer.observe(node);
    return id;
  }
  function removeGroup(id) {
    const group = groups.get(id);
    if (!group) return;
    observer.unobserve(group.node); group.node.remove(); groups.delete(id);
  }
  function activate(id, key) {
    const group = groups.get(id);
    if (!group || !group.keys.includes(key)) return;
    group.active = key; APP.analyticsTab = key;
    for (const item of group.keys) {
      const selected = item === key;
      catalog[item].tab.classList.toggle("active", selected);
      catalog[item].tab.setAttribute("aria-selected", String(selected));
      catalog[item].tab.tabIndex = selected ? 0 : -1;
      catalog[item].pane.classList.toggle("active", selected);
    }
    redraw(); saveSoon();
  }
  function moveChart(key, targetId) {
    const chart = catalog[key], target = groups.get(targetId);
    if (!chart || !target) return;
    const previous = groups.get(chart.group);
    if (previous?.id === targetId) { activate(targetId, key); return; }
    if (previous) previous.keys = previous.keys.filter(item => item !== key);
    target.tabs.append(chart.tab); target.body.append(chart.pane);
    target.keys.push(key); chart.group = targetId;
    if (previous) {
      if (!previous.keys.length) removeGroup(previous.id);
      else activate(previous.id, previous.active === key ? previous.keys[0] : previous.active);
    }
    activate(targetId, key); refreshGroups(); saveSoon();
  }
  function refreshGroups() {
    for (const group of groups.values()) {
      group.node.hidden = group.view !== APP.view || !group.keys.length;
      group.node.dataset.chartView = group.view;
      group.title.textContent = group.keys.length === 1 ? catalog[group.keys[0]].label : "Grupo de gráficos";
      group.node.setAttribute("aria-label", `${group.title.textContent} · ${viewName(group.view)}`);
      if (!group.node.hidden) constrainPanel(group.node);
    }
    controls.hidden = !detectorView();
    if (!detectorView()) library.hidden = true;
    redraw();
  }
  function saveSoon() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      const layout = [...groups.values()].map(group => ({
        id: group.id, view: group.view, keys: group.keys, active: group.active,
        rect: Object.fromEntries(["left", "top", "width", "height"].map(prop => [prop, parseFloat(group.node.style[prop]) || (prop === "width" ? 410 : prop === "height" ? 330 : 12)])),
      }));
      try { localStorage.setItem(storageKey, JSON.stringify(layout)); } catch (_) { /* Storage may be disabled. */ }
    }, 250);
  }
  function startTabDrag(event, key) {
    if (event.button !== 0) return;
    const chart = catalog[key];
    const origin = groups.get(chart.group);
    if (!origin) return;
    drag = { key, origin: origin.id, x: event.clientX, y: event.clientY, ghost: null };
    chart.tab.setPointerCapture(event.pointerId);
    const move = e => {
      if (!drag) return;
      if (!drag.ghost && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 8) return;
      if (!drag.ghost) { drag.ghost = create("div", "chart-drag-ghost", chart.label); document.body.append(drag.ghost); }
      drag.ghost.style.left = `${e.clientX + 12}px`; drag.ghost.style.top = `${e.clientY + 12}px`;
      document.querySelectorAll(".chart-drop-target").forEach(node => node.classList.remove("chart-drop-target"));
      const hit = document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-chart-group]");
      if (hit && hit !== origin.node) hit.classList.add("chart-drop-target");
    };
    const stop = e => {
      chart.tab.removeEventListener("pointermove", move); chart.tab.removeEventListener("pointerup", stop); chart.tab.removeEventListener("pointercancel", stop);
      if (!drag) return;
      chart.suppressClick = !!drag.ghost;
      setTimeout(() => { chart.suppressClick = false; }, 0);
      if (drag.ghost && e.type !== "pointercancel") {
        const target = document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-chart-group]");
        if (target && target !== origin.node) {
          moveChart(key, target.dataset.chartGroup); announce(`${chart.label} acoplado ao grupo.`);
        } else if (!target) {
          const id = newGroup(origin.view);
          const rect = workspace.getBoundingClientRect();
          const node = groups.get(id).node;
          node.style.left = `${e.clientX - rect.left - 40}px`; node.style.top = `${e.clientY - rect.top - 16}px`;
          moveChart(key, id); announce(`${chart.label} separado em uma janela.`);
        }
      }
      drag.ghost?.remove(); drag = null;
      document.querySelectorAll(".chart-drop-target").forEach(node => node.classList.remove("chart-drop-target"));
      saveSoon();
    };
    chart.tab.addEventListener("pointermove", move); chart.tab.addEventListener("pointerup", stop); chart.tab.addEventListener("pointercancel", stop);
  }

  // Shared controls remain available on both detector screens.
  const controls = document.querySelector(".quick-controls"); workspace.append(controls);
  workspace.append(document.getElementById("atlasMenuWindow"));
  const restart = button("Repetir colisão", () => { setDetectorControl("physics", true); postDetector("restartEvent"); }, "quick-button");
  restart.id = "restartCollisionQuick";
  const graphs = button("Gráficos +", () => openLibrary(), "quick-button"); graphs.id = "chartLibraryQuick";
  controls.append(restart, graphs);
  const collisionStage = create("span", "collision-stage", "Sequência da colisão");
  collisionStage.id = "collisionStageLabel";
  collisionStage.title = "Animação ilustrativa com tempo desacelerado; as linhas seguem as coordenadas dos dados.";
  controls.append(collisionStage);
  window.addEventListener("message", event => {
    if (event.source !== document.getElementById("detectorFrame").contentWindow || event.data?.source !== "atlas-viewer" || event.data.type !== "collisionStage") return;
    collisionStage.textContent = event.data.payload.status;
    setDetectorControl("physics", !!event.data.payload.playing, true);
  });
  const controlBase = setDetectorControl;
  setDetectorControl = function(name, enabled, silent = false) {
    controlBase(name, enabled, silent);
    const id = { physics: "physicsQuick", rotation: "rotationQuick", section: "sectionQuick" }[name];
    if (id) document.getElementById(id).setAttribute("aria-pressed", String(enabled));
  };
  for (const name of ["physics", "rotation", "section"]) setDetectorControl(name, APP.detectorControls[name], true);

  const library = create("section", "floating-window chart-library");
  library.id = "chartLibrary"; library.hidden = true;
  library.setAttribute("role", "dialog"); library.setAttribute("aria-label", "Adicionar gráficos");
  const libraryHead = create("div", "panel-head"); libraryHead.append(create("strong", "", "Adicionar gráficos"), button("×", () => { library.hidden = true; graphs.focus(); }));
  const libraryBody = create("div", "window-body");
  libraryBody.append(create("p", "chart-help", "Selecione os gráficos e o grupo de destino. Gráficos já abertos serão movidos para este grupo."));
  const choices = create("div", "chart-choices");
  const destinationLabel = create("label", "chart-destination", "Adicionar ao grupo");
  const destination = create("select"); destination.id = "chartDestination"; destinationLabel.append(destination);
  const submit = button("Adicionar selecionados", () => {
    const keys = [...choices.querySelectorAll("input:checked")].map(input => input.value);
    if (!keys.length) { announce("Selecione pelo menos um gráfico."); return; }
    const id = groups.has(destination.value) ? destination.value : newGroup(APP.view);
    keys.forEach(key => moveChart(key, id));
    library.hidden = true;
    announce(`${keys.length} gráfico(s) no grupo de ${viewName(APP.view)}.`);
  }, "action-button");
  libraryBody.append(choices, destinationLabel, submit, create("p", "chart-help", "Arraste uma aba para fora para separá-la. Solte sobre outra janela para acoplar. Pelo teclado, use Alt+Enter na aba para separar."));
  library.append(libraryHead, libraryBody); workspace.append(library); makeDraggable(library);
  library.addEventListener("keydown", event => { if (event.key === "Escape") { library.hidden = true; graphs.focus(); } });
  function openLibrary(preferred = "new") {
    choices.replaceChildren(); destination.replaceChildren();
    for (const [key, chart] of Object.entries(catalog)) {
      const label = create("label", "chart-choice");
      const input = create("input"); input.type = "checkbox"; input.value = key;
      const detail = create("span", "", chart.label);
      const group = groups.get(chart.group);
      detail.append(create("small", "", group ? `${viewName(group.view)} · ${group.title.textContent}` : "Disponível"));
      label.append(input, detail); choices.append(label);
    }
    const option = create("option", "", "Novo grupo de gráficos"); option.value = "new"; destination.append(option);
    for (const group of groups.values()) if (group.view === APP.view) {
      const entry = create("option", "", `${group.title.textContent} (${group.keys.map(key => catalog[key].label).join(", ")})`);
      entry.value = group.id; destination.append(entry);
    }
    destination.value = preferred;
    library.hidden = false; library.classList.add("open"); library.style.zIndex = String(++openWindow.z);
    constrainPanel(library); choices.querySelector("input")?.focus();
  }

  let saved;
  try { saved = JSON.parse(localStorage.getItem(storageKey)); } catch (_) { saved = null; }
  if (Array.isArray(saved) && saved.length <= 4) {
    Object.values(catalog).forEach(chart => pool.append(chart.tab, chart.pane)); original.remove();
    const used = new Set();
    for (const item of saved) {
      if (!["simulation", "reconstruction"].includes(item?.view) || !Array.isArray(item.keys)) continue;
      const keys = item.keys.filter(key => catalog[key] && !used.has(key));
      if (!keys.length) continue;
      // Generate IDs locally; stored IDs are never trusted as DOM selectors.
      const id = newGroup(item.view, null, { rect: item.rect });
      for (const key of keys) { used.add(key); moveChart(key, id); }
      activate(id, keys.includes(item.active) ? item.active : keys[0]);
    }
  } else {
    const id = newGroup("simulation", original);
    for (const key of Object.keys(catalog)) moveChart(key, id);
    activate(id, "transverse");
    const node = groups.get(id).node;
    node.style.top = `${Math.max(90, workspace.clientHeight - 410)}px`;
  }
  const switchBase = switchView;
  switchView = function(next) { switchBase(next); refreshGroups(); };
  window.addEventListener("resize", () => { refreshGroups(); saveSoon(); });
  // Data fetches and chart filters have independent lifecycles; refresh only the
  // visible chart in each group, at a bounded rate, without touching hidden panes.
  setInterval(() => { if (detectorView() && !document.hidden) redraw(); }, 500);
  refreshGroups();
})();
