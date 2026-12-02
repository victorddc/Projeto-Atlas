(() => {
  "use strict";

  const REAL = APP.real;
  const TYPE_INDEX = {
    track_quality: 0,
    track_central: 1,
    track_forward: 2,
    track_lowpt: 3,
    track_sparse: 4,
    track_noise: 5,
  };
  const GRADE_ORDER = ["excellent", "good", "acceptable", "unstable", "fail", "unclassified"];
  const GRADE_LABEL = {
    excellent: "Excelente",
    good: "Boa",
    acceptable: "Aceitável",
    unstable: "Instável",
    fail: "Falha",
    unclassified: "Não classificada",
  };
  const GRADE_COLOR = {
    excellent: "#ffd21f",
    good: "#20f58b",
    acceptable: "#00d9ff",
    unstable: "#ff8a24",
    fail: "#9b214f",
    unclassified: "#71879a",
  };
  const SELECTOR_PAIRS = [
    ["reconLotSelect", "reconTrackSelect", "reconstruction"],
    ["validationLotSelect", "validationTrackSelect", "validation"],
    ["replayLotSelect", "replayTrackSelect", "replay"],
    ["statsGnnLot", "statsGnnTrack", "statistics"],
  ];

  let trackmlRequest = null;
  let previewRequest = null;
  let resultsRequest = null;
  let trainStream = null;

  function finite(value) {
    if (value === null || value === undefined || typeof value === "boolean") return null;
    if (typeof value === "string" && value.trim() === "") return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function ratio(value) {
    const number = finite(value);
    return number === null ? null : clamp(number, 0, 1);
  }

  function formatInteger(value) {
    const number = finite(value);
    return number === null ? "N/D" : Math.round(number).toLocaleString("pt-BR");
  }

  function formatRatio(value, digits = 1) {
    const number = ratio(value);
    if (number > 0 && number < .01) digits = Math.max(digits, 2);
    return number === null ? "N/D" : `${(number * 100).toFixed(digits).replace(".", ",")}%`;
  }

  function formatNumber(value, digits = 3, suffix = "") {
    const number = finite(value);
    return number === null ? "N/D" : `${number.toFixed(digits).replace(".", ",")}${suffix}`;
  }

  function textContent(id, value) {
    const node = document.getElementById(id);
    if (node) node.textContent = String(value);
  }

  function setRuntimeStatus(id, message, state = "") {
    const node = document.getElementById(id);
    if (!node) return;
    node.textContent = message;
    node.dataset.state = state;
  }

  function errorMessage(error) {
    return String(error?.message || error || "Erro desconhecido");
  }

  async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    let payload = null;
    try {
      payload = await response.json();
    } catch (_error) {
      throw new Error(`Resposta inválida do servidor (${response.status}).`);
    }
    if (!response.ok || payload?.error) {
      throw new Error(payload?.error || `Falha HTTP ${response.status}.`);
    }
    return payload;
  }

  function replaceInteractive(id, listener, eventName = "click") {
    const oldNode = document.getElementById(id);
    if (!oldNode) return null;
    const node = oldNode.cloneNode(true);
    oldNode.replaceWith(node);
    if (listener) node.addEventListener(eventName, listener);
    return node;
  }

  function rawPoint(value) {
    if (Array.isArray(value)) {
      const point = value.slice(0, 3).map(finite);
      return point.length === 3 && point.every(value => value !== null && Number.isFinite(value)) ? point : null;
    }
    if (!value || typeof value !== "object") return null;
    const point = [value.x_cm ?? value.x, value.y_cm ?? value.y, value.z_cm ?? value.z].map(finite);
    return point.every(value => value !== null && Number.isFinite(value)) ? point : null;
  }

  function radial(point) {
    return Math.hypot(point[0], point[1]);
  }

  function distance3(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  }

  function cleanPath(raw, strict = false) {
    // Paths and metrics must refer to exactly the same measured hits.
    return (Array.isArray(raw) ? raw : []).map(rawPoint).filter(Boolean);
  }

  function normalizeGrade(value, confidence = null) {
    const key = String(value || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
    if (key.includes("excel")) return "excellent";
    if (key === "boa" || key.includes("good")) return "good";
    if (key.includes("aceit") || key.includes("accept")) return "acceptable";
    if (key.includes("inst") || key.includes("unst")) return "unstable";
    if (key.includes("falh") || key.includes("fail")) return "fail";
    const score = ratio(confidence);
    if (score === null) return "unclassified";
    if (score >= 0.8) return "excellent";
    if (score >= 0.6) return "good";
    if (score >= 0.4) return "acceptable";
    if (score >= 0.2) return "unstable";
    return "fail";
  }

  function traceToTrack(trace, index) {
    const meta = trace?.meta || {};
    const reco = meta.reco || {};
    let raw = meta.trajectory;
    if (!Array.isArray(raw) && Array.isArray(trace?.x)) {
      raw = trace.x.map((x, pointIndex) => [x, trace.y?.[pointIndex], trace.z?.[pointIndex]]);
    }
    const points = cleanPath(raw, false);
    const type = String(meta.type || reco.track_class || "track_quality");
    const uiType = TYPE_INDEX[type] ?? index % TRACK_COLORS.length;
    return {
      id: String(reco.particle_id ?? meta.particle_index ?? index + 1),
      name: `Track ${index + 1}`,
      color: TRACK_COLORS[uiType],
      uiType,
      points,
      pt: finite(reco.pt_gev),
      eta: finite(reco.eta),
      phi: finite(reco.phi),
      charge: finite(reco.charge),
      eventId: meta.event_id ?? null,
      source: "trackml",
      reco,
      raw: meta,
    };
  }

  function reconstructionToTrack(object, prediction, index) {
    const reco = object?.reco || {};
    const confidence = ratio(prediction?.confidence ?? reco.confidence ?? reco.quality_score);
    const grade = normalizeGrade(prediction?.predicted_label ?? reco.predicted_label, confidence);
    const lot = Math.max(0, Number(prediction?.visual_batch ?? prediction?.source_batch ?? reco.visual_batch ?? Math.floor(index / 3) + 1) - 1);
    const backendTrackSlot = finite(prediction?.track_in_batch ?? reco.track_in_batch);
    const trackInLot = backendTrackSlot === null
      ? index % 3
      : Math.max(0, Math.trunc(backendTrackSlot) - 1);
    const points = cleanPath(object?.trajectory ?? prediction?.reconstructed_trajectory ?? reco.trajectory, true);
    const truthPoints = cleanPath(prediction?.truth_trajectory ?? reco.truth_trajectory, false);
    return {
      id: String(reco.particle_id ?? prediction?.particle_id ?? `gnn-${index + 1}`),
      name: `L${lot + 1}T${trackInLot + 1}`,
      color: GRADE_COLOR[grade],
      uiType: GRADE_ORDER.indexOf(grade),
      points,
      truthPoints,
      pt: finite(reco.pt_gev ?? prediction?.pt_gev),
      eta: finite(reco.eta ?? prediction?.eta),
      phi: finite(reco.phi ?? prediction?.phi),
      charge: finite(reco.charge ?? prediction?.charge),
      confidence,
      classification: grade,
      classificationLabel: GRADE_LABEL[grade],
      lot,
      trackInLot,
      prediction: prediction || {},
      reco,
      raw: object || {},
      source: "gnn",
    };
  }

  function previewTrackToUi(track, index) {
    const points = cleanPath(track?.hits, false);
    const type = String(track?.type || track?.track_class || "track_quality");
    const uiType = TYPE_INDEX[type] ?? index % TRACK_COLORS.length;
    return {
      id: String(track?.particle_id ?? index + 1),
      name: `Amostra ${index + 1}`,
      points,
      color: TRACK_COLORS[uiType],
      uiType,
      pt: finite(track?.pt_gev),
      eta: finite(track?.eta),
      phi: finite(track?.phi),
      charge: finite(track?.charge),
      raw: track || {},
      source: "trackml-preview",
    };
  }

  function eventSummary() {
    return REAL.simulation?.layout?.meta?.event_summaries?.[0] || REAL.preview?.event_summaries?.[0] || null;
  }

  function heatmapPayload(layer) {
    const points = REAL.simulation?.layout?.meta?.heatmap_points || {};
    return points[layer] && typeof points[layer] === "object" ? points[layer] : null;
  }

  function activeTrackmlLabel() {
    return REAL.status?.trackml_label || REAL.preview?.trackml_label || REAL.uploadStats?.active_filename || "Nenhum TrackML ativo";
  }

  function updateDatasetIdentity() {
    const label = activeTrackmlLabel();
    const manifest = REAL.status?.trackml_manifest || REAL.preview?.trackml_manifest || {};
    const ids = Array.isArray(manifest.event_ids) ? manifest.event_ids : (REAL.uploadStats?.events || []).map(item => item.event_id);
    const trainingDataset = document.getElementById("trainingDatasetLabel");
    const usesLibrary = (document.getElementById("trainingSource")?.value || "auto") === "auto" && REAL.status?.training_library?.available;
    const trainingLabel = usesLibrary ? `Biblioteca local · ${REAL.status.training_library.total_events} eventos` : label;
    if (trainingDataset) trainingDataset.value = trainingLabel;
    const eventSelect = document.getElementById("reconstructionEventSelect");
    if (eventSelect) {
      eventSelect.innerHTML = "";
      if (!ids.length) eventSelect.add(new Option("Nenhum TrackML ativo", "0"));
      ids.forEach((eventId, index) => eventSelect.add(new Option(`#${eventId} · TrackML`, String(index))));
      eventSelect.value = String(Math.min(REAL.activeEvent || 0, Math.max(0, ids.length - 1)));
      eventSelect.disabled = !ids.length;
    }
    const compatible = Boolean(REAL.status?.model_exists && REAL.status?.model_compatible);
    const modelLabel = compatible
      ? `${REAL.status.model_task || "EdgeGNN + MLP"} · memória compatível`
      : "Nenhum modelo compatível";
    const modelInput = document.getElementById("reconstructionModelLabel");
    if (modelInput) modelInput.value = modelLabel;
    setRuntimeStatus(
      "trainingRuntimeStatus",
      usesLibrary ? `Próximos eventos de treino: ${REAL.status.training_library.next_train_event_ids.join(", ")}.` : APP.trackmlReady ? `${label} pronto para treinamento.` : "Aguardando conjunto TrackML.",
      usesLibrary || APP.trackmlReady ? "ok" : ""
    );
    setRuntimeStatus(
      "reconstructionRuntimeStatus",
      !APP.trackmlReady ? "Carregue um conjunto TrackML para iniciar." : compatible ? `${label} e memória compatível prontos.` : `${label} ativo, mas falta um modelo GNN compatível.`,
      !APP.trackmlReady || !compatible ? "" : "ok"
    );
  }

  async function refreshStatus() {
    const [status, uploadStats] = await Promise.all([
      fetchJson("/ml/status"),
      fetchJson("/upload/stats").catch(() => null),
    ]);
    REAL.status = status;
    const library = status?.training_library;
    textContent("trainingLibraryStatus", library?.available
      ? `${library.total_events} eventos · ${library.counts.train} treino / ${library.counts.calibration} calibração / ${library.counts.validation} validação / ${library.counts.test} teste. ${library.trained_unique_events} eventos de treino utilizados. Avaliação fixa: ${library.active_calibration_events} + ${library.active_validation_events} eventos, 4 setores cada.`
      : library?.error || "Biblioteca indisponível; será usado o conjunto enviado.");
    REAL.uploadStats = uploadStats;
    APP.trackmlReady = Boolean(status?.trackml_manifest?.event_ids?.length || uploadStats?.total_events);
    document.querySelector('[data-source="gnn"]')?.classList.toggle("unavailable", !APP.gnnReady);
    updateDatasetIdentity();
    if (!APP.training.running && status?.last_training?.saved_metrics) {
      REAL.lastTraining = status.last_training;
      document.getElementById("saveMemoryButton")?.removeAttribute("disabled");
      showTrainingComparison(status.last_training);
      if (!APP.training.history.length && Array.isArray(status.last_training.history)) {
        APP.training.history = status.last_training.history;
        APP.training.max = status.last_training.epochs_requested || 20;
        const last = APP.training.history[APP.training.history.length - 1];
        if (last) applyTrainingRow(last);
        textContent("trainStatus", "CONCLUÍDO");
        textContent("trainingMetricsHeading", "Última época · candidato");
      }
    }
    return status;
  }

  async function loadPreview(force = false) {
    if (!APP.trackmlReady) return null;
    if (REAL.preview && !force) return REAL.preview;
    if (previewRequest) return previewRequest;
    const eventIndex = Number(document.getElementById("reconstructionEventSelect")?.value || REAL.activeEvent || 0);
    previewRequest = fetchJson(`/ml/preview?start_event=${eventIndex}&num_events=1&max_tracks=40`)
      .then(payload => {
        REAL.preview = payload;
        REAL.previewTracks = (payload.tracks || []).map(previewTrackToUi).filter(track => track.points.length > 1);
        textContent("reconstructionHitCount", payload.summary?.raw_hits ?? payload.event_summaries?.[0]?.n_hits ?? "N/D");
        textContent("reconstructionEdgeCount", payload.summary?.candidate_edges ?? "N/D");
        drawTrainingRuntime();
        updateEventCounters();
        return payload;
      })
      .finally(() => { previewRequest = null; });
    return previewRequest;
  }

  async function loadTrackmlSimulation(force = false, activate = true) {
    if (!APP.trackmlReady) {
      showSourceMode("trackml");
      return null;
    }
    if (REAL.simulation && !force) {
      if (activate && APP.view === "simulation") setDataSource("trackml");
      return REAL.simulation;
    }
    if (trackmlRequest) return trackmlRequest;
    setRuntimeStatus("trackmlUploadStatus", "Lendo coordenadas e preparando o evento TrackML...", "busy");
    const eventIndex = Number(document.getElementById("reconstructionEventSelect")?.value || REAL.activeEvent || 0);
    trackmlRequest = fetchJson("/simulate/", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start_event: eventIndex, num_events: 1 }),
    }).then(payload => {
      REAL.simulation = payload;
      trackmlTracks = (payload.data || []).map(traceToTrack).filter(track => track.points.length > 1);
      if (!trackmlTracks.length) throw new Error("O evento não produziu trajetórias TrackML válidas para exibição.");
      setRuntimeStatus("trackmlUploadStatus", `${trackmlTracks.length} trajetórias reais preparadas a partir de ${activeTrackmlLabel()}.`, "ok");
      if (activate && APP.view === "simulation") setDataSource("trackml");
      return payload;
    }).catch(error => {
      setRuntimeStatus("trackmlUploadStatus", errorMessage(error), "error");
      throw error;
    }).finally(() => { trackmlRequest = null; });
    return trackmlRequest;
  }

  async function loadResults(force = false) {
    if (REAL.results && !force) return REAL.results;
    if (resultsRequest) return resultsRequest;
    resultsRequest = fetchJson("/ml/results-history?limit=250")
      .then(payload => {
        REAL.results = payload;
        populateResultsFilters();
        drawResultsRuntime();
        return payload;
      })
      .catch(error => {
        REAL.results = { entries: [], summary: {}, error: errorMessage(error) };
        drawResultsRuntime();
        return REAL.results;
      })
      .finally(() => { resultsRequest = null; });
    return resultsRequest;
  }

  async function uploadTrackml(files) {
    const chosen = Array.from(files || []);
    if (!chosen.length) return;
    const csvNames = chosen.filter(file => file.name.toLowerCase().endsWith(".csv")).map(file => file.name.toLowerCase());
    const zips = chosen.filter(file => file.name.toLowerCase().endsWith(".zip"));
    if (!zips.length) {
      const kinds = ["hits", "cells", "particles", "truth"];
      const missing = kinds.filter(kind => !csvNames.some(name => name.endsWith(`-${kind}.csv`)));
      const prefixes = new Set(csvNames.map(name => name.replace(/-(hits|cells|particles|truth)\.csv$/i, "")));
      if (missing.length || prefixes.size !== 1 || csvNames.length !== 4) {
        setRuntimeStatus("trackmlUploadStatus", `Conjunto inválido: envie os quatro CSVs do mesmo evento (${kinds.join(", ")}) ou um ZIP.`, "error");
        return;
      }
    }
    const formData = new FormData();
    chosen.forEach(file => formData.append("file", file));
    setRuntimeStatus("trackmlUploadStatus", "Validando arquivos e manifesto TrackML...", "busy");
    try {
      const payload = await fetchJson("/upload/", { method: "POST", body: formData });
      REAL.simulation = null;
      REAL.preview = null;
      REAL.reconstruction = null;
      gnnTracks = [];
      APP.gnnReady = false;
      await refreshStatus();
      await loadPreview(true);
      setRuntimeStatus("trackmlUploadStatus", `${payload.active_filename || activeTrackmlLabel()} validado. Preparando visualização sob demanda.`, "ok");
      if (APP.view === "simulation") await loadTrackmlSimulation(true);
      closeWindow("sourceModal");
      toast("Conjunto TrackML validado com os quatro arquivos do mesmo evento.");
    } catch (error) {
      setRuntimeStatus("trackmlUploadStatus", errorMessage(error), "error");
    }
  }

  async function uploadMemories(files) {
    const chosen = Array.from(files || []);
    if (!chosen.length) return;
    const formData = new FormData();
    chosen.forEach(file => formData.append("memory_files", file));
    setRuntimeStatus("trainingRuntimeStatus", "Validando pacote de memórias GNN...", "busy");
    try {
      const payload = await fetchJson("/ml/upload-memory-bundle", { method: "POST", body: formData });
      await refreshStatus();
      setRuntimeStatus("trainingRuntimeStatus", `${payload.memory_count ?? chosen.length} memória(s) importada(s) e verificadas.`, "ok");
      toast("Memórias GNN importadas.");
    } catch (error) {
      setRuntimeStatus("trainingRuntimeStatus", errorMessage(error), "error");
    }
  }

  function bindUploads() {
    const fileInput = document.getElementById("trackmlFileInput");
    const dropZone = document.getElementById("trackmlDropZone");
    const loadButton = replaceInteractive("loadTrackmlMockButton", () => fileInput?.click());
    fileInput?.addEventListener("change", event => uploadTrackml(event.target.files));
    dropZone?.addEventListener("click", () => fileInput?.click());
    dropZone?.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") fileInput?.click();
    });
    ["dragenter", "dragover"].forEach(name => dropZone?.addEventListener(name, event => {
      event.preventDefault();
      dropZone.classList.add("dragging");
    }));
    ["dragleave", "drop"].forEach(name => dropZone?.addEventListener(name, event => {
      event.preventDefault();
      dropZone.classList.remove("dragging");
    }));
    dropZone?.addEventListener("drop", event => uploadTrackml(event.dataTransfer?.files));
    if (loadButton) loadButton.disabled = false;

    const memoryInput = document.getElementById("memoryFileInput");
    replaceInteractive("memoryMockButton", () => memoryInput?.click());
    memoryInput?.addEventListener("change", event => uploadMemories(event.target.files));
    replaceInteractive("saveMemoryButton", async event => {
      event.currentTarget.disabled = true;
      try {
        const payload = await fetchJson("/ml/save-memory", { method: "POST" });
        setRuntimeStatus("trainingRuntimeStatus", `Memória salva: ${payload.memory_label || payload.filename || "checkpoint registrado"}.`, "ok");
        await refreshStatus();
        toast("Memória deste treinamento salva.");
      } catch (error) {
        setRuntimeStatus("trainingRuntimeStatus", errorMessage(error), "error");
      } finally {
        event.currentTarget.disabled = false;
      }
    });
  }

  function currentSummary() {
    if (APP.source === "demo") {
      const hitCount = demoTracks.reduce((sum, track) => sum + track.points.length, 0);
      return { n_tracks_drawn: demoTracks.length, n_hits: hitCount, n_particles: demoTracks.length, n_events: 1, synthetic: true };
    }
    return eventSummary() || {};
  }

  function setStripValue(index, value) {
    const values = document.querySelectorAll(".stats-strip .strip-stat b");
    if (values[index]) values[index].textContent = value;
  }

  updateEventCounters = function updateEventCountersRuntime() {
    const summary = currentSummary();
    const count = eventTracks.length;
    const pixel = heatmapPayload("pixel");
    const strip = heatmapPayload("strip");
    const pixelCount = APP.source === "demo" ? null : finite(pixel?.raw_hit_count);
    const stripCount = APP.source === "demo" ? null : finite(strip?.raw_hit_count);
    const totalHits = finite(summary.n_hits) ?? eventTracks.reduce((sum, track) => sum + track.points.length, 0);
    textContent("statsTrackCount", formatInteger(count));
    textContent("statsPixelHits", pixelCount === null ? (APP.source === "demo" ? "sintético" : "N/D") : formatInteger(pixelCount));
    textContent("statsStripHits", stripCount === null ? (APP.source === "demo" ? "sintético" : "N/D") : formatInteger(stripCount));
    textContent("statsTotalHits", formatInteger(totalHits));
    textContent("statsParticleCount", formatInteger(summary.n_particles));
    textContent("statsEventCount", APP.source === "demo" ? "1" : formatInteger(REAL.uploadStats?.total_events ?? summary.n_events));
    textContent("statsMagneticField", REAL.simulation?.layout?.meta?.magnetic_field_t != null ? `${Number(REAL.simulation.layout.meta.magnetic_field_t).toFixed(1).replace(".", ",")} T` : "N/D");
    textContent("eventCountLabel", APP.source === "demo" ? "1" : formatInteger(REAL.uploadStats?.total_events ?? summary.n_events));
    const eventId = APP.source === "demo" ? "DEMO" : (summary.event_id || REAL.status?.trackml_manifest?.event_ids?.[REAL.activeEvent] || "N/D");
    textContent("eventIdLabel", APP.source === "demo" ? eventId : `#${eventId}`);
    textContent("eventSourceLabel", APP.source === "demo" ? "Demonstração sintética" : APP.source === "trackml" ? "Leitura TrackML" : "Reconstrução GNN");
    textContent("eventOriginLabel", APP.source === "demo" ? "IP sintético" : APP.source === "trackml" ? "TrackML truth" : "EdgeGNN + MLP");
    setStripValue(0, formatInteger(summary.n_particles));
    setStripValue(1, APP.source === "gnn" ? formatInteger(gnnTracks.length) : "N/D");
    setStripValue(2, "N/D");
    setStripValue(3, formatInteger(totalHits));
    const stripLabels = document.querySelectorAll(".stats-strip .strip-stat span");
    if (stripLabels[4]) stripLabels[4].textContent = "Fonte";
    setStripValue(4, APP.source === "demo" ? "SINTÉTICA" : APP.source === "trackml" ? "TRACKML" : "GNN");
    if (stripLabels[5]) stripLabels[5].textContent = "Status";
    setStripValue(5, APP.source === "gnn" && !gnnTracks.length ? "SEM DADOS" : "PRONTO");

    const layerText = APP.heatLayer === "pixel"
      ? `Pixel ${pixelCount === null ? "N/D" : formatInteger(pixelCount)}`
      : APP.heatLayer === "strip"
        ? `Strip ${stripCount === null ? "N/D" : formatInteger(stripCount)}`
        : `Pixel ${pixelCount === null ? "N/D" : formatInteger(pixelCount)} · Strip ${stripCount === null ? "N/D" : formatInteger(stripCount)}`;
    textContent("heatLayerSummary", APP.source === "demo" ? "Ocupação sintética das trajetórias demo" : layerText);

    updateTrackClassUi();
    updateSelectedTrackPanel(0);
    updateGnnStatistics();
  };

  tracksForSource = function tracksForSourceRuntime(source = APP.source) {
    if (source === "trackml") return trackmlTracks;
    if (source === "gnn") return gnnTracks;
    return demoTracks;
  };

  setDataSource = function setDataSourceRuntime(source) {
    if (source === "trackml" && !trackmlTracks.length) {
      loadTrackmlSimulation().catch(error => toast(errorMessage(error)));
      return false;
    }
    if (source === "gnn" && !gnnTracks.length) {
      showSourceMode("gnn");
      return false;
    }
    APP.source = source;
    eventTracks = tracksForSource(source);
    document.querySelectorAll(".source-button").forEach(button => button.classList.toggle("active", button.dataset.source === source));
    updateEventCounters();
    if (APP.view === "simulation") {
      postDetector("setTracks", { tracks: eventTracks, scale: 0.01, source, playing: APP.detectorControls.physics });

      const filters = Array.from(APP.activeTrackFilters);
      postDetector("setTrackFilters", { types: filters.length ? filters : [-1] });
    }
    drawActiveAnalytics();
    drawTrackerOccupancy3D();
    return true;
  };

  function bindSourceButtons() {
    document.querySelectorAll(".source-button").forEach(oldButton => {
      const button = oldButton.cloneNode(true);
      oldButton.replaceWith(button);
      button.addEventListener("click", async () => {
        const source = button.dataset.source;
        if (source === "demo") {
          showSourceMode("demo");
          return;
        }
        if (source === "trackml") {
          if (!APP.trackmlReady) showSourceMode("trackml");
          else {
            try { await loadTrackmlSimulation(); } catch (error) { toast(errorMessage(error)); }
          }
          return;
        }
        if (!APP.gnnReady) showSourceMode("gnn");
        else setDataSource("gnn");
      });
    });
  }

  function realHeatHits(layer) {
    const names = layer === "all" ? ["pixel", "strip"] : [layer];
    const hits = [];
    names.forEach(name => {
      const payload = heatmapPayload(name);
      if (!payload) return;
      const eta = Array.isArray(payload.eta) ? payload.eta : [];
      const phi = Array.isArray(payload.phi) ? payload.phi : [];
      const weights = Array.isArray(payload.weight) ? payload.weight : [];
      const length = Math.min(eta.length, phi.length);
      for (let index = 0; index < length; index += 1) {
        const etaValue = finite(eta[index]);
        const phiValue = finite(phi[index]);
        if (etaValue === null || phiValue === null) continue;
        if (etaValue < -3 || etaValue > 3 || phiValue < -Math.PI || phiValue > Math.PI) continue;
        hits.push({ eta: etaValue, phi: phiValue, weight: Math.max(0, finite(weights[index]) ?? 1), layer: name });
      }
    });
    return hits;
  }

  etaPhiHits = function etaPhiHitsRuntime(layer) {
    if (APP.source !== "demo" && REAL.simulation) return realHeatHits(layer);
    const hits = [];
    visibleEventTracks().forEach(track => track.points.forEach((pointValue, index) => {
      const fraction = index / Math.max(1, track.points.length - 1);
      const detectorLayer = fraction < 0.39 ? "pixel" : "strip";
      if (layer !== "all" && layer !== detectorLayer) return;
      const rho = Math.max(0.001, Math.hypot(pointValue[0], pointValue[1]));
      hits.push({ eta: clamp(Math.asinh(pointValue[2] / rho), -3, 3), phi: Math.atan2(pointValue[1], pointValue[0]), weight: 1, layer: detectorLayer });
    }));
    return hits;
  };

  drawEtaPhi = function drawEtaPhiRuntime() {
    const canvas = document.getElementById("etaPhiMini");
    const fit = clearCanvas(canvas);
    if (!fit) return;
    const { ctx, width, height } = fit;
    const cols = 128;
    const rows = 96;
    const left = 34;
    const top = 27;
    const right = 28;
    const bottom = 30;
    const plotW = Math.max(20, width - left - right);
    const plotH = Math.max(20, height - top - bottom);
    const bins = Array.from({ length: rows }, () => new Float64Array(cols));
    const hits = etaPhiHits(APP.heatLayer);
    hits.forEach(hit => {
      const col = clamp(Math.floor((hit.eta + 3) / 6 * cols), 0, cols - 1);
      const row = clamp(Math.floor((Math.PI - hit.phi) / (Math.PI * 2) * rows), 0, rows - 1);
      bins[row][col] += hit.weight;
    });
    const values = bins.flatMap(row => Array.from(row)).map(value => Math.log1p(value));
    const positive = values.filter(value => value > 0).sort((a, b) => a - b);
    const p98 = positive.length ? positive[Math.floor((positive.length - 1) * 0.98)] : 1;
    const cellW = plotW / cols;
    const cellH = plotH / rows;
    ctx.fillStyle = "rgba(1,7,15,.9)";
    ctx.fillRect(left, top, plotW, plotH);
    bins.forEach((row, rowIndex) => row.forEach((raw, colIndex) => {
      const logged = Math.log1p(raw);
      const normalized = clamp(logged / Math.max(p98, 1e-9), 0, 1);
      ctx.fillStyle = raw > 0 ? thermalColor(normalized, 1, 0.32 + normalized * 0.68) : "rgba(13,22,38,.56)";
      ctx.fillRect(left + colIndex * cellW + 0.12, top + rowIndex * cellH + 0.12, Math.max(0.35, cellW - 0.24), Math.max(0.35, cellH - 0.24));
    }));
    ctx.strokeStyle = "rgba(83,174,215,.42)";
    ctx.lineWidth = 0.7;
    ctx.strokeRect(left, top, plotW, plotH);
    ctx.strokeStyle = "rgba(96,157,188,.16)";
    for (let index = 1; index < 6; index += 1) {
      const x = left + index / 6 * plotW;
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + plotH); ctx.stroke();
    }
    for (let index = 1; index < 4; index += 1) {
      const y = top + index / 4 * plotH;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + plotW, y); ctx.stroke();
    }
    ctx.fillStyle = "rgba(150,181,197,.78)";
    ctx.font = "7px Cascadia Mono, monospace";
    [[-3, "−3"], [-2, "−2"], [-1, "−1"], [0, "0"], [1, "+1"], [2, "+2"], [3, "+3"]].forEach(([value, label]) => ctx.fillText(label, left + (value + 3) / 6 * plotW - 5, top + plotH + 11));
    ctx.fillText("η", left + plotW * 0.5, top + plotH + 23);
    ctx.fillText("+π", 9, top + 4);
    ctx.fillText("0", 14, top + plotH / 2 + 3);
    ctx.fillText("−π", 7, top + plotH);
    ctx.save(); ctx.translate(8, top + plotH * 0.58); ctx.rotate(-Math.PI / 2); ctx.fillText("φ", 0, 0); ctx.restore();
    const gradient = ctx.createLinearGradient(0, top + plotH, 0, top);
    for (let index = 0; index <= 10; index += 1) gradient.addColorStop(index / 10, thermalColor(index / 10));
    ctx.fillStyle = gradient; ctx.fillRect(width - 19, top, 6, plotH);
    ctx.strokeStyle = "rgba(128,186,211,.35)"; ctx.strokeRect(width - 19, top, 6, plotH);
    ctx.fillStyle = "rgba(150,181,197,.72)"; ctx.font = "6px Cascadia Mono, monospace";
    ctx.fillText("max", width - 28, top - 5); ctx.fillText("0", width - 11, top + plotH + 2);
    if (!hits.length) {
      ctx.fillStyle = "rgba(144,173,190,.78)";
      ctx.font = "9px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(APP.source === "demo" ? "Gere uma demonstração para preencher o mapa." : "Carregue a visualização TrackML para obter a ocupação η-φ.", left + plotW / 2, top + plotH / 2);
      ctx.textAlign = "left";
    }
    updateEventCounters();
  };

  drawCurvatureEnergyChart = function drawCurvatureEnergyChartRuntime(canvas) {
    const fit = clearCanvas(canvas);
    if (!fit) return;
    const { ctx, width, height } = fit;
    const left = 34, right = 9, top = 17, bottom = 23;
    const plotW = width - left - right, plotH = height - top - bottom;
    const samples = visibleEventTracks().map(track => ({ curvature: trackCurvature(track), pt: finite(track.pt), color: track.color })).filter(item => item.curvature && item.pt !== null && item.pt > 0).slice(0, 80);
    if (!samples.length) {
      drawAxes(ctx, width, height, "curvatura κ (rad/m)", "pT (GeV)");
      ctx.fillStyle = "#7894a5"; ctx.font = "8px Segoe UI, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("pT não disponível para as trajetórias desta origem.", width / 2, height / 2); ctx.textAlign = "left";
      return;
    }
    const curvatureValues = samples.map(item => item.curvature).sort((a, b) => a - b);
    const ptValues = samples.map(item => item.pt).sort((a, b) => a - b);
    const xMax = Math.max(0.2, curvatureValues[Math.floor((curvatureValues.length - 1) * 0.96)] || 1);
    const yMax = Math.max(10, ptValues[Math.floor((ptValues.length - 1) * 0.96)] || 10);
    drawGrid(ctx, width, height, left);
    ctx.strokeStyle = "rgba(113,188,221,.48)"; ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, top + plotH); ctx.lineTo(left + plotW, top + plotH); ctx.stroke();
    samples.forEach(item => {
      if (item.curvature > xMax * 1.08 || item.pt > yMax * 1.08) return;
      point(ctx, left + clamp(item.curvature / xMax, 0, 1) * plotW, top + plotH - clamp(item.pt / yMax, 0, 1) * plotH, 1.7, item.color, 4, 0.9);
    });
    ctx.fillStyle = "#8ea8b7"; ctx.font = "7px Cascadia Mono, monospace";
    ctx.fillText("pT (GeV)", 4, 9); ctx.fillText("curvatura κ (rad/m)", Math.max(left, width - 105), height - 8);
  };

  drawGnnConfidenceChart = function drawGnnConfidenceChartRuntime(canvas) {
    const fit = clearCanvas(canvas);
    if (!fit) return;
    const { ctx, width, height } = fit;
    const left = 25, bottom = 20, top = 14, plotH = height - top - bottom;
    const values = new Array(10).fill(0);
    gnnTracks.forEach(track => {
      if (track.confidence === null) return;
      values[clamp(Math.floor(track.confidence * 10), 0, 9)] += 1;
    });
    const maximum = Math.max(1, ...values), bar = (width - left - 11) / values.length;
    ctx.strokeStyle = "rgba(72,151,189,.2)"; ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, height - bottom); ctx.lineTo(width - 7, height - bottom); ctx.stroke();
    values.forEach((value, index) => {
      const heightValue = value / maximum * plotH;
      const grade = normalizeGrade("", (index + 0.5) / 10);
      ctx.fillStyle = GRADE_COLOR[grade]; ctx.globalAlpha = value ? 0.85 : 0.15;
      ctx.fillRect(left + index * bar + 1, height - bottom - heightValue, Math.max(2, bar - 2), heightValue);
    });
    ctx.globalAlpha = 1; ctx.fillStyle = "rgba(137,165,181,.72)"; ctx.font = "7px Cascadia Mono, monospace";
    ctx.fillText(gnnTracks.length ? "confianças reais da reconstrução" : "nenhuma reconstrução carregada", left, 9);
    ctx.fillText("0%", left, height - 6); ctx.fillText("100%", width - 30, height - 6);
  };

  function meanMetric(key) {
    const values = gnnTracks.map(track => ratio(track.prediction?.[key] ?? track.reco?.[key])).filter(value => value !== null);
    return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  }

  function updateGnnStatistics() {
    const confidenceValues = gnnTracks.map(track => track.confidence).filter(value => value !== null);
    const confidence = confidenceValues.length ? confidenceValues.reduce((sum, value) => sum + value, 0) / confidenceValues.length : null;
    const lots = new Set(gnnTracks.map(track => track.lot));
    textContent("statsGnnConfidence", formatRatio(confidence));
    textContent("statsGnnError", confidence === null ? "N/D" : formatRatio(1 - confidence));
    textContent("statsGnnVisualLots", formatInteger(lots.size));
    textContent("statsGnnProcessedLots", formatInteger(REAL.reconstruction?.graph_coverage?.sectors));
    textContent("statsGnnPurity", formatRatio(meanMetric("purity")));
    textContent("statsGnnEfficiency", formatRatio(REAL.reconstruction?.reconstruction_metrics?.efficiency_event));
  }

  function sampleForTraining() {
    return REAL.trainingSample || REAL.preview?.global_graph_sample || null;
  }

  function normalizedSamplePoints(hits, span = 1) {
    const points = (hits || []).map(hit => ({ hit, point: rawPoint(hit) })).filter(item => item.point);
    if (!points.length) return [];
    const xs = points.map(item => item.point[0]);
    const ys = points.map(item => item.point[1]);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const rangeX = Math.max(1, maxX - minX), rangeY = Math.max(1, maxY - minY);
    return points.map(item => ({
      ...item,
      nx: ((item.point[0] - minX) / rangeX - 0.5) * span,
      ny: ((item.point[1] - minY) / rangeY - 0.5) * span,
    }));
  }

  function emptyCanvasMessage(canvas, message) {
    const fit = clearCanvas(canvas);
    if (!fit) return null;
    const { ctx, width, height } = fit;
    ctx.fillStyle = "rgba(126,155,172,.78)";
    ctx.font = "8px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(message, width / 2, height / 2);
    ctx.textAlign = "left";
    return fit;
  }

  function drawTrainingHitsRuntime() {
    const canvas = document.getElementById("trainHits");
    const sample = sampleForTraining();
    const normalized = normalizedSamplePoints(sample?.hits);
    if (!normalized.length) return emptyCanvasMessage(canvas, "Carregue TrackML para ler os nós.");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    normalized.slice(0, 320).forEach((item, index) => {
      const x = width * (0.5 + item.nx * 0.8), y = height * (0.5 - item.ny * 0.8);
      point(ctx, x, y, 1.5, TRACK_COLORS[index % TRACK_COLORS.length], 4, 0.88);
    });
    ctx.fillStyle = "#7795a7"; ctx.font = "7px Cascadia Mono, monospace";
    ctx.fillText(`${sample.hits.length.toLocaleString("pt-BR")} hits da amostra visual`, 6, height - 6);
  }

  function drawTrainingGraphRuntime() {
    const canvas = document.getElementById("trainGraph");
    const sample = sampleForTraining();
    const normalized = normalizedSamplePoints(sample?.hits);
    if (!normalized.length) return emptyCanvasMessage(canvas, "Aguardando grafo real.");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    const byIndex = new Map(normalized.map((item, index) => [Number(item.hit.index ?? index), item]));
    (sample.edges || []).slice(0, 280).forEach(edge => {
      const from = byIndex.get(Number(edge.src)), to = byIndex.get(Number(edge.dst));
      if (!from || !to) return;
      const a = [width * (0.5 + from.nx * 0.8), height * (0.5 - from.ny * 0.8)];
      const b = [width * (0.5 + to.nx * 0.8), height * (0.5 - to.ny * 0.8)];
      const score = ratio(edge.score);
      const color = score === null ? (Number(edge.label) === 1 ? "rgba(32,245,139,.42)" : "rgba(107,139,157,.2)") : GRADE_COLOR[normalizeGrade(edge.grade, score)];
      linePath(ctx, [a, b], color, score === null ? 0 : 3, score === null ? 0.55 : 0.85);
    });
    normalized.slice(0, 320).forEach(item => point(ctx, width * (0.5 + item.nx * 0.8), height * (0.5 - item.ny * 0.8), 1.35, "#00d9ff", 3, 0.78));
    ctx.fillStyle = "#7795a7"; ctx.font = "7px Cascadia Mono, monospace";
    ctx.fillText(`${(sample.edges || []).length.toLocaleString("pt-BR")} arestas reais exibíveis`, 6, height - 6);
  }

  function drawTrainingNetworkRuntime() {
    const canvas = document.getElementById("trainNetwork");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    const columns = [4, 6, 6, 6, 4, 2];
    const names = ["nós", "MP1", "MP2", "MP3", "MLP", "p(e)"];
    const progress = APP.training.max ? clamp(APP.training.epoch / APP.training.max, 0, 1) : 0;
    const positions = columns.map((count, column) => Array.from({ length: count }, (_, row) => [18 + column / (columns.length - 1) * (width - 36), 17 + (row + 1) / (count + 1) * (height - 37)]));
    for (let column = 0; column < positions.length - 1; column += 1) {
      positions[column].forEach(from => positions[column + 1].forEach(to => linePath(ctx, [from, to], "rgba(70,145,181,.17)", 0, 0.45)));
    }
    positions.forEach((column, columnIndex) => column.forEach((position, rowIndex) => {
      const active = APP.training.running && ((columnIndex + rowIndex + Math.floor(progress * 40)) % 4 === 0);
      point(ctx, position[0], position[1], active ? 2.8 : 2.1, active ? "#ffd21f" : (columnIndex === positions.length - 1 ? "#20f58b" : "#00d9ff"), active ? 10 : 4, 0.9);
    }));
    ctx.fillStyle = "#7895a6"; ctx.font = "6px Cascadia Mono, monospace"; ctx.textAlign = "center";
    names.forEach((name, index) => ctx.fillText(name, positions[index][0][0], height - 5)); ctx.textAlign = "left";
  }

  function drawTrainingTracksRuntime() {
    const canvas = document.getElementById("trainTracks");
    const tracks = (REAL.previewTracks || []).slice(0, 3);
    if (!tracks.length) return emptyCanvasMessage(canvas, "Aguardando trajetórias TrackML.");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    const allPoints = tracks.flatMap(track => track.points);
    const maxR = Math.max(1, ...allPoints.map(pointValue => Math.hypot(pointValue[0], pointValue[1])));
    tracks.forEach((track, trackIndex) => {
      const projected = track.points.map(pointValue => [width / 2 + pointValue[0] / maxR * width * 0.42, height / 2 - pointValue[1] / maxR * height * 0.42]);
      linePath(ctx, projected, track.color, 7, 1.35);
      projected.forEach(pointValue => point(ctx, pointValue[0], pointValue[1], 1.45, track.color, 4, 0.95));
      ctx.fillStyle = track.color; ctx.font = "6px Cascadia Mono, monospace"; ctx.fillText(`T${trackIndex + 1}`, 6, 10 + trackIndex * 9);
    });
    ctx.fillStyle = "#7795a7"; ctx.font = "6px Cascadia Mono, monospace"; ctx.fillText("3 amostras reais; não são lotes de treino", 6, height - 5);
  }

  drawLossChart = function drawLossChartRuntime() {
    const canvas = document.getElementById("lossChart");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    drawGrid(ctx, width, height, 42);
    drawAxes(ctx, width, height, "época", "loss");
    const history = APP.training.history || [];
    if (!history.length) {
      ctx.fillStyle = "#7894a5"; ctx.font = "9px Segoe UI, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("As curvas aparecerão com os valores reais emitidos a cada época.", width / 2, height / 2); ctx.textAlign = "left";
      return;
    }
    const losses = history.flatMap(row => [finite(row.train_loss), finite(row.val_loss)]).filter(value => value !== null);
    const maximum = Math.max(1e-6, ...losses), minimum = Math.min(0, ...losses);
    const plot = (key, color) => {
      const values = history.map(row => finite(row[key]));
      const points = values.map((value, index) => value === null ? null : [42 + index / Math.max(1, values.length - 1) * (width - 66), height - 34 - (value - minimum) / Math.max(1e-6, maximum - minimum) * (height - 66)]).filter(Boolean);
      if (points.length > 1) linePath(ctx, points, color, 8, 1.7);
      points.forEach(item => point(ctx, item[0], item[1], 1.8, color, 4));
    };
    plot("train_loss", "#00d9ff");
    plot("val_loss", "#ff8a24");
    ctx.fillStyle = "#00d9ff"; ctx.font = "8px Segoe UI, sans-serif"; ctx.fillText("treino", 48, 18);
    ctx.fillStyle = "#ff8a24"; ctx.fillText("validação", 98, 18);
  };

  function drawTrainingRuntime() {
    drawTrainingHitsRuntime();
    drawTrainingGraphRuntime();
    drawTrainingNetworkRuntime();
    drawTrainingTracksRuntime();
    drawLossChart();
  }

  updateTraining = function updateTrainingRuntime(now = performance.now()) {
    if (now - (APP.training.lastDraw || 0) < 240) return;
    APP.training.lastDraw = now;
    drawTrainingRuntime();
  };

  function applyTrainingRow(row) {
    if (!row || typeof row !== "object") return;
    const epoch = Number(row.run_epoch || APP.training.history.length + 1);
    const totalEpoch = Number(row.epoch || epoch);
    const existing = APP.training.history.findIndex(item => Number(item.epoch) === totalEpoch);
    if (existing >= 0) APP.training.history[existing] = row;
    else APP.training.history.push(row);
    APP.training.epoch = epoch;
    textContent("epochLabel", `Época ${epoch} / ${APP.training.max}`);
    textContent("trainLoss", formatNumber(row.train_loss, 5));
    textContent("valLoss", formatNumber(row.val_loss, 5));
    textContent("trainAuc", formatRatio(row.val_f1));
    textContent("trainPrecision", formatRatio(row.val_precision));
    textContent("trainRecall", formatRatio(row.val_recall));
    textContent("trainAveragePrecision", formatRatio(row.val_average_precision));
    textContent("trainLearningRate", formatNumber(row.learning_rate, 6));
    textContent("trainEff", formatRatio(row.val_balanced_accuracy));
    textContent("trainEta", String(APP.training.history.length));
    drawTrainingRuntime();
  }

  function showTrainingComparison(payload) {
    const baseline = payload?.baseline_metrics || {};
    const saved = payload?.saved_metrics || {};
    [["F1", "f1"], ["Precision", "precision"], ["Recall", "recall"]].forEach(([id, key]) => {
      textContent(`trainingCompare${id}`, `${formatRatio(baseline[key])} → ${formatRatio(saved[key])}`);
    });
    textContent("trainingPromotion", payload?.promotion_status === "improved" ? "Melhorado" : payload?.promotion_status === "retained" ? "Anterior mantido" : "Em avaliação");
    textContent("trainingValidationNote", payload?.validation_note || payload?.split_audit?.note || "Validação interna em partículas reservadas; não é teste em outro evento.");
  }

  function stopTrainingUi(status, state = "") {
    APP.training.running = false;
    const button = document.getElementById("trainButton");
    if (button) { button.disabled = false; button.textContent = "Iniciar"; }
    const reset = document.getElementById("resetTrainButton");
    if (reset) reset.disabled = false;
    textContent("trainStatus", status);
    document.getElementById("trainStatus")?.setAttribute("class", state === "error" ? "red" : state === "ok" ? "green" : "cyan");
  }

  function startTraining() {
    const source = document.getElementById("trainingSource")?.value || "auto";
    if (!APP.trackmlReady && !(source === "auto" && REAL.status?.training_library?.available)) {
      setRuntimeStatus("trainingRuntimeStatus", "Carregue os quatro arquivos TrackML antes de treinar.", "error");
      showSourceMode("trackml");
      return;
    }
    if (APP.training.running) return;
    const epochs = clamp(Number(document.getElementById("epochInput")?.value || 20), 1, 500);
    const maxEvents = clamp(Number(document.getElementById("trainingEventLimit")?.value || 4), 1, 100);
    APP.training.running = true;
    APP.training.max = epochs;
    APP.training.epoch = 0;
    APP.training.history = [];
    ["trainPrecision", "trainRecall", "trainAveragePrecision", "trainLearningRate", "trainingCompareF1", "trainingComparePrecision", "trainingCompareRecall", "trainingPromotion"].forEach(id => textContent(id, "N/D"));
    textContent("epochLabel", `Época 0 / ${epochs}`);
    textContent("trainLoss", "N/D"); textContent("valLoss", "N/D"); textContent("trainAuc", "N/D"); textContent("trainEff", "N/D"); textContent("trainEta", "0");
    textContent("trainStatus", "PREPARANDO");
    textContent("trainingMetricsHeading", "Candidato · ao vivo");
    setRuntimeStatus("trainingRuntimeStatus", "Construindo grafos e separando a validação sem usar truth na seleção...", "busy");
    const button = document.getElementById("trainButton");
    const reset = document.getElementById("resetTrainButton");
    if (button) { button.disabled = true; button.textContent = "Treinando..."; }
    if (reset) reset.disabled = true;
    document.getElementById("saveMemoryButton")?.setAttribute("disabled", "");
    trainStream?.close();
    trainStream = new EventSource(`/ml/train/stream?epochs=${epochs}&max_events=${maxEvents}&source=${encodeURIComponent(source)}`);
    trainStream.addEventListener("preparing", event => {
      const payload = JSON.parse(event.data);
      const labels = { train: "treino", calibration: "calibração", validation: "validação" };
      setRuntimeStatus("trainingRuntimeStatus", `Preparando ${payload.current}/${payload.total}: evento ${payload.event_id} · ${labels[payload.partition] || payload.partition}.`, "busy");
    });
    trainStream.addEventListener("training_start", event => {
      const payload = JSON.parse(event.data);
      REAL.trainingSample = payload.sample || REAL.trainingSample;
      showTrainingComparison(payload);
      setRuntimeStatus("trainingRuntimeStatus", `${formatInteger(payload.num_graphs)} setores reais · ${formatInteger(payload.num_edges_trainable)} arestas treináveis.`, "busy");
      textContent("trainStatus", "TREINANDO");
      drawTrainingRuntime();
    });
    trainStream.addEventListener("batch", event => {
      const payload = JSON.parse(event.data);
      if (payload.sample_prediction) REAL.trainingSample = payload.sample_prediction;
      if (finite(payload.loss) !== null) textContent("trainLoss", formatNumber(payload.loss, 5));
    });
    trainStream.addEventListener("epoch", event => {
      const payload = JSON.parse(event.data);
      applyTrainingRow({ ...(payload.row || payload), run_epoch: payload.epoch });
      if (payload.sample_prediction) REAL.trainingSample = payload.sample_prediction;
    });
    trainStream.addEventListener("done", async event => {
      const payload = JSON.parse(event.data);
      trainStream?.close(); trainStream = null;
      REAL.lastTraining = payload;
      if (Array.isArray(payload.history)) {
        APP.training.history = payload.history;
        const last = payload.history[payload.history.length - 1];
        if (last) applyTrainingRow({ ...last, run_epoch: payload.epochs_run ?? payload.history.length });
      }
      stopTrainingUi("CONCLUÍDO", "ok");
      textContent("trainingMetricsHeading", "Última época · candidato");
      const save = document.getElementById("saveMemoryButton"); if (save) save.disabled = false;
      await Promise.all([refreshStatus(), loadResults(true)]);
      showTrainingComparison(payload);
      const decision = payload.model_promoted ? "Modelo melhorado e salvo" : "Modelo anterior mantido";
      setRuntimeStatus("trainingRuntimeStatus", `${decision}. ${formatInteger(payload.epochs_run)} época(s) executada(s). A memória será retomada no próximo treino.`, "ok");
    });
    trainStream.addEventListener("train_error", event => {
      let payload = {};
      try { payload = JSON.parse(event.data); } catch (_error) { payload = { error: "Falha no fluxo de treinamento." }; }
      trainStream?.close(); trainStream = null;
      stopTrainingUi("ERRO", "error");
      setRuntimeStatus("trainingRuntimeStatus", payload.error || "Falha no treinamento.", "error");
    });
    trainStream.onerror = () => {
      if (!APP.training.running) return;
      trainStream?.close(); trainStream = null;
      stopTrainingUi("CONEXÃO INTERROMPIDA", "error");
      setRuntimeStatus("trainingRuntimeStatus", "A conexão com o treinamento foi interrompida. Verifique o terminal; o backend pode ainda estar concluindo a época atual.", "error");
    };
  }

  function bindTraining() {
    document.getElementById("trainingSource")?.addEventListener("change", updateDatasetIdentity);
    replaceInteractive("trainButton", startTraining);
    replaceInteractive("resetTrainButton", () => {
      if (APP.training.running) return;
      APP.training.history = [];
      APP.training.epoch = 0;
      textContent("epochLabel", `Época 0 / ${document.getElementById("epochInput")?.value || 20}`);
      textContent("trainLoss", "N/D"); textContent("valLoss", "N/D"); textContent("trainAuc", "N/D"); textContent("trainEff", "N/D"); textContent("trainEta", "0");
      textContent("trainStatus", "PRONTO");
      ["trainPrecision", "trainRecall", "trainAveragePrecision", "trainLearningRate", "trainingCompareF1", "trainingComparePrecision", "trainingCompareRecall", "trainingPromotion"].forEach(id => textContent(id, "N/D"));
      drawTrainingRuntime();
    });
  }

  function populateSelectorPair(lotSelect, trackSelect, preferredIndex = 0) {
    if (!lotSelect || !trackSelect) return;
    const lots = [...new Set(gnnTracks.map(track => track.lot))].sort((a, b) => a - b);
    const preferredTrack = gnnTracks[preferredIndex] || null;
    const selectedLot = lots.includes(Number(lotSelect.value)) ? Number(lotSelect.value) : (preferredTrack?.lot ?? lots[0] ?? 0);
    lotSelect.innerHTML = "";
    if (!lots.length) lotSelect.add(new Option("Nenhum lote reconstruído", "0"));
    lots.forEach(lot => lotSelect.add(new Option(`Lote ${lot + 1}`, String(lot))));
    lotSelect.value = String(selectedLot);
    lotSelect.disabled = !lots.length;
    const tracks = gnnTracks.map((track, index) => ({ track, index })).filter(item => item.track.lot === selectedLot);
    trackSelect.innerHTML = "";
    if (!tracks.length) trackSelect.add(new Option("Nenhuma trajetória", "0"));
    tracks.forEach(item => trackSelect.add(new Option(`${item.track.name} · ${item.track.classificationLabel} · ${formatRatio(item.track.confidence)}`, String(item.index))));
    const candidate = tracks.some(item => item.index === preferredIndex) ? preferredIndex : tracks[0]?.index ?? 0;
    trackSelect.value = String(candidate);
    trackSelect.disabled = !tracks.length;
  }

  function populateAllSelectors(preferredIndex = 0) {
    SELECTOR_PAIRS.forEach(([lotId, trackId]) => populateSelectorPair(document.getElementById(lotId), document.getElementById(trackId), preferredIndex));
  }

  function changeSelectorLot(lotId, trackId, callback) {
    populateSelectorPair(document.getElementById(lotId), document.getElementById(trackId), 0);
    callback?.();
  }

  function cloneSelector(id) {
    const oldSelect = document.getElementById(id);
    if (!oldSelect) return null;
    const select = oldSelect.cloneNode(true);
    oldSelect.replaceWith(select);
    return select;
  }

  function matchTrajectories(truth, reco, truthIds = [], recoIds = [], toleranceCm = 0.8) {
    const available = new Set(truth.map((_point, index) => index));
    const matches = [];
    const wrong = [];
    const useIds = truthIds.length === truth.length && recoIds.length === reco.length;
    reco.forEach((pointValue, recoIndex) => {
      let bestIndex = -1;
      let bestDistance = Infinity;
      available.forEach(truthIndex => {
        if (useIds && String(truthIds[truthIndex]) !== String(recoIds[recoIndex])) return;
        const candidate = distance3(pointValue, truth[truthIndex]);
        if (candidate < bestDistance) { bestDistance = candidate; bestIndex = truthIndex; }
      });
      if (bestIndex >= 0 && (useIds || bestDistance <= toleranceCm)) {
        available.delete(bestIndex);
        matches.push({ truthIndex: bestIndex, recoIndex, distance: bestDistance });
      } else {
        wrong.push({ recoIndex, point: pointValue, distance: Number.isFinite(bestDistance) ? bestDistance : null });
      }
    });
    const missing = [...available].map(truthIndex => ({ truthIndex, point: truth[truthIndex] }));
    const meanError = matches.length ? matches.reduce((sum, item) => sum + item.distance, 0) / matches.length : null;
    return { matches, wrong, missing, meanError, tp: matches.length, fp: wrong.length, fn: missing.length };
  }

  trajectory3D = function trajectory3DRuntime(index = 0) {
    const track = gnnTracks[index];
    if (!track) return { truth: [], reco: [], truthRaw: [], recoRaw: [], matches: [], correct: [], wrong: [], missing: [], meanError: null, scaleCm: 1, track: null, tp: 0, fp: 0, fn: 0 };
    const truthRaw = cleanPath(track.truthPoints, false);
    const recoRaw = cleanPath(track.points, true);
    const comparison = matchTrajectories(truthRaw, recoRaw, track.prediction?.truth_hit_ids || [], track.prediction?.reconstructed_hit_ids || []);
    const all = [...truthRaw, ...recoRaw];
    const extent = Math.max(10, ...all.flatMap(pointValue => pointValue.map(value => Math.abs(value))));
    const scaleCm = extent / 6.4;
    const transform = pointValue => pointValue.map(value => value / scaleCm);
    const truth = truthRaw.map(transform);
    const reco = recoRaw.map(transform);
    return {
      truth,
      reco,
      truthRaw,
      recoRaw,
      correct: comparison.matches.map(item => truth[item.truthIndex]),
      correctReco: comparison.matches.map(item => reco[item.recoIndex]),
      wrong: comparison.wrong.map(item => reco[item.recoIndex]),
      missing: comparison.missing.map(item => truth[item.truthIndex]),
      matches: comparison.matches,
      meanError: comparison.meanError,
      tp: comparison.tp,
      fp: comparison.fp,
      fn: comparison.fn,
      scaleCm,
      track,
    };
  };

  validationVariant = function validationVariantRuntime(index) {
    return trajectory3D(index);
  };

  function drawScientificAxes(ctx, width, height, camera, scaleCm = null) {
    drawPerspectiveGrid(ctx, width, height, camera);
    ctx.fillStyle = "rgba(146,179,196,.82)";
    ctx.font = "8px Cascadia Mono, monospace";
    const labelX = width > 700 ? Math.max(330, width * 0.38) : 12;
    ctx.fillText("coordenadas físicas X, Y, Z", labelX, 18);
    if (scaleCm !== null) ctx.fillText(`1 divisão visual ≈ ${scaleCm.toFixed(scaleCm >= 10 ? 0 : 1).replace(".", ",")} cm`, labelX, 31);
  }

  drawReconstruction = function drawReconstructionRuntime() {
    const canvas = document.getElementById("reconCanvas");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    const indices = APP.reconMultiMode ? [...APP.reconSelected].filter(index => gnnTracks[index]) : [APP.reconIndex].filter(index => gnnTracks[index]);
    if (!indices.length) {
      drawScientificAxes(ctx, width, height, APP.reconCamera, null);
      ctx.fillStyle = "#7894a5"; ctx.font = "9px Segoe UI, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("Reconstrua um evento para inspecionar trajetórias GNN reais.", width / 2, height / 2); ctx.textAlign = "left";
      return;
    }
    const commonScale = Math.max(...indices.map(index => trajectory3D(index).scaleCm));
    drawScientificAxes(ctx, width, height, APP.reconCamera, commonScale);
    indices.forEach(sourceIndex => {
      const data = trajectory3D(sourceIndex);
      const truth = data.truthRaw.map(pointValue => project3(pointValue.map(value => value / commonScale), APP.reconCamera, width, height));
      const reco = data.recoRaw.map(pointValue => project3(pointValue.map(value => value / commonScale), APP.reconCamera, width, height));
      const color = data.track?.color || "#00d9ff";
      if (truth.length > 1) {
        ctx.save(); ctx.setLineDash([5, 5]); linePath(ctx, truth, "rgba(255,255,255,.62)", 4, 1); ctx.restore();
      }
      if (reco.length > 1) linePath(ctx, reco, color, 14, 2.1);
      reco.forEach(pointValue => point(ctx, pointValue[0], pointValue[1], 2.4, color, 8, 1));
    });
    ctx.fillStyle = "rgba(139,171,187,.78)"; ctx.font = "8px Cascadia Mono, monospace";
    ctx.fillText(`LOTE ${(gnnTracks[APP.reconIndex]?.lot ?? 0) + 1} · ${indices.length} TRAJETÓRIA(S) · COORDENADAS EM CM`, 12, height - 12);
    ctx.fillStyle = "#fff"; ctx.fillText("TRACKML", width - 124, 17); ctx.fillStyle = "#00d9ff"; ctx.fillText("GNN", width - 54, 17);
  };

  drawValidation = function drawValidationRuntime() {
    const canvas = document.getElementById("validationCanvas");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    const data = trajectory3D(validationIndex);
    drawScientificAxes(ctx, width, height, APP.validation, data.track ? data.scaleCm : null);
    if (!data.track) {
      ctx.fillStyle = "#7894a5"; ctx.font = "10px Segoe UI, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("Nenhuma reconstrução GNN disponível para validação.", width / 2, height / 2); ctx.textAlign = "left";
      return;
    }
    const layers = APP.validation.layers;
    const truth = data.truth.map(pointValue => project3(pointValue, APP.validation, width, height));
    const reco = data.reco.map(pointValue => project3(pointValue, APP.validation, width, height));
    if (layers.truth && truth.length > 1) linePath(ctx, truth, "rgba(255,255,255,.9)", 9, 1.3);
    if (layers.reco && reco.length > 1) linePath(ctx, reco, "#00d9ff", 13, 2.1);
    if (layers.correct) data.correct.forEach(pointValue => {
      const projected = project3(pointValue, APP.validation, width, height); point(ctx, projected[0], projected[1], 3.2, "#20f58b", 10);
    });
    if (layers.missing) data.missing.forEach(pointValue => {
      const projected = project3(pointValue, APP.validation, width, height); point(ctx, projected[0], projected[1], 4, "#9b214f", 12);
    });
    if (layers.wrong) data.wrong.forEach(pointValue => {
      const projected = project3(pointValue, APP.validation, width, height); point(ctx, projected[0], projected[1], 4, "#ff3b64", 13);
    });
    ctx.fillStyle = "rgba(125,158,175,.68)"; ctx.font = "9px Cascadia Mono, monospace";
    ctx.fillText("TrackML e GNN em coordenadas físicas X/Y/Z, sem inversão de eixos", Math.max(220, width * 0.3), 96);
  };

  function selectedTrackIndex(trackSelectId) {
    const value = Number(document.getElementById(trackSelectId)?.value);
    return Number.isFinite(value) ? value : 0;
  }

  selectedIndex = function selectedIndexRuntime(_lotSelect, trackSelect) {
    const value = Number(trackSelect?.value);
    return Number.isFinite(value) ? value : 0;
  };

  function updateReconstructionPanel(showInDetector = true) {
    const trackMetrics = REAL.reconstruction?.trackml_metrics;
    textContent("reconTrackmlScore", formatNumber(trackMetrics?.trackml_score, 5));
    textContent("reconTrackPrecision", formatRatio(trackMetrics?.track_precision));
    textContent("reconTrackEfficiency", formatRatio(trackMetrics?.efficiency_event));
    textContent("reconTrackF1", formatRatio(trackMetrics?.track_f1));
    textContent("reconTrackFake", formatRatio(trackMetrics?.fake_rate));
    textContent("reconHitConflicts", formatInteger(trackMetrics?.conflicting_claims));
    textContent("reconEventEfficiency", formatRatio(REAL.reconstruction?.reconstruction_metrics?.efficiency_event));
    textContent("reconGraphEfficiency", formatRatio(REAL.reconstruction?.reconstruction_metrics?.efficiency_graph));
    APP.reconIndex = selectedTrackIndex("reconTrackSelect");
    const track = gnnTracks[APP.reconIndex];
    if (!track) {
      ["reconParticleId", "reconHits", "reconEdges", "reconConfidence", "reconMeanConfidence", "reconPurity", "reconF1", "reconClass", "reconGraphHits", "reconParticleCoverage", "reconTruthCoverage", "reconCandidateRecall", "reconMemoryCount"].forEach(id => textContent(id, "N/D"));
      textContent("reconLotSummary", "Nenhuma reconstrução");
      drawReconstruction();
      return;
    }
    if (APP.reconMultiMode && showInDetector) {
      if (APP.reconSelected.has(APP.reconIndex)) APP.reconSelected.delete(APP.reconIndex);
      else APP.reconSelected.add(APP.reconIndex);
      if (!APP.reconSelected.size) APP.reconSelected.add(APP.reconIndex);
    } else if (!APP.reconMultiMode) {
      APP.reconSelected = new Set([APP.reconIndex]);
    }
    const lotTracks = gnnTracks.filter(item => item.lot === track.lot);
    const hitsInLot = lotTracks.reduce((sum, item) => sum + item.points.length, 0);
    const candidateEdges = finite(track.prediction?.candidate_edge_count);
    const acceptedEdges = Math.max(0, track.points.length - 1);
    textContent("reconLotSummary", `${lotTracks.length} trajetórias · ${formatInteger(hitsInLot)} hits reconstruídos`);
    textContent("reconParticleId", track.id);
    textContent("reconHits", `${formatInteger(track.points.length)} / ${formatInteger(track.truthPoints.length)}`);
    textContent("reconEdges", candidateEdges === null ? formatInteger(acceptedEdges) : `${formatInteger(acceptedEdges)} / ${formatInteger(candidateEdges)}`);
    textContent("reconConfidence", formatRatio(track.confidence));
    const meanConfidence = lotTracks.map(item => item.confidence).filter(value => value !== null);
    textContent("reconMeanConfidence", formatRatio(meanConfidence.length ? meanConfidence.reduce((sum, value) => sum + value, 0) / meanConfidence.length : null));
    textContent("reconPurity", formatRatio(track.prediction?.purity ?? track.reco?.purity));
    const lotF1 = lotTracks.map(item => ratio(item.prediction?.edge_f1)).filter(value => value !== null);
    textContent("reconF1", formatRatio(lotF1.length ? lotF1.reduce((sum, value) => sum + value, 0) / lotF1.length : null));
    textContent("reconClass", track.classificationLabel.toUpperCase());
    const coverage = REAL.reconstruction?.graph_coverage || {};
    textContent("reconGraphHits", `${formatInteger(coverage.unique_graph_hits)} / ${formatInteger(coverage.raw_event_hits)}`);
    textContent("reconParticleCoverage", `${formatInteger(coverage.selected_particles)} / ${formatInteger(coverage.eligible_particles)}`);
    textContent("reconTruthCoverage", formatRatio(coverage.truth_pair_selection_coverage));
    textContent("reconCandidateRecall", formatRatio(coverage.candidate_recall));
    textContent("reconMemoryCount", formatInteger(REAL.reconstruction?.memory_paths_used?.length));
    const classNode = document.getElementById("reconClass"); if (classNode) classNode.style.color = track.color;
    if (showInDetector && APP.view === "reconstruction") {
      const indices = APP.reconMultiMode ? [...APP.reconSelected] : [APP.reconIndex];
      postDetector("setTracks", { tracks: indices.map(index => gnnTracks[index]).filter(Boolean), scale: 0.01, source: "gnn", playing: APP.detectorControls.physics });

    }
    drawReconstruction();
  }

  updateValidationSelection = function updateValidationSelectionRuntime() {
    validationIndex = selectedTrackIndex("validationTrackSelect");
    const data = trajectory3D(validationIndex);
    const track = data.track;
    textContent("purityMetric", formatRatio(track?.prediction?.purity ?? track?.reco?.purity));
    textContent("effMetric", formatRatio(track?.prediction?.coverage ?? track?.reco?.coverage));
    textContent("edgeMetric", formatRatio(track?.prediction?.edge_precision ?? track?.reco?.edge_precision));
    textContent("errorMetric", formatNumber(data.meanError, 3, " cm"));
    textContent("matrixTp", track ? data.tp : "N/D"); textContent("matrixFp", track ? data.fp : "N/D"); textContent("matrixFn", track ? data.fn : "N/D");
    textContent("validationParticleId", track?.id ?? "N/D");
    textContent("validationHitCounts", track ? `${data.truthRaw.length} / ${data.recoRaw.length}` : "N/D");
    const layers = [...new Set((track?.prediction?.reconstructed_layer_ids || []).map((layer, index) => `${track.prediction.reconstructed_volume_ids?.[index] ?? "?"}:${layer}`))];
    textContent("validationLayerCount", track ? (layers.length ? layers.length : "N/D") : "N/D");
    textContent("validationClass", track?.classificationLabel?.toUpperCase() ?? "N/D");
    const classNode = document.getElementById("validationClass"); if (classNode) classNode.style.color = track?.color || "";
    drawValidation();
  };

  async function reconstructCurrentEvent(event) {
    const button = event?.currentTarget || document.getElementById("reconstructButton");
    if (!APP.trackmlReady) {
      setRuntimeStatus("reconstructionRuntimeStatus", "Carregue um conjunto TrackML antes da reconstrução.", "error");
      showSourceMode("trackml");
      return;
    }
    await refreshStatus();
    if (!REAL.status?.model_exists || !REAL.status?.model_compatible) {
      setRuntimeStatus("reconstructionRuntimeStatus", "Nenhuma memória compatível com a arquitetura atual. Treine a GNN ou importe um pacote válido.", "error");
      return;
    }
    const mode = document.getElementById("reconstructionMode")?.value === "full" ? "full" : "fast";
    const startEvent = Number(document.getElementById("reconstructionEventSelect")?.value || 0);
    if (button) { button.disabled = true; button.textContent = "Reconstruindo..."; }
    setRuntimeStatus("reconstructionRuntimeStatus", `Executando EdgeGNN + MLP em modo ${mode === "full" ? "completo" : "rápido"}...`, "busy");
    try {
      const payload = await fetchJson("/ml/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ start_event: startEvent, num_events: 1, reconstruction_mode: mode, beam_width: 3, max_tracks: mode === "full" ? 240 : 80 }),
      });
      REAL.reconstruction = payload;
      const objects = Array.isArray(payload.objects) ? payload.objects : [];
      const predictions = Array.isArray(payload.predictions) ? payload.predictions : [];
      gnnTracks = Array.from({ length: Math.max(objects.length, predictions.length) }, (_, index) => reconstructionToTrack(objects[index] || {}, predictions[index] || {}, index)).filter(track => track.points.length >= 2);
      APP.gnnReady = gnnTracks.length > 0;
      if (APP.source === "gnn" || APP.view === "reconstruction") eventTracks = gnnTracks;
      APP.reconIndex = 0; APP.reconSelected = new Set([0]); APP.reconMultiMode = false;
      const multi = document.getElementById("reconMultiMode"); if (multi) multi.checked = false;
      document.querySelector('[data-source="gnn"]')?.classList.toggle("unavailable", !APP.gnnReady);
      populateAllSelectors(0);
      updateReconstructionPanel(true);
      updateValidationSelection();
      updateReplaySelection();
      updateGnnStatistics();
      drawActiveAnalytics();
      const coverage = payload.graph_coverage || {};
      if (payload.edge_metrics) textContent("reconstructionEdgeCount", formatInteger(["tp", "fp", "fn", "tn"].reduce((sum, key) => sum + Number(payload.edge_metrics[key] || 0), 0)));
      setRuntimeStatus("reconstructionRuntimeStatus", `${formatInteger(payload.reconstructed_track_count ?? gnnTracks.length)} trajetórias avaliadas; ${gnnTracks.length} exibidas. ${formatInteger(coverage.sectors)} setores. As métricas incluem todas as trajetórias reconstruídas.`, "ok");
      await loadResults(true);
      toast("Reconstrução concluída e propagada para Simulação, Validação, Replay e Resultados.");
    } catch (error) {
      setRuntimeStatus("reconstructionRuntimeStatus", errorMessage(error), "error");
    } finally {
      if (button) { button.disabled = false; button.textContent = "Reconstruir evento"; }
    }
  }

  function bindReconstructionSelectors() {
    SELECTOR_PAIRS.forEach(([lotId, trackId, kind]) => {
      const lot = cloneSelector(lotId);
      const track = cloneSelector(trackId);
      lot?.addEventListener("change", () => {
        populateSelectorPair(lot, track, 0);
        if (kind === "reconstruction") updateReconstructionPanel();
        if (kind === "validation") updateValidationSelection();
        if (kind === "replay") updateReplaySelection();
        if (kind === "statistics") updateStatisticsSelection();
      });
      track?.addEventListener("change", () => {
        if (kind === "reconstruction") updateReconstructionPanel();
        if (kind === "validation") updateValidationSelection();
        if (kind === "replay") updateReplaySelection();
        if (kind === "statistics") updateStatisticsSelection();
      });
    });
    const oldMulti = document.getElementById("reconMultiMode");
    if (oldMulti) {
      const multi = oldMulti.cloneNode(true); oldMulti.replaceWith(multi);
      multi.addEventListener("change", () => {
        APP.reconMultiMode = multi.checked;
        APP.reconSelected = new Set([APP.reconIndex]);
        updateReconstructionPanel(false);
      });
    }
    replaceInteractive("showAllReconTracks", () => {
      APP.reconMultiMode = false; APP.reconSelected = new Set([APP.reconIndex]);
      const multi = document.getElementById("reconMultiMode"); if (multi) multi.checked = false;
      postDetector("setTracks", { tracks: gnnTracks, scale: 0.01, source: "gnn", playing: APP.detectorControls.physics });

      toast("Todas as trajetórias reconstruídas voltaram ao detector.");
    });
    replaceInteractive("reconstructButton", reconstructCurrentEvent);
    document.getElementById("reconstructionEventSelect")?.addEventListener("change", async event => {
      REAL.activeEvent = Number(event.target.value || 0); REAL.preview = null; REAL.simulation = null;
      await loadPreview(true).catch(error => setRuntimeStatus("reconstructionRuntimeStatus", errorMessage(error), "error"));
    });
  }

  function updateStatisticsSelection() {
    const index = selectedTrackIndex("statsGnnTrack");
    const track = gnnTracks[index];
    if (!track) return;
    APP.source = "gnn"; eventTracks = gnnTracks;
    updateSelectedTrackPanel(index);
    if (APP.view === "simulation") {
      postDetector("setTracks", { tracks: [track], scale: 0.01, source: "gnn-selection", playing: APP.detectorControls.physics });

    }
  }

  function nearestHitIndex(pointValue, hits) {
    let best = -1, bestDistance = Infinity;
    hits.forEach((hit, index) => {
      const candidate = distance3(pointValue, hit.point);
      if (candidate < bestDistance) { bestDistance = candidate; best = index; }
    });
    return { index: best, distance: bestDistance };
  }

  function replayStatus(start, end, truth) {
    if (!truth.length) return "unknown";
    const nearest = pointValue => truth.reduce((best, truthPoint, index) => {
      const candidate = distance3(pointValue, truthPoint);
      return candidate < best.distance ? { index, distance: candidate } : best;
    }, { index: -1, distance: Infinity });
    const from = nearest(start), to = nearest(end);
    if (from.distance <= 0.8 && to.distance <= 0.8 && Math.abs(to.index - from.index) === 1) return "correct";
    if (to.distance <= 5) return "almost";
    return "wrong";
  }

  buildReplayData = function buildReplayDataRuntime(index) {
    const track = gnnTracks[index];
    if (!track) return { index: 0, lot: 0, trackInLot: 0, track: null, truth: [], reco: [], lotTracks: [], globalHits: [], edges: [], scaleCm: 1 };
    const prediction = track.prediction || {};
    const samples = REAL.reconstruction?.training_samples || [];
    const sampleIndex = Number(prediction.source_graph_index ?? prediction.graph_index ?? 0);
    const sample = samples[sampleIndex] || samples[0] || {};
    const rawHits = (sample.hits || []).map((hit, hitIndex) => ({ id: Number(hit.index ?? hitIndex), point: rawPoint(hit), hit })).filter(item => item.point);
    const sampleEdges = (sample.edges || []).filter(edge => edge && finite(edge.src) !== null && finite(edge.dst) !== null);
    const truthRaw = cleanPath(track.truthPoints, false);
    const recoRaw = cleanPath(track.points, true);
    const lotTracksRaw = gnnTracks.filter(item => item.lot === track.lot).map(item => ({ track: item, points: cleanPath(item.truthPoints.length ? item.truthPoints : item.points, false) }));
    const extentValues = [...rawHits.map(item => item.point), ...truthRaw, ...recoRaw, ...lotTracksRaw.flatMap(item => item.points)].flatMap(pointValue => pointValue.map(value => Math.abs(value))).sort((a, b) => a - b);
    const percentile = extentValues.at(-1) || 10;
    const scaleCm = Math.max(10, percentile) / 6.8;
    const transform = pointValue => pointValue.map(value => value / scaleCm);
    const hitById = new Map(rawHits.map(item => [item.id, item]));
    const edges = [];
    for (let edgeIndex = 0; edgeIndex < Math.max(0, recoRaw.length - 1); edgeIndex += 1) {
      const start = recoRaw[edgeIndex], end = recoRaw[edgeIndex + 1];
      const sourceHit = hitById.get(Number(prediction.path_indices?.[edgeIndex]));
      const connected = sourceHit ? sampleEdges.filter(edge => Number(edge.src) === sourceHit.id || Number(edge.dst) === sourceHit.id).map(edge => {
        const targetId = Number(edge.src) === sourceHit.id ? Number(edge.dst) : Number(edge.src);
        const targetHit = hitById.get(targetId);
        return targetHit ? {
          point: targetHit.point,
          hitId: targetId,
          score: ratio(edge.score),
          label: edge.grade_label || edge.grade || null,
          truthLabel: finite(edge.label),
          raw: edge,
        } : null;
      }).filter(Boolean) : [];
      connected.sort((a, b) => (b.score ?? -1) - (a.score ?? -1));
      const nearestChosen = connected.reduce((best, candidate) => {
        const candidateDistance = distance3(candidate.point, end);
        return candidateDistance < best.distance ? { candidate, distance: candidateDistance } : best;
      }, { candidate: null, distance: Infinity });
      let candidates = connected.slice(0, 6);
      if (nearestChosen.candidate && !candidates.includes(nearestChosen.candidate)) candidates = [nearestChosen.candidate, ...candidates.slice(0, 5)];
      if (!candidates.some(candidate => distance3(candidate.point, end) <= 0.8)) {
        candidates.unshift({ point: end, hitId: null, score: null, label: "aresta escolhida", truthLabel: null, raw: null });
      }
      const chosen = candidates.reduce((best, candidate) => {
        const candidateDistance = distance3(candidate.point, end);
        return candidateDistance < best.distance ? { ...candidate, distance: candidateDistance } : best;
      }, { point: end, score: null, hitId: null, distance: Infinity });
      const vector = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
      const distance = Math.hypot(...vector);
      let angularCompatibility = null;
      if (edgeIndex > 0) {
        const previous = recoRaw[edgeIndex - 1];
        const previousVector = [start[0] - previous[0], start[1] - previous[1], start[2] - previous[2]];
        const previousLength = Math.hypot(...previousVector);
        if (previousLength > 0 && distance > 0) angularCompatibility = previousVector.reduce((sum, value, axis) => sum + value * vector[axis], 0) / (previousLength * distance);
      }
      const nearestTruth = truthRaw.reduce((best, pointValue) => Math.min(best, distance3(end, pointValue)), Infinity);
      const layerFrom = prediction.reconstructed_layer_ids?.[edgeIndex] ?? null;
      const layerTo = prediction.reconstructed_layer_ids?.[edgeIndex + 1] ?? null;
      edges.push({
        start,
        end,
        startDisplay: transform(start),
        endDisplay: transform(end),
        candidates: candidates.map(candidate => ({ ...candidate, display: transform(candidate.point) })),
        chosen,
        status: replayStatus(start, end, truthRaw),
        score: chosen.score,
        distance,
        radialProgress: radial(end) - radial(start),
        residual: Number.isFinite(nearestTruth) ? nearestTruth : null,
        angularCompatibility,
        layer: layerFrom !== null || layerTo !== null ? `${layerFrom ?? "?"} → ${layerTo ?? "?"}` : null,
      });
    }
    return {
      index,
      lot: track.lot,
      trackInLot: track.trackInLot,
      track,
      truth: truthRaw.map(transform),
      reco: recoRaw.map(transform),
      lotTracks: lotTracksRaw.map(item => ({ track: item.track, points: item.points.map(transform) })),
      globalHits: rawHits.map(item => ({ ...item, display: transform(item.point) })),
      edges,
      scaleCm,
      sample,
    };
  };

  replayEdgeStatus = function replayEdgeStatusRuntime(index) {
    return replayData.edges?.[index]?.status || "unknown";
  };

  replayChosenPoint = function replayChosenPointRuntime(index) {
    return replayData.edges?.[index]?.endDisplay || replayData.reco?.[index + 1] || [0, 0, 0];
  };

  function edgeColor(status) {
    return status === "correct" ? "#20f58b" : status === "almost" ? "#ffd21f" : status === "wrong" ? "#ff3b64" : "#71879a";
  }

  drawReplay = function drawReplayRuntime(now) {
    const canvas = document.getElementById("replayCanvas");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    drawScientificAxes(ctx, width, height, APP.replayCamera, replayData.scaleCm || null);
    if (!replayData.track || !replayData.edges.length) {
      ctx.fillStyle = "#7894a5"; ctx.font = "10px Segoe UI, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("Reconstrua um evento para reproduzir decisões reais da GNN.", width / 2, height / 2); ctx.textAlign = "left";
      return;
    }
    const edgeDuration = 7600;
    const elapsed = replayTime(now);
    const edgeCount = replayData.edges.length;
    const edgeIndex = ((Math.floor(elapsed / edgeDuration) % edgeCount) + edgeCount) % edgeCount;
    const phaseFloat = ((elapsed % edgeDuration) / edgeDuration) * replayPhases.length;
    const phase = Math.min(replayPhases.length - 1, Math.floor(phaseFloat));
    const phaseProgress = phaseFloat - phase;
    const edge = replayData.edges[edgeIndex];

    if (APP.replay.layers.global) {
      replayData.globalHits.forEach(item => {
        const projected = project3(item.display, APP.replayCamera, width, height);
        point(ctx, projected[0], projected[1], 1.15, "#6695aa", 2, 0.2);
      });
      replayData.lotTracks.forEach(item => item.points.forEach((pointValue, pointIndex) => {
        const projected = project3(pointValue, APP.replayCamera, width, height);
        const selected = item.track === replayData.track;
        point(ctx, projected[0], projected[1], selected ? 2 : 1.45, item.track.color, selected ? 5 : 3, selected ? 0.46 : 0.2);
        if (APP.replay.layers.labels && pointIndex % 4 === 0) {
          ctx.fillStyle = selected ? "rgba(184,222,236,.72)" : "rgba(126,170,188,.42)";
          ctx.font = "7px Cascadia Mono, monospace";
          ctx.fillText(item.track.name, projected[0] + 4, projected[1] - 3);
        }
      }));
    }

    const projectedTruth = replayData.truth.map(pointValue => project3(pointValue, APP.replayCamera, width, height));
    if (phase >= 1 && APP.replay.layers.truth && projectedTruth.length > 1) {
      ctx.save(); ctx.setLineDash([5, 5]); linePath(ctx, projectedTruth, phase >= 6 ? "rgba(255,255,255,.95)" : "rgba(255,255,255,.3)", phase >= 6 ? 9 : 3, phase >= 6 ? 1.35 : 0.85); ctx.restore();
    }
    for (let index = 0; index < edgeIndex && APP.replay.layers.chosen; index += 1) {
      const previous = replayData.edges[index];
      const a = project3(previous.startDisplay, APP.replayCamera, width, height);
      const b = project3(previous.endDisplay, APP.replayCamera, width, height);
      linePath(ctx, [a, b], edgeColor(previous.status), 11, 2.2);
    }
    const start = project3(edge.startDisplay, APP.replayCamera, width, height);
    const end = project3(edge.endDisplay, APP.replayCamera, width, height);
    if (phase >= 2 && APP.replay.layers.candidate) point(ctx, start[0], start[1], 5 + Math.sin(now * 0.008) * 0.8, "#ffd21f", 18, 1);
    if (phase >= 3 && phase <= 5 && APP.replay.layers.possible) {
      const visibleCandidates = edge.candidates;
      const testing = Math.min(Math.max(0, visibleCandidates.length - 1), Math.floor(phaseProgress * Math.max(1, visibleCandidates.length)));
      visibleCandidates.forEach((candidate, index) => {
        const projected = project3(candidate.display, APP.replayCamera, width, height);
        const active = phase === 4 && index === testing;
        const candidateColor = candidate.score === null ? "#71879a" : GRADE_COLOR[normalizeGrade(candidate.label, candidate.score)];
        linePath(ctx, [start, projected], candidateColor, active ? 12 : 2, active ? 1.65 : 0.55);
        point(ctx, projected[0], projected[1], active ? 4 : 2.7, candidateColor, active ? 14 : 4, 0.88);
      });
    }
    if (phase >= 5 && APP.replay.layers.chosen) {
      const grow = phase === 5 ? clamp(phaseProgress * 1.4, 0, 1) : 1;
      const tip = [lerp(start[0], end[0], grow), lerp(start[1], end[1], grow)];
      linePath(ctx, [start, tip], edgeColor(edge.status), 14, 2.6);
    }

    const timelineValue = (edgeIndex + phaseFloat / replayPhases.length) / edgeCount;
    document.getElementById("timelineFill").style.width = `${clamp(timelineValue * 100, 0, 100)}%`;
    document.querySelectorAll(".timeline-step").forEach((step, index) => step.classList.toggle("active", index <= phase));
    textContent("replayPhaseLabel", replayPhases[phase]);
    textContent("replayStepLabel", `${phase + 1} / ${replayPhases.length}`);
    textContent("candidateCount", phase >= 3 ? edge.candidates.length : "aguardando");
    textContent("replayLotHits", replayData.globalHits.length);
    textContent("candidateName", `${replayData.track.name}: H${edgeIndex + 1} → H${edgeIndex + 2}`);
    textContent("scoreGnn", phase >= 4 ? formatNumber(edge.score, 3) : "aguardando");
    textContent("scoreAngle", phase >= 4 ? formatNumber(edge.angularCompatibility, 3) : "aguardando");
    textContent("scoreDistance", phase >= 4 ? formatNumber(edge.distance, 2, " cm") : "aguardando");
    textContent("scoreRadial", phase >= 4 ? formatNumber(edge.radialProgress, 2, " cm") : "aguardando");
    textContent("scoreResidual", phase >= 4 ? formatNumber(edge.residual, 3, " cm") : "aguardando");
    textContent("scoreLayer", phase >= 4 ? (edge.layer || "N/D") : "aguardando");
    const matchText = phase < 6 ? "aguardando" : edge.status === "correct" ? "correta" : edge.status === "almost" ? "próxima da truth" : edge.status === "wrong" ? "divergente" : "N/D";
    textContent("scoreMatch", matchText);
    const matchNode = document.getElementById("scoreMatch"); if (matchNode) matchNode.className = phase < 6 ? "" : edge.status === "correct" ? "green" : edge.status === "almost" ? "amber" : "red";
    textContent("scoreDecision", phase >= 5 ? "ACEITAR" : "COMPARAR");
    const decisionNode = document.getElementById("scoreDecision"); if (decisionNode) decisionNode.className = phase >= 5 ? (edge.status === "wrong" ? "red" : edge.status === "almost" ? "amber" : "green") : "amber";
    textContent("replayTrackConfidence", formatRatio(replayData.track.confidence));
    textContent("replayTrackClass", replayData.track.classificationLabel.toUpperCase());
    const classNode = document.getElementById("replayTrackClass"); if (classNode) classNode.style.color = replayData.track.color;
    textContent("replayDecisionThreshold", formatNumber(replayData.track.prediction?.edge_decision_threshold ?? REAL.reconstruction?.decision_threshold, 3));

    const states = ["Montando nós e vizinhanças", "Isolando o lote visual", "Ativando o hit de origem", "Abrindo arestas existentes", "MLP avaliando candidatos", "Aresta selecionada", "Comparando com TrackML"];
    const criteria = ["grafo geométrico real", "visual_batch do backend", "índice do nó no grafo", "arestas candidatas reais", "scores registrados pela GNN", "score e continuidade", "correspondência geométrica"];
    textContent("computeState", states[phase]); textContent("computeCriterion", criteria[phase]);
    const computeProgress = document.getElementById("computeProgress"); if (computeProgress) computeProgress.style.width = `${Math.round((phase + phaseProgress) / replayPhases.length * 100)}%`;
    const hypotheses = edge.candidates.slice(0, 3);
    ["A", "B", "C"].forEach((letter, index) => {
      const hypothesis = hypotheses[index];
      textContent(`hypothesis${letter}`, hypothesis ? `H${edgeIndex + 1} → nó ${hypothesis.hitId ?? "escolhido"}` : "N/D");
      textContent(`hypothesis${letter}Score`, hypothesis ? formatNumber(hypothesis.score, 3) : "N/D");
      const scoreNode = document.getElementById(`hypothesis${letter}Score`);
      if (scoreNode) scoreNode.className = hypothesis?.score == null ? "" : hypothesis.score >= 0.8 ? "green" : hypothesis.score < 0.4 ? "red" : "amber";
    });
  };

  updateReplaySelection = function updateReplaySelectionRuntime() {
    const index = selectedTrackIndex("replayTrackSelect");
    replayData = buildReplayData(index);
    APP.replay.startedAt = performance.now(); APP.replay.pausedAt = 0; APP.replay.playing = Boolean(replayData.track && replayData.edges.length);
    textContent("replayPlay", APP.replay.playing ? "Ⅱ" : "▶");
    if (!replayData.track) clearReplayReadouts();
    drawReplay(performance.now());
  };

  function allResultEntries() {
    return Array.isArray(REAL.results?.entries) ? REAL.results.entries : [];
  }

  function filteredResultEntries() {
    const dataset = document.getElementById("resultsDatasetSelect")?.value || "all";
    const period = document.getElementById("resultsPeriodSelect")?.value || "8";
    const now = Date.now();
    let entries = allResultEntries().filter(entry => entry.model_compatible === true);
    if (dataset !== "all") entries = entries.filter(entry => entry.dataset_key === dataset);
    if (period === "30d") entries = entries.filter(entry => {
      const timestamp = Date.parse(entry.timestamp_utc || entry.timestamp || "");
      return Number.isFinite(timestamp) && now - timestamp <= 30 * 86400000;
    });
    if (period === "8") entries = entries.slice(-8);
    return entries;
  }

  function reconstructionEntries() {
    return filteredResultEntries().filter(entry => entry.operation === "reconstruction");
  }

  function trainingEntries() {
    return filteredResultEntries().filter(entry => entry.operation === "training");
  }

  function resultMetricValue(entry, key) {
    const metrics = entry?.metrics || {};
    const value = key === "edge_f1" ? metrics.edge_f1 : metrics[key];
    return ratio(value);
  }

  function noChartData(ctx, width, height, message) {
    ctx.fillStyle = "#7894a5"; ctx.font = "9px Segoe UI, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(message, width / 2, height / 2); ctx.textAlign = "left";
  }

  function drawSeriesChart(canvas, series, xLabel, yLabel, percent = false) {
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    drawGrid(ctx, width, height, 42); drawAxes(ctx, width, height, xLabel, yLabel);
    const valid = series.flatMap(item => item.values).filter(value => finite(value) !== null).map(Number);
    if (!valid.length) { noChartData(ctx, width, height, "Nenhum resultado compatível para este gráfico."); return; }
    const minimum = percent ? 0 : Math.min(...valid);
    const maximum = percent ? 1 : Math.max(...valid);
    series.forEach(item => {
      const points = item.values.map((value, index) => {
        const number = finite(value); if (number === null) return null;
        return [42 + index / Math.max(1, item.values.length - 1) * (width - 66), height - 34 - (number - minimum) / Math.max(1e-9, maximum - minimum) * (height - 66)];
      }).filter(Boolean);
      if (points.length > 1) linePath(ctx, points, item.color, 8, 1.7);
      points.forEach(pointValue => point(ctx, pointValue[0], pointValue[1], 2, item.color, 5));
    });
  }

  drawHistoryChart = function drawHistoryChartRuntime() {
    const entries = reconstructionEntries();
    const select = document.getElementById("resultMetricSelect");
    const key = select?.value || "efficiency";
    drawSeriesChart(document.getElementById("historyChart"), [{ values: entries.map(entry => resultMetricValue(entry, key)), color: "#00d9ff" }], "execução", key === "trackml_score" ? "score (0–1)" : "%", true);
  };

  drawQualityChart = function drawQualityChartRuntime() {
    const canvas = document.getElementById("qualityChart");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    const latest = reconstructionEntries().at(-1);
    const metrics = latest?.metrics || {};
    const rows = [
      ["Eficiência", ratio(metrics.efficiency), "#20f58b"],
      ["Pureza", ratio(metrics.purity), "#00d9ff"],
      ["Precisão de arestas", ratio(metrics.edge_precision), "#ffd21f"],
      ["F1 de arestas", ratio(metrics.edge_f1), "#d95cff"],
      ["Acurácia balanceada", ratio(metrics.edge_balanced_accuracy), "#ff8a24"],
    ];
    if (!latest) { noChartData(ctx, width, height, "Nenhuma reconstrução compatível no histórico."); return; }
    const left = 112, right = 28, barWidth = width - left - right;
    rows.forEach((row, index) => {
      const y = 31 + index * (height - 52) / rows.length;
      ctx.fillStyle = "rgba(79,132,159,.15)"; ctx.fillRect(left, y, barWidth, 8);
      if (row[1] !== null) {
        ctx.fillStyle = row[2]; ctx.shadowColor = row[2]; ctx.shadowBlur = 7; ctx.fillRect(left, y, barWidth * row[1], 8); ctx.shadowBlur = 0;
      }
      ctx.fillStyle = "#91aab9"; ctx.font = "8px Segoe UI,sans-serif"; ctx.fillText(row[0], 12, y + 7);
      ctx.fillStyle = "#e8f7ff"; ctx.textAlign = "right"; ctx.fillText(formatRatio(row[1]), width - 8, y + 7); ctx.textAlign = "left";
    });
  };

  drawClassChart = function drawClassChartRuntime() {
    const canvas = document.getElementById("classChart");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    const latest = reconstructionEntries().at(-1);
    const counts = latest?.class_counts || {};
    const keys = ["excelente", "boa", "aceitavel", "instavel", "falha"];
    const values = keys.map(key => Number(counts[key] || 0));
    const colors = [GRADE_COLOR.excellent, GRADE_COLOR.good, GRADE_COLOR.acceptable, GRADE_COLOR.unstable, GRADE_COLOR.fail];
    const labels = ["Excelente", "Boa", "Aceitável", "Instável", "Falha"];
    const total = values.reduce((sum, value) => sum + value, 0);
    if (!total) { noChartData(ctx, width, height, "Sem classes registradas."); return; }
    const cx = width * 0.35, cy = height * 0.56, radius = Math.min(width, height) * 0.25;
    let angle = -Math.PI / 2;
    values.forEach((value, index) => {
      const next = angle + value / total * Math.PI * 2;
      ctx.beginPath(); ctx.arc(cx, cy, radius, angle, next); ctx.arc(cx, cy, radius * 0.58, next, angle, true); ctx.closePath();
      ctx.fillStyle = colors[index]; ctx.shadowColor = colors[index]; ctx.shadowBlur = 8; ctx.fill(); ctx.shadowBlur = 0; angle = next;
    });
    ctx.textAlign = "center"; ctx.fillStyle = "#e8f7ff"; ctx.font = "18px Cascadia Mono, monospace"; ctx.fillText(String(total), cx, cy + 3);
    ctx.fillStyle = "#708a9c"; ctx.font = "8px Segoe UI, sans-serif"; ctx.fillText("TRACKS", cx, cy + 17); ctx.textAlign = "left";
    labels.forEach((label, index) => {
      const y = height * 0.31 + index * 18;
      point(ctx, width * 0.63, y, 3, colors[index], 5);
      ctx.fillStyle = "#9bb1bf"; ctx.font = "8px Segoe UI, sans-serif"; ctx.fillText(`${label} ${values[index]}`, width * 0.63 + 9, y + 3);
    });
  };

  function geometricEta(track) {
    const explicit = finite(track?.eta); if (explicit !== null) return explicit;
    const points = track?.truthPoints?.length ? track.truthPoints : track?.points || [];
    if (points.length < 2) return null;
    const first = points[0], last = points[points.length - 1];
    const vector = [last[0] - first[0], last[1] - first[1], last[2] - first[2]];
    const rho = Math.hypot(vector[0], vector[1]);
    return rho > 1e-6 ? Math.asinh(vector[2] / rho) : null;
  }

  drawEtaChart = function drawEtaChartRuntime() {
    const canvas = document.getElementById("etaChart");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    drawGrid(ctx, width, height, 36); drawAxes(ctx, width, height, "η", "eficiência");
    const bins = Array.from({ length: 12 }, () => []);
    gnnTracks.forEach(track => {
      const eta = geometricEta(track), efficiency = ratio(track.prediction?.coverage ?? track.reco?.coverage);
      if (eta === null || efficiency === null || eta < -3 || eta > 3) return;
      bins[clamp(Math.floor((eta + 3) / 6 * bins.length), 0, bins.length - 1)].push(efficiency);
    });
    const values = bins.map(items => items.length ? items.reduce((sum, value) => sum + value, 0) / items.length : null);
    const points = values.map((value, index) => value === null ? null : [42 + (index + 0.5) / values.length * (width - 66), height - 34 - value * (height - 66)]).filter(Boolean);
    if (!points.length) { noChartData(ctx, width, height, "Reconstrua trajetórias com η e eficiência disponíveis."); return; }
    if (points.length > 1) linePath(ctx, points, "#20f58b", 9, 1.8);
    points.forEach(pointValue => point(ctx, pointValue[0], pointValue[1], 2, "#20f58b", 5));
    ctx.fillStyle = "rgba(132,160,176,.7)"; ctx.font = "8px Cascadia Mono, monospace";
    ctx.fillText("−3", 40, height - 16); ctx.fillText("0", width * 0.5, height - 16); ctx.fillText("+3", width - 36, height - 16);
  };

  drawResultLossChart = function drawResultLossChartRuntime() {
    const entries = trainingEntries();
    drawSeriesChart(document.getElementById("resultLossChart"), [
      { values: entries.map(entry => finite(entry.metrics?.train_loss)), color: "#00d9ff" },
      { values: entries.map(entry => finite(entry.metrics?.val_loss)), color: "#ff8a24" },
    ], "treinamento", "loss", false);
  };

  drawLatencyChart = function drawCoverageChartRuntime() {
    const canvas = document.getElementById("latencyChart");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    drawGrid(ctx, width, height, 38); drawAxes(ctx, width, height, "execução", "trajetórias");
    const entries = reconstructionEntries();
    if (!entries.length) { noChartData(ctx, width, height, "Sem cobertura de reconstruções compatíveis."); return; }
    const maxima = entries.map(entry => Math.max(Number(entry.counts?.graph_tracks || 0), Number(entry.counts?.omitted_tracks || 0)));
    const maximum = Math.max(1, ...maxima), group = (width - 76) / entries.length;
    entries.forEach((entry, index) => {
      const selected = Number(entry.counts?.graph_tracks || 0), omitted = Number(entry.counts?.omitted_tracks || 0);
      const x = 43 + index * group;
      const selectedHeight = selected / maximum * (height - 68), omittedHeight = omitted / maximum * (height - 68);
      ctx.fillStyle = "#00d9ff"; ctx.globalAlpha = 0.82; ctx.fillRect(x + 2, height - 34 - selectedHeight, Math.max(2, group * 0.35), selectedHeight);
      ctx.fillStyle = "#9b214f"; ctx.globalAlpha = 0.55; ctx.fillRect(x + group * 0.42, height - 34 - omittedHeight, Math.max(2, group * 0.35), omittedHeight);
    });
    ctx.globalAlpha = 1; ctx.fillStyle = "#00d9ff"; ctx.font = "7px Segoe UI,sans-serif"; ctx.fillText("selecionadas no grafo", 44, 16);
    ctx.fillStyle = "#d05a82"; ctx.fillText("omitidas pelo limite computacional", 145, 16);
  };

  drawConfusionChart = function drawConfusionChartRuntime() {
    const canvas = document.getElementById("confusionChart");
    const fit = clearCanvas(canvas); if (!fit) return;
    const { ctx, width, height } = fit;
    const totals = REAL.reconstruction?.edge_metrics;
    if (!totals) { noChartData(ctx, width, height, "A matriz requer a reconstrução atual."); return; }
    const values = [[totals.tp, totals.fn], [totals.fp, totals.tn]];
    const labels = [[`TP ${totals.tp}`, `FN ${totals.fn}`], [`FP ${totals.fp}`, `TN ${totals.tn}`]];
    const colors = [["#20f58b", "#9b214f"], ["#ff3b64", "#243747"]];
    const maximum = Math.max(1, totals.tp, totals.fp, totals.fn, totals.tn);
    const size = Math.min((width - 100) / 2, (height - 64) / 2), left = (width - size * 2) / 2 + 14, top = 32;
    values.forEach((row, rowIndex) => row.forEach((value, columnIndex) => {
      ctx.globalAlpha = value === null ? 0.28 : 0.2 + 0.72 * value / maximum;
      ctx.fillStyle = colors[rowIndex][columnIndex]; ctx.fillRect(left + columnIndex * size + 2, top + rowIndex * size + 2, size - 4, size - 4);
      ctx.globalAlpha = 1; ctx.fillStyle = "#effaff"; ctx.font = "10px Cascadia Mono, monospace"; ctx.textAlign = "center";
      ctx.fillText(labels[rowIndex][columnIndex], left + columnIndex * size + size / 2, top + rowIndex * size + size / 2 + 4);
    }));
    ctx.textAlign = "left"; ctx.fillStyle = "#819cad"; ctx.font = "8px Segoe UI,sans-serif"; ctx.fillText("Predição", left + size - 18, 16);
    ctx.save(); ctx.translate(10, top + size + 17); ctx.rotate(-Math.PI / 2); ctx.fillText("Real", 0, 0); ctx.restore();
  };

  function meanOf(entries, key) {
    const values = entries.map(entry => resultMetricValue(entry, key)).filter(value => value !== null);
    return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  }

  function localTimestamp(entry) {
    const date = new Date(entry.timestamp_utc || entry.timestamp || "");
    if (Number.isNaN(date.getTime())) return "N/D";
    return new Intl.DateTimeFormat("pt-BR", { timeZone: entry.timezone || "America/Fortaleza", dateStyle: "short", timeStyle: "medium" }).format(date);
  }

  function populateResultsTable() {
    const body = document.getElementById("resultsHistoryBody");
    if (!body) return;
    const entries = filteredResultEntries().slice().reverse();
    if (!entries.length) {
      body.innerHTML = '<tr><td colspan="8">Nenhuma execução compatível para os filtros atuais.</td></tr>';
      return;
    }
    body.innerHTML = entries.map(entry => {
      const training = entry.operation === "training";
      const metricA = training ? formatRatio(entry.metrics?.val_f1) : formatRatio(entry.metrics?.efficiency);
      const metricB = training ? formatRatio(entry.metrics?.balanced_accuracy) : formatRatio(entry.metrics?.purity);
      const count = training ? `${formatInteger(entry.counts?.epochs_run)} épocas` : `${formatInteger(entry.counts?.tracks)} tracks`;
      return `<tr><td>${localTimestamp(entry)}</td><td>${training ? "Treinamento" : "Reconstrução"}</td><td><strong>${entry.trackml_label || "TrackML não registrado"}</strong></td><td>${entry.model_generation || "N/D"} · EdgeGNN + MLP</td><td>${metricA}</td><td>${metricB}</td><td>${count}</td><td class="green">${entry.metric_correction ? "Eficiência: recalcular" : entry.status === "ok" ? "Concluído" : entry.status || "N/D"}</td></tr>`;
    }).join("");
  }

  function populateResultsFilters() {
    const select = document.getElementById("resultsDatasetSelect");
    if (!select) return;
    const current = select.value || "all";
    const datasets = new Map();
    allResultEntries().forEach(entry => {
      if (entry.dataset_key) datasets.set(entry.dataset_key, entry.trackml_label || entry.dataset_key);
    });
    select.innerHTML = '<option value="all">Todos os TrackML</option>';
    datasets.forEach((label, key) => select.add(new Option(label, key)));
    select.value = datasets.has(current) || current === "all" ? current : "all";
  }

  function artifactName(stem, extension) {
    const eventId = REAL.reconstruction?.trackml_event_ids?.[0] || REAL.status?.trackml_manifest?.event_ids?.[REAL.activeEvent] || "evento";
    return `${stem}_${String(eventId).replace(/[^A-Za-z0-9_-]+/g, "_")}.${extension}`;
  }

  function downloadTextArtifact(filename, mime, content) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportReconstructionJson() {
    if (!REAL.reconstruction || !gnnTracks.length) {
      toast("Reconstrua um evento antes de exportar os dados GNN.");
      return;
    }
    const payload = {
      exported_at: new Date().toISOString(),
      source: "resultado real de /ml/classify",
      trackml_label: REAL.reconstruction.trackml_label || activeTrackmlLabel(),
      reconstruction: REAL.reconstruction,
    };
    downloadTextArtifact(artifactName("reconstrucao_gnn", "json"), "application/json;charset=utf-8", JSON.stringify(payload, null, 2));
    toast("Reconstrução GNN exportada em JSON.");
  }

  function csvCell(value) {
    if (value === null || value === undefined) return "";
    const text = String(value);
    return /[\",\r\n;]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }

  function exportReconstructionCsv() {
    if (!REAL.reconstruction || !gnnTracks.length) {
      toast("Reconstrua um evento antes de exportar as trajetórias.");
      return;
    }
    const header = ["trackml", "lote", "trajetoria", "particle_id_referencia", "origem_ponto", "indice_hit", "x_cm", "y_cm", "z_cm", "classificacao", "confianca", "pureza", "cobertura_trajetoria", "precisao_arestas"];
    const rows = [header];
    gnnTracks.forEach(track => {
      const shared = [
        REAL.reconstruction.trackml_label || activeTrackmlLabel(),
        track.lot + 1,
        track.trackInLot + 1,
        track.id,
      ];
      const metrics = [track.classificationLabel, track.confidence, track.prediction?.purity ?? track.reco?.purity, track.prediction?.coverage ?? track.reco?.coverage, track.prediction?.edge_precision ?? track.reco?.edge_precision];
      [["gnn_reconstruida", track.points], ["trackml_verdadeira", track.truthPoints]].forEach(([source, points]) => {
        (points || []).forEach((pointValue, hitIndex) => rows.push([...shared, source, hitIndex + 1, pointValue[0], pointValue[1], pointValue[2], ...metrics]));
      });
    });
    downloadTextArtifact(artifactName("trajetorias_gnn", "csv"), "text/csv;charset=utf-8", rows.map(row => row.map(csvCell).join(";")).join("\r\n"));
    toast("Trajetórias reconstruídas e verdadeiras exportadas em CSV.");
  }

  function drawResultsRuntime() {
    const reconstructions = reconstructionEntries();
    const efficiency = meanOf(reconstructions, "efficiency"), purity = meanOf(reconstructions, "purity"), edgePrecision = meanOf(reconstructions, "edge_precision");
    const latest = reconstructions.at(-1), first = reconstructions[0];
    textContent("resultKpiEfficiency", formatRatio(efficiency));
    textContent("resultKpiPurity", formatRatio(purity));
    textContent("resultKpiEdgePrecision", formatRatio(edgePrecision));
    textContent("resultKpiEdgeF1", formatRatio(latest?.metrics?.edge_f1));
    textContent("resultKpiTracks", formatInteger(reconstructions.reduce((sum, entry) => sum + Number(entry.counts?.tracks || 0), 0)));
    const latestEfficiency = ratio(latest?.metrics?.efficiency), firstEfficiency = ratio(first?.metrics?.efficiency);
    const delta = latest !== first && latestEfficiency !== null && firstEfficiency !== null ? latestEfficiency - firstEfficiency : null;
    textContent("resultKpiEfficiencyDelta", delta === null ? "sem comparação" : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1).replace(".", ",")} pp`);
    const latestPurity = ratio(latest?.metrics?.purity), firstPurity = ratio(first?.metrics?.purity);
    const purityDelta = latest !== first && latestPurity !== null && firstPurity !== null ? latestPurity - firstPurity : null;
    textContent("resultKpiPurityDelta", purityDelta === null ? "sem comparação" : `${purityDelta >= 0 ? "+" : ""}${(purityDelta * 100).toFixed(1).replace(".", ",")} pp`);
    populateResultsTable();
    drawHistoryChart(); drawQualityChart(); drawClassChart(); drawEtaChart(); drawResultLossChart(); drawLatencyChart(); drawConfusionChart();
  }

  function bindResults() {
    const previousMetric = document.getElementById("resultMetricSelect");
    const metric = previousMetric?.cloneNode(true) || null;
    if (previousMetric && metric) previousMetric.replaceWith(metric);
    metric?.addEventListener("change", drawHistoryChart);
    document.getElementById("resultsDatasetSelect")?.addEventListener("change", drawResultsRuntime);
    document.getElementById("resultsPeriodSelect")?.addEventListener("change", drawResultsRuntime);
    const lossTitle = document.querySelector('#resultLossChart')?.closest(".chart-card")?.querySelector("h3");
    if (lossTitle) lossTitle.textContent = "Loss final por treinamento";
    replaceInteractive("exportGnnJson", exportReconstructionJson);
    replaceInteractive("exportGnnCsv", exportReconstructionCsv);
  }

  updateTrackClassUi = function updateTrackClassUiRuntime() {
    const labels = APP.source === "gnn" ? SOURCE_TRACK_LABELS.gnn : SOURCE_TRACK_LABELS.standard;
    const colors = APP.source === "gnn" ? GRADE_ORDER.map(key => GRADE_COLOR[key]) : TRACK_COLORS;
    const counts = Array.from({ length: 6 }, (_, type) => tracksForSource().filter(track => Number(track.uiType) === type).length);
    document.querySelectorAll("[data-filter], [data-class-filter]").forEach(button => {
      const index = Number(button.dataset.filter ?? button.dataset.classFilter);
      const label = button.querySelector("span"), dot = button.querySelector(".layer-dot"), count = button.querySelector("b");
      if (label) label.textContent = labels[index] || `Classe ${index + 1}`;
      if (dot) dot.style.setProperty("--layer-color", colors[index]);
      if (count) count.textContent = String(counts[index] || 0);
    });
  };

  function clearReplayReadouts() {
    ["replayTrackConfidence", "replayTrackClass", "replayDecisionThreshold", "scoreGnn", "scoreAngle", "scoreDistance", "scoreRadial", "scoreResidual", "scoreLayer", "scoreMatch", "scoreDecision"].forEach(id => textContent(id, "N/D"));
    textContent("replayLotHits", "0"); textContent("candidateCount", "0"); textContent("candidateName", "Nenhuma aresta");
    textContent("computeState", "Aguardando reconstrução"); textContent("computeCriterion", "N/D");
    const progress = document.getElementById("computeProgress"); if (progress) progress.style.width = "0%";
    ["A", "B", "C"].forEach(letter => { textContent(`hypothesis${letter}`, "N/D"); textContent(`hypothesis${letter}Score`, "N/D"); });
  }

  function addRestoreTracksButton() {
    const statsContent = document.querySelector('[data-stats-content="gnn"]');
    if (!statsContent || document.getElementById("restoreGnnTracks")) return;
    const button = document.createElement("button");
    button.id = "restoreGnnTracks";
    button.className = "action-button secondary";
    button.style.cssText = "grid-column:1/-1;width:100%;margin-top:6px";
    button.textContent = "Restaurar todas as trajetórias GNN";
    button.addEventListener("click", () => {
      if (!gnnTracks.length) return;
      APP.source = "gnn"; eventTracks = gnnTracks;
      postDetector("setTracks", { tracks: gnnTracks, scale: 0.01, source: "gnn", playing: APP.detectorControls.physics });

      updateEventCounters(); drawActiveAnalytics();
      toast("Conjunto completo da reconstrução restaurado no detector.");
    });
    statsContent.appendChild(button);
  }

  function bindRuntimeLayers() {
    document.querySelectorAll(".visual-toggle").forEach(button => button.setAttribute("aria-pressed", String(!button.classList.contains("off"))));
    document.querySelectorAll(".visual-toggle").forEach(button => button.addEventListener("click", () => button.setAttribute("aria-pressed", String(!button.classList.contains("off")))));
    document.querySelectorAll(".replay-layer").forEach(button => button.setAttribute("aria-pressed", String(!button.classList.contains("off"))));
    document.querySelectorAll(".replay-layer").forEach(button => button.addEventListener("click", () => button.setAttribute("aria-pressed", String(!button.classList.contains("off")))));
  }

  const switchViewBase = switchView;
  switchView = function switchViewRuntime(next) {
    if (next === APP.view) return;
    if (APP.view === "simulation") APP.simulationSource = APP.source;
    if (next === "reconstruction") { APP.source = "gnn"; eventTracks = gnnTracks; }
    if (next === "simulation") { APP.source = APP.simulationSource || "demo"; eventTracks = tracksForSource(APP.source); }
    switchViewBase(next);
    window.setTimeout(async () => {
      if (APP.view !== next) return;
      if (next === "training") {
        if (APP.trackmlReady) await loadPreview().catch(error => setRuntimeStatus("trainingRuntimeStatus", errorMessage(error), "error"));
        drawTrainingRuntime();
      }
      if (next === "reconstruction") {
        if (APP.trackmlReady) await loadPreview().catch(error => setRuntimeStatus("reconstructionRuntimeStatus", errorMessage(error), "error"));
        if (APP.trackmlReady) await loadTrackmlSimulation(false, false).catch(() => {});
        if (APP.view !== next) return;
        populateAllSelectors(APP.reconIndex || 0); updateReconstructionPanel(false);
        drawActiveAnalytics();
      }
      if (next === "validation") {
        if (!APP.gnnReady) toast("Validação indisponível: execute a reconstrução GNN primeiro.");
        updateValidationSelection();
      }
      if (next === "replay") {
        if (!APP.gnnReady) { clearReplayReadouts(); toast("Replay indisponível: execute a reconstrução GNN primeiro."); }
        updateReplaySelection();
      }
      if (next === "results") await loadResults(true);
    }, 130);
  };

  function clearInventedInitialValues() {
    textContent("statsPixelHits", "N/D"); textContent("statsStripHits", "N/D"); textContent("statsTotalHits", "N/D"); textContent("statsEventCount", "N/D");
    textContent("reconLotSummary", "Nenhuma reconstrução");
    ["reconParticleId", "reconHits", "reconEdges", "reconConfidence", "reconMeanConfidence", "reconPurity", "reconF1", "reconClass", "reconGraphHits", "reconParticleCoverage", "reconTruthCoverage", "reconCandidateRecall", "reconMemoryCount"].forEach(id => textContent(id, "N/D"));
    ["purityMetric", "effMetric", "edgeMetric", "errorMetric", "matrixTp", "matrixFp", "matrixFn", "validationParticleId", "validationHitCounts", "validationLayerCount", "validationClass"].forEach(id => textContent(id, "N/D"));
    clearReplayReadouts();
    const staticStats = document.querySelectorAll(".stats-strip .strip-stat b");
    staticStats.forEach(node => { node.textContent = "N/D"; });
  }

  function bindSourceModalContext() {
    document.querySelectorAll(".open-trackml-source").forEach(oldButton => {
      const button = oldButton.cloneNode(true); oldButton.replaceWith(button);
      button.addEventListener("click", () => showSourceMode("trackml"));
    });
  }

  async function bootstrapRuntime() {
    textContent("loaderStatus", "verificando TrackML · memória GNN · histórico");
    clearInventedInitialValues();
    bindUploads();
    bindSourceButtons();
    bindSourceModalContext();
    bindTraining();
    bindReconstructionSelectors();
    bindResults();
    bindRuntimeLayers();
    addRestoreTracksButton();
    populateAllSelectors(0);
    replayData = buildReplayData(0);
    try {
      await Promise.all([refreshStatus(), loadResults(true)]);
      setRuntimeStatus("trackmlUploadStatus", APP.trackmlReady ? `${activeTrackmlLabel()} reconhecido. Clique em TrackML para carregar a visualização.` : "Nenhum conjunto TrackML ativo.", APP.trackmlReady ? "ok" : "");
    } catch (error) {
      setRuntimeStatus("trackmlUploadStatus", `Servidor acessível, mas o estado não pôde ser lido: ${errorMessage(error)}`, "error");
    }
    APP.bootstrapReady = true;
    updateEventCounters();
    drawActiveAnalytics(); drawTrackerOccupancy3D(); drawTrainingRuntime(); drawReconstruction(); updateValidationSelection(); drawReplay(performance.now()); drawResultsRuntime();
    detectorStage.classList.add("visible");
    if (APP.detectorReady) loadingCover.classList.add("done");
    else window.setTimeout(() => loadingCover.classList.add("done"), 2200);
  }

  bootstrapRuntime().catch(error => {
    APP.bootstrapReady = true;
    textContent("loaderStatus", `falha de inicialização: ${errorMessage(error)}`);
    window.setTimeout(() => loadingCover.classList.add("done"), 1800);
  });
})();
