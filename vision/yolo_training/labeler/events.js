function setSourceMode(mode) {
  state.sourceMode = mode;
  document.getElementById("sourceMode").value = mode;
  document.getElementById("fileSourceControls").classList.toggle("hidden", mode !== "file");
  document.getElementById("backendSourceControls").classList.toggle("hidden", mode !== "backend");
}

function connectBackendFromInput() {
  const backendUrl = document.getElementById("backendUrl").value;
  loadBackendDataset(backendUrl).catch(error => setStatus(`后端读取失败：${error.message || error}`));
}

function initSourceControls() {
  const params = new URLSearchParams(window.location.search);
  const requestedSource = params.get("source");
  if (requestedSource === "backend") {
    const backendUrl = window.location.origin === "null" ? "http://127.0.0.1:8766" : window.location.origin;
    document.getElementById("backendUrl").value = backendUrl;
    setSourceMode("backend");
    loadBackendDataset(backendUrl).catch(error => setStatus(`后端读取失败：${error.message || error}`));
  } else {
    setSourceMode("file");
  }
}

document.getElementById("sourceMode").onchange = event => {
  setSourceMode(event.target.value);
};

document.getElementById("connectBackend").onclick = connectBackendFromInput;

document.getElementById("openDataset").onclick = () => {
  setSourceMode("file");
  openDatasetFolder().catch(error => setStatus(`打开失败：${error.message || error}`));
};

document.getElementById("datasetInput").addEventListener("change", event => {
  setSourceMode("file");
  const files = Array.from(event.target.files || []).map(file => ({
    file,
    relPath: file.webkitRelativePath || file.name,
  }));
  loadDatasetItems(files).catch(error => setStatus(`读取失败：${error.message || error}`));
});

document.getElementById("splitFilter").onchange = () => {
  const indexes = visibleIndexes();
  if (!indexes.includes(state.index) && indexes.length) loadImage(indexes[0]);
  refreshAll();
};

document.getElementById("labelFilter").onchange = () => {
  const indexes = visibleIndexes();
  if (!indexes.includes(state.index) && indexes.length) loadImage(indexes[0]);
  refreshAll();
};

document.querySelectorAll(".tool-button").forEach(button => {
  button.onclick = () => setTool(button.dataset.tool);
});

document.querySelectorAll(".class-button").forEach(button => {
  button.onclick = () => setClass(Number(button.dataset.class));
});

document.getElementById("undoPoint").onclick = () => {
  undoDraftPoint();
};
document.getElementById("deleteShape").onclick = deleteSelected;
document.getElementById("rejectImage").onclick = rejectCurrentImage;
document.getElementById("saveCurrent").onclick = saveCurrent;
document.getElementById("saveAll").onclick = saveAll;

canvas.addEventListener("mousedown", event => {
  if (!currentEntry()) return;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  if (state.tool === "polygon") {
    if (isNearDraftStart(x, y)) {
      closeDraftPolygon();
      return;
    }
    state.draft.push(canvasToNormalized(x, y));
    state.draftCursor = null;
    state.draftCloseHover = false;
    render();
  } else if (state.tool === "ellipse") {
    state.ellipseStart = canvasToNormalized(x, y);
    state.ellipseEnd = state.ellipseStart;
    render();
  } else if (state.tool === "ellipse-fit") {
    addEllipseFitPoint(x, y);
  } else {
    let hit = hitSelectedHandle(x, y);
    if (!hit) {
      selectShapeAt(x, y);
      hit = hitSelectedHandle(x, y);
    }
    if (hit && startHandleInteraction(hit, x, y)) return;
    if (selectedLabel() && pointInPolygon(canvasToNormalized(x, y), selectedLabel().points)) {
      startMoveInteraction(x, y);
    }
  }
});

canvas.addEventListener("mousemove", event => {
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  if (state.interaction) {
    updateInteraction(x, y);
    return;
  }
  if (state.ellipseStart) {
    state.ellipseEnd = canvasToNormalized(x, y);
    render();
    return;
  }
  if (state.tool === "polygon" && state.draft.length) {
    state.draftCursor = canvasToNormalized(x, y);
    state.draftCloseHover = isNearDraftStart(x, y);
    canvas.style.cursor = state.draftCloseHover ? "pointer" : "crosshair";
    render();
    return;
  }
  if (state.tool === "ellipse-fit" && state.ellipseFitDraft.length) {
    state.ellipseFitCursor = canvasToNormalized(x, y);
    canvas.style.cursor = "crosshair";
    render();
    return;
  }
  updateCursor(x, y);
});

canvas.addEventListener("mouseup", () => {
  if (state.interaction) {
    state.interaction = null;
    refreshAll();
    render();
    return;
  }
  if (!state.ellipseStart || !state.ellipseEnd) return;
  const [x0, y0] = state.ellipseStart;
  const [x1, y1] = state.ellipseEnd;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  const rx = Math.abs(x1 - x0) / 2;
  const ry = Math.abs(y1 - y0) / 2;
  if (rx > 0.003 && ry > 0.003) {
    const label = makeLabel(state.classId, [], "ellipse", { cx, cy, rx, ry, angle: 0 });
    syncEllipsePoints(label);
    currentLabels().push(label);
    state.labelFileKeys.add(currentEntry().key);
    state.selectedShape = currentLabels().length - 1;
    state.tool = "select";
  }
  state.ellipseStart = null;
  state.ellipseEnd = null;
  refreshAll();
  render();
});

canvas.addEventListener("mouseleave", () => {
  if (state.interaction) {
    state.interaction = null;
    refreshAll();
    render();
    return;
  }
  if (state.draftCursor) {
    state.draftCursor = null;
    state.draftCloseHover = false;
    render();
  }
  if (state.ellipseFitCursor) {
    state.ellipseFitCursor = null;
    render();
  }
});

window.addEventListener("keydown", event => {
  const target = event.target;
  if (target && ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) return;
  const key = event.key.toLowerCase();

  if ((event.metaKey || event.ctrlKey) && key === "s") {
    event.preventDefault();
    saveCurrent();
    return;
  }
  if (event.key === "Escape") {
    event.preventDefault();
    if (!cancelDraftPolygon() && selectedLabel()) deleteSelected();
  } else if (event.key === "ArrowUp" || key === "a" || key === "k") {
    event.preventDefault();
    moveImage(-1);
  } else if (event.key === "ArrowDown" || key === "d" || key === "j") {
    event.preventDefault();
    moveImage(1);
  } else if (key === "q") {
    setTool("polygon");
  } else if (key === "e") {
    setTool("ellipse");
  } else if (key === "f") {
    setTool("ellipse-fit");
  } else if (key === "v") {
    setTool("select");
  } else if (/^[1-4]$/.test(event.key)) {
    setClass(Number(event.key) - 1);
  } else if (key === "z") {
    undoDraftPoint();
  } else if (key === "x") {
    rejectCurrentImage();
  } else if (event.key === "Delete" || event.key === "Backspace") {
    event.preventDefault();
    deleteSelected();
  } else if (key === "s" && event.shiftKey) {
    saveAll();
  } else if (key === "s") {
    saveCurrent();
  }
});

window.addEventListener("resize", () => {
  if (currentEntry()) {
    fitCanvas();
    render();
  }
});

initSourceControls();
refreshAll();
