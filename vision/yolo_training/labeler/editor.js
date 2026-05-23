function moveImage(delta) {
  const indexes = visibleIndexes();
  if (!indexes.length) return;
  const position = Math.max(0, indexes.indexOf(state.index));
  const next = indexes[(position + delta + indexes.length) % indexes.length];
  loadImage(next);
}

function setTool(tool) {
  state.tool = tool;
  state.draft = tool === "polygon" ? state.draft : [];
  state.draftCursor = null;
  state.draftCloseHover = false;
  state.ellipseFitDraft = tool === "ellipse-fit" ? state.ellipseFitDraft : [];
  state.ellipseFitCursor = null;
  state.ellipseStart = null;
  state.ellipseEnd = null;
  state.interaction = null;
  refreshButtons();
  render();
}

function cancelDraftPolygon() {
  if (!state.draft.length && !state.ellipseFitDraft.length && !state.ellipseStart && !state.interaction) return false;
  state.draft = [];
  state.draftCursor = null;
  state.draftCloseHover = false;
  state.ellipseFitDraft = [];
  state.ellipseFitCursor = null;
  state.ellipseStart = null;
  state.ellipseEnd = null;
  state.interaction = null;
  refreshAll();
  render();
  return true;
}

function undoDraftPoint() {
  if (state.tool === "ellipse-fit") {
    state.ellipseFitDraft.pop();
    state.ellipseFitCursor = null;
    if (state.ellipseFitDraft.length) {
      setStatus(`五点椭圆：已选 ${state.ellipseFitDraft.length}/${ELLIPSE_FIT_POINTS} 个点。`);
    }
    render();
    return;
  }
  state.draft.pop();
  state.draftCursor = null;
  state.draftCloseHover = false;
  render();
}

function setClass(classId) {
  state.classId = classId;
  if (state.selectedShape >= 0) {
    const labels = currentLabels();
    if (labels[state.selectedShape]) {
      labels[state.selectedShape].classId = classId;
      state.labelFileKeys.add(currentEntry().key);
    }
  }
  refreshAll();
  render();
}

function closeDraftPolygon() {
  const entry = currentEntry();
  if (entry && state.draft.length >= 3) {
    currentLabels().push(makeLabel(state.classId, state.draft.slice()));
    state.labelFileKeys.add(entry.key);
    state.selectedShape = currentLabels().length - 1;
  }
  state.draft = [];
  state.draftCursor = null;
  state.draftCloseHover = false;
  refreshAll();
  render();
}

function addEllipseFitPoint(x, y) {
  const entry = currentEntry();
  if (!entry) return;
  state.ellipseFitDraft.push(canvasToNormalized(x, y));
  state.ellipseFitCursor = null;

  if (state.ellipseFitDraft.length < ELLIPSE_FIT_POINTS) {
    setStatus(`五点椭圆：已选 ${state.ellipseFitDraft.length}/${ELLIPSE_FIT_POINTS} 个点。`);
    render();
    return;
  }

  const fitPoints = state.ellipseFitDraft.slice(0, ELLIPSE_FIT_POINTS);
  const ellipse = fitEllipseFromBoundaryPoints(fitPoints, entry);
  if (!ellipse) {
    state.ellipseFitDraft.pop();
    setStatus("五点拟合失败：点太集中或形状不像椭圆，已撤销最后一点。");
    render();
    return;
  }

  const label = makeLabel(state.classId, [], "ellipse", ellipse, fitPoints);
  syncEllipsePoints(label, entry);
  currentLabels().push(label);
  state.labelFileKeys.add(entry.key);
  state.selectedShape = currentLabels().length - 1;
  state.ellipseFitDraft = [];
  state.ellipseFitCursor = null;
  state.tool = "select";
  refreshAll();
  render();
}

function deleteSelected() {
  if (state.selectedShape < 0) return;
  currentLabels().splice(state.selectedShape, 1);
  state.labelFileKeys.add(currentEntry().key);
  state.selectedShape = -1;
  refreshAll();
  render();
}

function selectShapeAt(x, y) {
  const point = canvasToNormalized(x, y);
  const labels = currentLabels();
  state.selectedShape = -1;
  for (let index = labels.length - 1; index >= 0; index--) {
    if (pointInPolygon(point, labels[index].points)) {
      state.selectedShape = index;
      break;
    }
  }
  if (state.selectedShape >= 0) state.classId = labels[state.selectedShape].classId;
  refreshAll();
  render();
}

function pointInPolygon(point, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i][0], yi = polygon[i][1];
    const xj = polygon[j][0], yj = polygon[j][1];
    const intersect = ((yi > point[1]) !== (yj > point[1])) &&
      (point[0] < (xj - xi) * (point[1] - yi) / ((yj - yi) || 1e-9) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function distance(x0, y0, x1, y1) {
  return Math.hypot(x0 - x1, y0 - y1);
}

function hitPolygonVertex(label, x, y) {
  let best = null;
  const hitRadius = handleHitRadiusForLabel(label);
  label.points.forEach((point, index) => {
    const [px, py] = normalizedToCanvas(point);
    const d = distance(x, y, px, py);
    if (d <= hitRadius && (!best || d < best.distance)) {
      best = { type: "vertex", pointIndex: index, distance: d };
    }
  });
  return best;
}

function hitEllipseHandle(label, x, y) {
  if (!label.ellipse) return null;
  const fitPointHit = hitEllipseFitPoint(label, x, y);
  if (fitPointHit) return fitPointHit;
  const hitRadius = handleHitRadiusForLabel(label);
  for (const handle of ellipseHandlePositions(label)) {
    if (distance(x, y, handle.x, handle.y) <= hitRadius) {
      return handle.role === "rotate"
        ? { type: "ellipse-rotate" }
        : { type: "ellipse-resize", handle: handle.name };
    }
  }
  return null;
}

function hitEllipseFitPoint(label, x, y) {
  if (!label.fitPoints?.length) return null;
  let best = null;
  const hitRadius = handleHitRadiusForLabel(label);
  label.fitPoints.forEach((point, index) => {
    const [px, py] = normalizedToCanvas(point);
    const d = distance(x, y, px, py);
    if (d <= hitRadius && (!best || d < best.distance)) {
      best = { type: "ellipse-fit-point", pointIndex: index, distance: d };
    }
  });
  return best;
}

function hitSelectedHandle(x, y) {
  const label = selectedLabel();
  if (!label) return null;
  if (label.kind === "ellipse" && label.ellipse) return hitEllipseHandle(label, x, y);
  return hitPolygonVertex(label, x, y);
}

function startMoveInteraction(x, y) {
  const label = selectedLabel();
  if (!label) return;
  state.interaction = {
    type: "move",
    start: canvasToNormalized(x, y),
    startPoints: clonePoints(label.points),
    startEllipse: cloneEllipse(label.ellipse),
    startFitPoints: cloneOptionalPoints(label.fitPoints),
  };
}

function startHandleInteraction(hit, x, y) {
  const label = selectedLabel();
  if (!label) return false;
  if (hit.type === "vertex") {
    state.interaction = { type: "vertex", pointIndex: hit.pointIndex };
  } else if (hit.type === "ellipse-fit-point") {
    state.interaction = { type: "ellipse-fit-point", pointIndex: hit.pointIndex };
  } else if (hit.type === "ellipse-resize") {
    state.interaction = { type: "ellipse-resize", handle: hit.handle };
  } else if (hit.type === "ellipse-rotate") {
    state.interaction = { type: "ellipse-rotate" };
  }
  if (state.interaction) {
    state.interaction.start = canvasToNormalized(x, y);
    state.interaction.startPoints = clonePoints(label.points);
    state.interaction.startEllipse = cloneEllipse(label.ellipse);
    state.interaction.startFitPoints = cloneOptionalPoints(label.fitPoints);
  }
  return Boolean(state.interaction);
}

function resizeEllipse(label, handle, x, y) {
  const start = state.interaction?.startEllipse || label.ellipse;
  const angle = start.angle;
  const centerX = start.cx * canvas.width;
  const centerY = start.cy * canvas.height;
  const startRx = Math.max(6, start.rx * canvas.width);
  const startRy = Math.max(6, start.ry * canvas.height);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const dx = x - centerX;
  const dy = y - centerY;
  const pointerLocalX = dx * cos + dy * sin;
  const pointerLocalY = -dx * sin + dy * cos;
  const xSign = handle.includes("e") ? 1 : handle.includes("w") ? -1 : 0;
  const ySign = handle.includes("s") ? 1 : handle.includes("n") ? -1 : 0;
  const minRadius = 6;

  let nextRx = startRx;
  let nextRy = startRy;
  let centerLocalX = 0;
  let centerLocalY = 0;
  if (xSign) {
    const fixedX = -xSign * startRx;
    nextRx = Math.max(minRadius, Math.abs(pointerLocalX - fixedX) / 2);
    centerLocalX = (pointerLocalX + fixedX) / 2;
  }
  if (ySign) {
    const fixedY = -ySign * startRy;
    nextRy = Math.max(minRadius, Math.abs(pointerLocalY - fixedY) / 2);
    centerLocalY = (pointerLocalY + fixedY) / 2;
  }

  const [centerDx, centerDy] = rotatePoint(centerLocalX, centerLocalY, angle);
  label.ellipse = {
    ...start,
    cx: (centerX + centerDx) / canvas.width,
    cy: (centerY + centerDy) / canvas.height,
    rx: nextRx / canvas.width,
    ry: nextRy / canvas.height,
  };
  syncEllipsePoints(label);
}

function rotateEllipse(label, x, y) {
  const { cx, cy } = ellipseCanvasParams(label);
  label.ellipse.angle = Math.atan2(y - cy, x - cx) + Math.PI / 2;
  syncEllipsePoints(label);
}

function transformEllipseFitPoints(label, startEllipse, startFitPoints) {
  if (!label.ellipse || !startEllipse || !startFitPoints) return;
  const start = {
    cx: startEllipse.cx * canvas.width,
    cy: startEllipse.cy * canvas.height,
    rx: Math.max(2, startEllipse.rx * canvas.width),
    ry: Math.max(2, startEllipse.ry * canvas.height),
    angle: startEllipse.angle,
  };
  const next = ellipseCanvasParams(label);
  const startCos = Math.cos(start.angle);
  const startSin = Math.sin(start.angle);

  label.fitPoints = startFitPoints.map(point => {
    const x = point[0] * canvas.width;
    const y = point[1] * canvas.height;
    const dx = x - start.cx;
    const dy = y - start.cy;
    const localX = (dx * startCos + dy * startSin) / start.rx;
    const localY = (-dx * startSin + dy * startCos) / start.ry;
    const [nextDx, nextDy] = rotatePoint(localX * next.rx, localY * next.ry, next.angle);
    return clampPoint([(next.cx + nextDx) / canvas.width, (next.cy + nextDy) / canvas.height]);
  });
}

function updateInteraction(x, y) {
  const label = selectedLabel();
  const entry = currentEntry();
  if (!label || !state.interaction || !entry) return;
  const current = canvasToNormalized(x, y);
  const dx = current[0] - state.interaction.start[0];
  const dy = current[1] - state.interaction.start[1];

  if (state.interaction.type === "move") {
    label.points = state.interaction.startPoints.map(point => clampPoint([point[0] + dx, point[1] + dy]));
    if (state.interaction.startFitPoints) {
      label.fitPoints = state.interaction.startFitPoints.map(point => clampPoint([point[0] + dx, point[1] + dy]));
    }
    if (label.ellipse && state.interaction.startEllipse) {
      label.ellipse = {
        ...state.interaction.startEllipse,
        cx: clamp01(state.interaction.startEllipse.cx + dx),
        cy: clamp01(state.interaction.startEllipse.cy + dy),
      };
      syncEllipsePoints(label);
    }
  } else if (state.interaction.type === "vertex") {
    label.kind = "polygon";
    label.ellipse = null;
    label.fitPoints = null;
    label.geometryReady = true;
    label.points[state.interaction.pointIndex] = clampPoint(current);
  } else if (state.interaction.type === "ellipse-fit-point") {
    const fitPoints = clonePoints(state.interaction.startFitPoints || label.fitPoints);
    fitPoints[state.interaction.pointIndex] = clampPoint(current);
    const ellipse = fitEllipseFromBoundaryPoints(fitPoints, entry);
    if (ellipse) {
      label.fitPoints = fitPoints;
      label.ellipse = ellipse;
      syncEllipsePoints(label, entry);
    }
  } else if (state.interaction.type === "ellipse-resize") {
    resizeEllipse(label, state.interaction.handle, x, y);
    transformEllipseFitPoints(label, state.interaction.startEllipse, state.interaction.startFitPoints);
  } else if (state.interaction.type === "ellipse-rotate") {
    rotateEllipse(label, x, y);
    transformEllipseFitPoints(label, state.interaction.startEllipse, state.interaction.startFitPoints);
  }

  state.labelFileKeys.add(entry.key);
  refreshStats();
  refreshShapeList();
  render();
}

function updateCursor(x, y) {
  if (state.tool !== "select") {
    canvas.style.cursor = state.tool === "ellipse" ? "cell" : "crosshair";
    return;
  }
  const hit = hitSelectedHandle(x, y);
  if (hit) {
    canvas.style.cursor = hit.type === "ellipse-rotate" ? "grab" : "pointer";
    return;
  }
  const label = selectedLabel();
  const point = canvasToNormalized(x, y);
  canvas.style.cursor = label && pointInPolygon(point, label.points) ? "move" : "default";
}
