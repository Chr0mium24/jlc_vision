function fitCanvas() {
  const entry = currentEntry();
  if (!entry) return;
  const rect = canvasWrap.getBoundingClientRect();
  const maxW = Math.max(320, rect.width - 24);
  const maxH = Math.max(260, rect.height - 24);
  const scale = Math.min(maxW / entry.width, maxH / entry.height, 1.8);
  canvas.width = Math.max(1, Math.round(entry.width * scale));
  canvas.height = Math.max(1, Math.round(entry.height * scale));
}

function normalizedToCanvas(point) {
  return [point[0] * canvas.width, point[1] * canvas.height];
}

function canvasToNormalized(x, y) {
  return [
    Math.max(0, Math.min(1, x / canvas.width)),
    Math.max(0, Math.min(1, y / canvas.height)),
  ];
}

function isNearDraftStart(x, y) {
  if (state.draft.length < 3) return false;
  const [sx, sy] = normalizedToCanvas(state.draft[0]);
  return Math.hypot(x - sx, y - sy) <= DRAFT_CLOSE_RADIUS;
}

function selectedLabel() {
  const labels = currentLabels();
  return state.selectedShape >= 0 ? labels[state.selectedShape] : null;
}

function labelCenter(label) {
  if (label.ellipse) return [label.ellipse.cx, label.ellipse.cy];
  if (!label.points.length) return [0, 0];
  return [
    label.points.reduce((sum, point) => sum + point[0], 0) / label.points.length,
    label.points.reduce((sum, point) => sum + point[1], 0) / label.points.length,
  ];
}

function polygonAreaRatio(points) {
  if (points.length < 3) return 0;
  let area = 0;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    area += points[j][0] * points[i][1] - points[i][0] * points[j][1];
  }
  return Math.min(1, Math.abs(area) / 2);
}

function boundsAreaRatio(points) {
  if (!points.length) return 0;
  const xs = points.map(point => point[0]);
  const ys = points.map(point => point[1]);
  const width = Math.max(...xs) - Math.min(...xs);
  const height = Math.max(...ys) - Math.min(...ys);
  return Math.max(0, Math.min(1, width * height));
}

function pointsAreaRatio(points) {
  const polygonArea = polygonAreaRatio(points);
  return polygonArea || boundsAreaRatio(points);
}

function labelAreaRatio(label) {
  if (!label) return HANDLE_FULL_AREA_RATIO;
  if (label.ellipse) {
    return Math.min(1, Math.PI * Math.abs(label.ellipse.rx) * Math.abs(label.ellipse.ry));
  }
  return pointsAreaRatio(label.points);
}

function handleRadiusForArea(areaRatio) {
  const normalized = Math.max(0, Math.min(1, areaRatio / HANDLE_FULL_AREA_RATIO));
  return HANDLE_MIN_RADIUS + (HANDLE_MAX_RADIUS - HANDLE_MIN_RADIUS) * Math.sqrt(normalized);
}

function handleRadiusForLabel(label) {
  return handleRadiusForArea(labelAreaRatio(label));
}

function handleHitRadiusForLabel(label) {
  return handleRadiusForLabel(label) + HANDLE_HIT_PADDING;
}

function handleRadiusForPoints(points, maxRadius = HANDLE_MAX_RADIUS) {
  return Math.min(maxRadius, handleRadiusForArea(pointsAreaRatio(points)));
}

function drawHandle(x, y, fill = "#fff", stroke = "#111", radius = HANDLE_MAX_RADIUS) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2;
  ctx.fill();
  ctx.stroke();
}

function drawPath(label, selected = false) {
  const points = label.points;
  const color = COLORS[label.classId] || "#fff";
  if (points.length < 2) return;
  ctx.beginPath();
  const first = normalizedToCanvas(points[0]);
  ctx.moveTo(first[0], first[1]);
  for (const point of points.slice(1)) {
    const [x, y] = normalizedToCanvas(point);
    ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = `${color}33`;
  ctx.strokeStyle = color;
  ctx.lineWidth = selected ? 4 : 2;
  ctx.fill();
  ctx.stroke();

  if (selected && label.kind !== "ellipse") {
    const handleRadius = handleRadiusForLabel(label);
    for (const point of points) {
      const [x, y] = normalizedToCanvas(point);
      drawHandle(x, y, "#fff", color, handleRadius);
    }
  }
}

function rotatePoint(x, y, angle) {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  return [x * cos - y * sin, x * sin + y * cos];
}

function ellipseCanvasParams(label) {
  const ellipse = label.ellipse;
  return {
    cx: ellipse.cx * canvas.width,
    cy: ellipse.cy * canvas.height,
    rx: Math.max(2, ellipse.rx * canvas.width),
    ry: Math.max(2, ellipse.ry * canvas.height),
    angle: ellipse.angle,
  };
}

function ellipseHandlePositions(label) {
  if (!label.ellipse) return [];
  const { cx, cy, rx, ry, angle } = ellipseCanvasParams(label);
  const defs = [
    ["nw", -rx, -ry],
    ["n", 0, -ry],
    ["ne", rx, -ry],
    ["e", rx, 0],
    ["se", rx, ry],
    ["s", 0, ry],
    ["sw", -rx, ry],
    ["w", -rx, 0],
  ];
  const handles = defs.map(([name, lx, ly]) => {
    const [dx, dy] = rotatePoint(lx, ly, angle);
    return { name, x: cx + dx, y: cy + dy, role: "resize" };
  });
  const [rx0, ry0] = rotatePoint(0, -ry - 34, angle);
  handles.push({ name: "rotate", x: cx + rx0, y: cy + ry0, role: "rotate" });
  return handles;
}

function drawEllipseOutline(ellipse, color, lineWidth = 2, dashed = false) {
  ctx.save();
  if (dashed) ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.ellipse(
    ellipse.cx * canvas.width,
    ellipse.cy * canvas.height,
    Math.max(2, ellipse.rx * canvas.width),
    Math.max(2, ellipse.ry * canvas.height),
    ellipse.angle,
    0,
    Math.PI * 2,
  );
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
  ctx.restore();
}

function drawEllipseControls(label) {
  if (!label.ellipse) return;
  const color = COLORS[label.classId] || "#fff";
  const { cx, cy, rx, ry, angle } = ellipseCanvasParams(label);
  const corners = [
    rotatePoint(-rx, -ry, angle),
    rotatePoint(rx, -ry, angle),
    rotatePoint(rx, ry, angle),
    rotatePoint(-rx, ry, angle),
  ].map(([dx, dy]) => [cx + dx, cy + dy]);

  ctx.beginPath();
  ctx.moveTo(corners[0][0], corners[0][1]);
  for (const corner of corners.slice(1)) ctx.lineTo(corner[0], corner[1]);
  ctx.closePath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 4]);
  ctx.stroke();
  ctx.setLineDash([]);

  const handles = ellipseHandlePositions(label);
  const rotate = handles.find(handle => handle.role === "rotate");
  const top = handles.find(handle => handle.name === "n");
  if (rotate && top) {
    ctx.beginPath();
    ctx.moveTo(top.x, top.y);
    ctx.lineTo(rotate.x, rotate.y);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  const handleRadius = handleRadiusForLabel(label);
  for (const handle of handles) {
    drawHandle(handle.x, handle.y, handle.role === "rotate" ? "#fff3cc" : "#fff", color, handleRadius);
  }
  if (label.fitPoints?.length) {
    const fitRadius = handleRadiusForPoints(label.fitPoints, HANDLE_MAX_RADIUS);
    for (const point of label.fitPoints) {
      const [x, y] = normalizedToCanvas(point);
      drawHandle(x, y, "#fff3cc", color, fitRadius);
    }
  }
}

function drawSelectedControls() {
  const label = selectedLabel();
  if (!label) return;
  if (label.kind === "ellipse" && label.ellipse) drawEllipseControls(label);
}

function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.image) return;
  ctx.drawImage(state.image, 0, 0, canvas.width, canvas.height);

  currentLabels().forEach((label, index) => {
    drawPath(label, index === state.selectedShape);
  });
  drawSelectedControls();

  if (state.draft.length) {
    ctx.beginPath();
    const [x0, y0] = normalizedToCanvas(state.draft[0]);
    ctx.moveTo(x0, y0);
    for (const point of state.draft.slice(1)) {
      const [x, y] = normalizedToCanvas(point);
      ctx.lineTo(x, y);
    }
    if (state.draftCursor) {
      const previewPoint = state.draftCloseHover ? state.draft[0] : state.draftCursor;
      const [px, py] = normalizedToCanvas(previewPoint);
      ctx.lineTo(px, py);
    }
    ctx.strokeStyle = COLORS[state.classId];
    ctx.lineWidth = 2;
    ctx.stroke();
    const draftPoints = state.draftCursor
      ? [...state.draft, state.draftCloseHover ? state.draft[0] : state.draftCursor]
      : state.draft;
    const draftRadius = handleRadiusForPoints(draftPoints, DRAFT_POINT_RADIUS);
    for (const [index, point] of state.draft.entries()) {
      const [x, y] = normalizedToCanvas(point);
      const closingStart = index === 0 && state.draftCloseHover;
      ctx.beginPath();
      ctx.arc(x, y, closingStart ? Math.min(HANDLE_MAX_RADIUS, draftRadius + 3) : draftRadius, 0, Math.PI * 2);
      ctx.fillStyle = closingStart ? "#fff3cc" : "#fff";
      ctx.fill();
      ctx.strokeStyle = COLORS[state.classId];
      ctx.lineWidth = closingStart ? 3 : 1;
      ctx.stroke();
    }
  }

  if (state.ellipseFitDraft.length) {
    const color = COLORS[state.classId];
    const fitPoints = state.ellipseFitCursor ? [...state.ellipseFitDraft, state.ellipseFitCursor] : state.ellipseFitDraft;
    const fitRadius = handleRadiusForPoints(fitPoints, DRAFT_POINT_RADIUS);
    if (state.ellipseFitDraft.length === ELLIPSE_FIT_POINTS - 1 && state.ellipseFitCursor) {
      const ellipse = fitEllipseFromBoundaryPoints(fitPoints);
      if (ellipse) drawEllipseOutline(ellipse, color, 2, true);
    }
    for (const point of state.ellipseFitDraft) {
      const [x, y] = normalizedToCanvas(point);
      drawHandle(x, y, "#fff", color, fitRadius);
    }
    if (state.ellipseFitCursor && state.ellipseFitDraft.length < ELLIPSE_FIT_POINTS) {
      const [x, y] = normalizedToCanvas(state.ellipseFitCursor);
      drawHandle(x, y, "#ffffff99", color, fitRadius);
    }
  }

  if (state.ellipseStart && state.ellipseEnd) {
    const [x0, y0] = normalizedToCanvas(state.ellipseStart);
    const [x1, y1] = normalizedToCanvas(state.ellipseEnd);
    ctx.beginPath();
    ctx.ellipse((x0 + x1) / 2, (y0 + y1) / 2, Math.abs(x1 - x0) / 2, Math.abs(y1 - y0) / 2, 0, 0, Math.PI * 2);
    ctx.strokeStyle = COLORS[state.classId];
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}
