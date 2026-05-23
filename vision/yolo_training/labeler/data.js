function pathParts(path) {
  return path.replace(/\\/g, "/").split("/").filter(Boolean);
}

function extensionOf(name) {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot).toLowerCase() : "";
}

function stemOf(name) {
  return name.replace(/\.[^.]+$/, "");
}

function keyFor(rootParts, split, stem) {
  return [...rootParts, split || "other", stem].join("/");
}

function imageInfoFromPath(relPath) {
  const parts = pathParts(relPath);
  const name = parts.at(-1) || "";
  if (!IMAGE_EXTENSIONS.has(extensionOf(name))) return null;
  const imageIndex = parts.lastIndexOf("images");
  const stem = stemOf(name);
  if (imageIndex >= 0 && parts.length > imageIndex + 2) {
    const rootParts = parts.slice(0, imageIndex);
    const split = parts[imageIndex + 1] || "other";
    return {
      name,
      stem,
      split,
      rootParts,
      key: keyFor(rootParts, split, stem),
      relPath: parts.join("/"),
    };
  }
  return {
    name,
    stem,
    split: "other",
    rootParts: [],
    key: keyFor([], "other", stem),
    relPath: parts.join("/"),
  };
}

function labelInfoFromPath(relPath) {
  const parts = pathParts(relPath);
  const name = parts.at(-1) || "";
  if (extensionOf(name) !== ".txt") return null;
  const labelsIndex = parts.lastIndexOf("labels");
  const stem = stemOf(name);
  if (labelsIndex >= 0 && parts.length > labelsIndex + 2) {
    const rootParts = parts.slice(0, labelsIndex);
    const split = parts[labelsIndex + 1] || "other";
    return {
      stem,
      split,
      rootParts,
      key: keyFor(rootParts, split, stem),
      relPath: parts.join("/"),
    };
  }
  return {
    stem,
    split: "other",
    rootParts: [],
    key: keyFor([], "other", stem),
    relPath: parts.join("/"),
  };
}

function setStatus(text) {
  document.getElementById("status").textContent = text;
}

function currentEntry() {
  return state.images[state.index] || null;
}

function currentLabels() {
  const entry = currentEntry();
  if (!entry) return [];
  if (!state.labelsByKey.has(entry.key)) state.labelsByKey.set(entry.key, []);
  return state.labelsByKey.get(entry.key);
}

function clonePoints(points) {
  return points.map(point => [point[0], point[1]]);
}

function cloneEllipse(ellipse) {
  return ellipse ? { ...ellipse } : null;
}

function cloneOptionalPoints(points) {
  return points ? clonePoints(points) : null;
}

function clamp01(value) {
  return Math.max(0, Math.min(1, value));
}

function clampPoint(point) {
  return [clamp01(point[0]), clamp01(point[1])];
}

function makeLabel(classId, points, kind = "polygon", ellipse = null, fitPoints = null) {
  return {
    classId,
    points: clonePoints(points),
    kind,
    ellipse,
    fitPoints: cloneOptionalPoints(fitPoints),
    geometryReady: kind === "ellipse",
  };
}

function parseLabelText(text) {
  const labels = [];
  for (const raw of text.split(/\r?\n/)) {
    const parts = raw.trim().split(/\s+/).filter(Boolean);
    if (parts.length < 5) continue;
    const classId = Number(parts[0]);
    const nums = parts.slice(1).map(Number);
    if (!Number.isInteger(classId) || classId < 0 || classId >= CLASSES.length) continue;

    if (nums.length === 4) {
      const [xc, yc, w, h] = nums;
      labels.push(makeLabel(
        classId,
        [
          [xc - w / 2, yc - h / 2],
          [xc + w / 2, yc - h / 2],
          [xc + w / 2, yc + h / 2],
          [xc - w / 2, yc + h / 2],
        ],
      ));
    } else if (nums.length >= 6 && nums.length % 2 === 0) {
      const points = [];
      for (let i = 0; i < nums.length; i += 2) points.push([nums[i], nums[i + 1]]);
      labels.push(makeLabel(classId, points));
    }
  }
  return labels;
}

function labelsToText(labels) {
  const lines = labels
    .filter(label => label.points.length >= 3)
    .map(label => {
      const coords = label.points
        .flat()
        .map(value => Math.max(0, Math.min(1, value)).toFixed(6))
        .join(" ");
      return `${label.classId} ${coords}`;
    });
  return lines.join("\n") + (lines.length ? "\n" : "");
}

function releaseObjectUrls() {
  for (const entry of state.images) {
    if (entry.objectUrl) URL.revokeObjectURL(entry.url);
  }
}

function resetDataset() {
  releaseObjectUrls();
  state.images = [];
  state.index = -1;
  state.image = null;
  state.labelsByKey.clear();
  state.labelFileKeys.clear();
  state.backendUrl = "";
  state.datasetDir = null;
  state.draft = [];
  state.draftCursor = null;
  state.draftCloseHover = false;
  state.ellipseStart = null;
  state.ellipseEnd = null;
  state.ellipseFitDraft = [];
  state.ellipseFitCursor = null;
  state.selectedShape = -1;
  state.interaction = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  document.getElementById("currentName").textContent = "";
}

async function readEntriesFromDirectory(dirHandle, prefix = []) {
  const out = [];
  for await (const [name, handle] of dirHandle.entries()) {
    const nextPrefix = [...prefix, name];
    if (handle.kind === "directory") {
      out.push(...await readEntriesFromDirectory(handle, nextPrefix));
    } else {
      out.push({ handle, file: await handle.getFile(), relPath: nextPrefix.join("/") });
    }
  }
  return out;
}

function compareEntries(a, b) {
  const order = { train: 0, val: 1, other: 2 };
  return (order[a.split] ?? 3) - (order[b.split] ?? 3) || a.relPath.localeCompare(b.relPath, "zh-CN");
}

async function loadImageMetadata(entry) {
  return new Promise(resolve => {
    const img = new Image();
    img.onload = () => {
      entry.width = img.naturalWidth;
      entry.height = img.naturalHeight;
      resolve();
    };
    img.onerror = resolve;
    img.src = entry.url;
  });
}

async function loadDatasetItems(items, { writableDir = null } = {}) {
  resetDataset();
  state.sourceMode = "file";
  state.datasetDir = writableDir;
  const labelItems = [];

  for (const item of items) {
    const relPath = item.relPath || item.file.webkitRelativePath || item.file.name;
    const imageInfo = imageInfoFromPath(relPath);
    if (imageInfo) {
      state.images.push({
        ...imageInfo,
        file: item.file,
        handle: item.handle || null,
        url: URL.createObjectURL(item.file),
        objectUrl: true,
        width: 0,
        height: 0,
      });
      continue;
    }

    const labelInfo = labelInfoFromPath(relPath);
    if (labelInfo) labelItems.push({ ...labelInfo, file: item.file });
  }

  state.images.sort(compareEntries);
  for (const item of labelItems) {
    state.labelsByKey.set(item.key, parseLabelText(await item.file.text()));
    state.labelFileKeys.add(item.key);
  }

  await Promise.all(state.images.map(loadImageMetadata));
  refreshAll();
  if (state.images.length) {
    await loadImage(visibleIndexes()[0] ?? 0);
    setStatus(`已载入 ${state.images.length} 张图片。`);
  } else {
    setStatus("没有在文件夹里找到 images/train 或 images/val 图片。");
  }
}

function normalizeBackendUrl(url) {
  const raw = (url || "").trim();
  if (!raw) return window.location.origin === "null" ? "http://127.0.0.1:8766" : window.location.origin;
  return raw.replace(/\/+$/, "");
}

function backendApiUrl(path, baseUrl = state.backendUrl) {
  return new URL(path, `${normalizeBackendUrl(baseUrl)}/`).toString();
}

async function loadBackendDataset(baseUrl) {
  resetDataset();
  state.sourceMode = "backend";
  state.backendUrl = normalizeBackendUrl(baseUrl);
  setStatus("正在连接 FastAPI 后端...");

  const response = await fetch(backendApiUrl("api/dataset"));
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();
  const images = Array.isArray(data.images) ? data.images : [];

  for (const item of images) {
    const relPath = String(item.relPath || "");
    const imageInfo = imageInfoFromPath(relPath);
    if (!imageInfo) continue;
    const labelRelPath = String(item.labelRelPath || `labels/${imageInfo.split}/${imageInfo.stem}.txt`);
    const imageUrl = String(item.imageUrl || "");
    state.images.push({
      ...imageInfo,
      name: String(item.name || imageInfo.name),
      split: String(item.split || imageInfo.split),
      key: String(item.key || imageInfo.key),
      rootParts: Array.isArray(item.rootParts) ? item.rootParts.map(String) : imageInfo.rootParts,
      relPath,
      labelRelPath,
      url: backendApiUrl(imageUrl || `api/image?path=${encodeURIComponent(relPath)}`),
      objectUrl: false,
      width: 0,
      height: 0,
    });
    state.labelsByKey.set(String(item.key || imageInfo.key), parseLabelText(String(item.labelText || "")));
    if (item.hasLabelFile) state.labelFileKeys.add(String(item.key || imageInfo.key));
  }

  state.images.sort(compareEntries);
  await Promise.all(state.images.map(loadImageMetadata));
  refreshAll();
  if (state.images.length) {
    await loadImage(visibleIndexes()[0] ?? 0);
    setStatus(`FastAPI 已载入 ${state.images.length} 张图片。`);
  } else {
    setStatus("FastAPI 后端没有找到 images/train 或 images/val 图片。");
  }
}

function inferEllipse(points, width, height) {
  if (points.length < 16 || width <= 0 || height <= 0) return null;
  const pixels = points.map(point => [point[0] * width, point[1] * height]);
  const cx = pixels.reduce((sum, point) => sum + point[0], 0) / pixels.length;
  const cy = pixels.reduce((sum, point) => sum + point[1], 0) / pixels.length;
  let xx = 0;
  let yy = 0;
  let xy = 0;
  for (const [x, y] of pixels) {
    const dx = x - cx;
    const dy = y - cy;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
  }
  xx /= pixels.length;
  yy /= pixels.length;
  xy /= pixels.length;

  const trace = xx + yy;
  const disc = Math.sqrt(Math.max(0, (xx - yy) ** 2 + 4 * xy * xy));
  const lambda1 = (trace + disc) / 2;
  const lambda2 = (trace - disc) / 2;
  if (lambda1 <= 0 || lambda2 <= 0) return null;

  const angle = Math.abs(xy) > 1e-9 ? Math.atan2(lambda1 - xx, xy) : (xx >= yy ? 0 : Math.PI / 2);
  const rx = Math.sqrt(lambda1 * 2);
  const ry = Math.sqrt(lambda2 * 2);
  if (!Number.isFinite(rx) || !Number.isFinite(ry) || rx < 3 || ry < 3) return null;

  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  let error = 0;
  for (const [x, y] of pixels) {
    const dx = x - cx;
    const dy = y - cy;
    const lx = dx * cos + dy * sin;
    const ly = -dx * sin + dy * cos;
    error += Math.abs(Math.sqrt((lx / rx) ** 2 + (ly / ry) ** 2) - 1);
  }
  error /= pixels.length;
  if (error > 0.18) return null;

  return {
    cx: cx / width,
    cy: cy / height,
    rx: rx / width,
    ry: ry / height,
    angle,
  };
}

function solveLinearSystem(matrix, values) {
  const size = values.length;
  const rows = matrix.map((row, index) => [...row, values[index]]);
  const epsilon = 1e-10;

  for (let col = 0; col < size; col++) {
    let pivot = col;
    for (let row = col + 1; row < size; row++) {
      if (Math.abs(rows[row][col]) > Math.abs(rows[pivot][col])) pivot = row;
    }
    if (Math.abs(rows[pivot][col]) < epsilon) return null;
    if (pivot !== col) [rows[pivot], rows[col]] = [rows[col], rows[pivot]];

    const pivotValue = rows[col][col];
    for (let cell = col; cell <= size; cell++) rows[col][cell] /= pivotValue;

    for (let row = 0; row < size; row++) {
      if (row === col) continue;
      const factor = rows[row][col];
      for (let cell = col; cell <= size; cell++) rows[row][cell] -= factor * rows[col][cell];
    }
  }

  return rows.map(row => row[size]);
}

function fitEllipseFromBoundaryPoints(points, entry = currentEntry()) {
  if (!entry || points.length !== ELLIPSE_FIT_POINTS || entry.width <= 0 || entry.height <= 0) return null;
  const width = Math.max(1, entry.width);
  const height = Math.max(1, entry.height);
  const pixels = points.map(point => [point[0] * width, point[1] * height]);
  const meanX = pixels.reduce((sum, point) => sum + point[0], 0) / pixels.length;
  const meanY = pixels.reduce((sum, point) => sum + point[1], 0) / pixels.length;
  const matrix = pixels.map(([x, y]) => {
    const u = x - meanX;
    const v = y - meanY;
    return [u * u, u * v, v * v, u, v];
  });
  const coeffs = solveLinearSystem(matrix, Array(ELLIPSE_FIT_POINTS).fill(1));
  if (!coeffs) return null;

  const [a, b, c, d, e] = coeffs;
  const q = b / 2;
  const det = a * c - q * q;
  if (!(a > 0 && c > 0 && det > 1e-12)) return null;

  const centerLocalX = (q * e - c * d) / (2 * det);
  const centerLocalY = (q * d - a * e) / (2 * det);
  const centerValue =
    a * centerLocalX * centerLocalX +
    2 * q * centerLocalX * centerLocalY +
    c * centerLocalY * centerLocalY +
    d * centerLocalX +
    e * centerLocalY;
  const radiusScale = 1 - centerValue;
  if (!(radiusScale > 0)) return null;

  const trace = a + c;
  const disc = Math.sqrt(Math.max(0, (a - c) ** 2 + 4 * q * q));
  const lambdaSmall = (trace - disc) / 2;
  const lambdaLarge = (trace + disc) / 2;
  if (!(lambdaSmall > 0 && lambdaLarge > 0)) return null;

  let vectorX = q;
  let vectorY = lambdaSmall - a;
  if (Math.hypot(vectorX, vectorY) < 1e-9) {
    vectorX = a <= c ? 1 : 0;
    vectorY = a <= c ? 0 : 1;
  }
  const rx = Math.sqrt(radiusScale / lambdaSmall);
  const ry = Math.sqrt(radiusScale / lambdaLarge);
  const maxReasonableRadius = Math.max(width, height) * 2;
  if (!Number.isFinite(rx) || !Number.isFinite(ry) || rx < 3 || ry < 3 || rx > maxReasonableRadius || ry > maxReasonableRadius) {
    return null;
  }

  return {
    cx: (meanX + centerLocalX) / width,
    cy: (meanY + centerLocalY) / height,
    rx: rx / width,
    ry: ry / height,
    angle: Math.atan2(vectorY, vectorX),
  };
}

function syncEllipsePoints(label, entry = currentEntry()) {
  if (!label.ellipse || !entry) return;
  const { cx, cy, rx, ry, angle } = label.ellipse;
  const width = Math.max(1, entry.width);
  const height = Math.max(1, entry.height);
  const centerX = cx * width;
  const centerY = cy * height;
  const radiusX = Math.max(1, rx * width);
  const radiusY = Math.max(1, ry * height);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const points = [];
  const pointCount = ellipsePointCount(radiusX, radiusY);
  for (let i = 0; i < pointCount; i++) {
    const theta = (i / pointCount) * Math.PI * 2;
    const localX = Math.cos(theta) * radiusX;
    const localY = Math.sin(theta) * radiusY;
    const x = centerX + localX * cos - localY * sin;
    const y = centerY + localX * sin + localY * cos;
    points.push([x / width, y / height]);
  }
  label.points = points;
}

function ellipsePointCount(radiusX, radiusY) {
  if (!Number.isFinite(radiusX) || !Number.isFinite(radiusY) || radiusX <= 0 || radiusY <= 0) {
    return ELLIPSE_DEFAULT_POINTS;
  }
  const perimeter = Math.PI * (
    3 * (radiusX + radiusY) -
    Math.sqrt((3 * radiusX + radiusY) * (radiusX + 3 * radiusY))
  );
  return Math.max(ELLIPSE_MIN_POINTS, Math.min(ELLIPSE_MAX_POINTS, Math.round(perimeter / 13)));
}

function prepareLabelsForEntry(entry) {
  const labels = state.labelsByKey.get(entry.key) || [];
  for (const label of labels) {
    if (label.geometryReady) continue;
    const ellipse = inferEllipse(label.points, entry.width, entry.height);
    if (ellipse) {
      label.kind = "ellipse";
      label.ellipse = ellipse;
    } else {
      label.kind = "polygon";
      label.ellipse = null;
    }
    label.geometryReady = true;
  }
}

async function openDatasetFolder() {
  if (!window.showDirectoryPicker) {
    setStatus("当前浏览器不能直接读写文件夹，请用兼容模式选择整个 manual_dataset 文件夹。");
    return;
  }
  const dir = await window.showDirectoryPicker({ mode: "readwrite" });
  setStatus("正在扫描文件夹...");
  await loadDatasetItems(await readEntriesFromDirectory(dir), { writableDir: dir });
}

function visibleIndexes() {
  const split = document.getElementById("splitFilter").value;
  const labelFilter = document.getElementById("labelFilter").value;
  return state.images
    .map((entry, index) => ({ entry, index }))
    .filter(({ entry }) => split === "all" || entry.split === split)
    .filter(({ entry }) => {
      const count = (state.labelsByKey.get(entry.key) || []).length;
      if (labelFilter === "labeled") return count > 0;
      if (labelFilter === "empty") return count === 0;
      return true;
    })
    .map(({ index }) => index);
}
