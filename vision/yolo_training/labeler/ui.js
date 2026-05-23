function refreshStats() {
  let shapeCount = 0;
  for (const labels of state.labelsByKey.values()) shapeCount += labels.length;
  document.getElementById("statImages").textContent = String(state.images.length);
  document.getElementById("statLabelFiles").textContent = String(state.labelFileKeys.size);
  document.getElementById("statShapes").textContent = String(shapeCount);
}

function refreshButtons() {
  document.querySelectorAll(".tool-button").forEach(button => {
    button.classList.toggle("active", button.dataset.tool === state.tool);
  });
  document.querySelectorAll(".class-button").forEach(button => {
    button.classList.toggle("active", Number(button.dataset.class) === state.classId);
  });
}

function refreshImageList() {
  const imageList = document.getElementById("imageList");
  imageList.innerHTML = "";
  const indexes = visibleIndexes();
  if (!indexes.length) {
    imageList.innerHTML = '<div class="empty">没有匹配的图片</div>';
    return;
  }

  for (const index of indexes) {
    const entry = state.images[index];
    const labels = state.labelsByKey.get(entry.key) || [];
    const hasLabelFile = state.labelFileKeys.has(entry.key);
    const button = document.createElement("button");
    button.className = `item${index === state.index ? " active" : ""}`;
    button.innerHTML = `
      <span class="item-name">${entry.name}<span class="sub">${entry.relPath}</span></span>
      <span class="pill ${labels.length ? "ok" : hasLabelFile ? "" : "warn"}">${labels.length}</span>
    `;
    button.onclick = () => loadImage(index);
    imageList.appendChild(button);
  }

  const active = imageList.querySelector(".item.active");
  if (active) active.scrollIntoView({ block: "nearest" });
}

function refreshShapeList() {
  const shapeList = document.getElementById("shapeList");
  shapeList.innerHTML = "";
  const labels = currentLabels();
  if (!labels.length) {
    shapeList.innerHTML = '<div class="empty">当前图片没有轮廓</div>';
    return;
  }

  labels.forEach((label, index) => {
    const button = document.createElement("button");
    button.className = `item${index === state.selectedShape ? " active" : ""}`;
    button.innerHTML = `
      <span class="item-name">${index + 1}. ${CLASS_NAMES[label.classId]}<span class="sub">${CLASSES[label.classId]}</span></span>
      <span class="pill">${label.points.length} 点</span>
    `;
    button.onclick = () => {
      state.selectedShape = index;
      setClass(label.classId);
    };
    shapeList.appendChild(button);
  });
}

function refreshAll() {
  refreshStats();
  refreshButtons();
  refreshImageList();
  refreshShapeList();
}

async function loadImage(index) {
  if (index < 0 || index >= state.images.length) return;
  state.index = index;
  state.selectedShape = -1;
  state.draft = [];
  state.draftCursor = null;
  state.draftCloseHover = false;
  state.ellipseStart = null;
  state.ellipseEnd = null;
  state.ellipseFitDraft = [];
  state.ellipseFitCursor = null;
  const entry = currentEntry();
  document.getElementById("currentName").textContent = entry ? `${entry.split}/${entry.name}` : "";
  if (!entry) return;
  prepareLabelsForEntry(entry);

  const img = new Image();
  img.onload = () => {
    state.image = img;
    fitCanvas();
    refreshAll();
    render();
  };
  img.src = entry.url;
}
