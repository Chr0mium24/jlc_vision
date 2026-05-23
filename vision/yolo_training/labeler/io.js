async function ensureDirectory(root, parts) {
  let dir = root;
  for (const part of parts) dir = await dir.getDirectoryHandle(part, { create: true });
  return dir;
}

async function getDirectory(root, parts) {
  let dir = root;
  for (const part of parts) dir = await dir.getDirectoryHandle(part);
  return dir;
}

async function writeFileToDirectory(root, parts, name, data) {
  const dir = await ensureDirectory(root, parts);
  const handle = await dir.getFileHandle(name, { create: true });
  const writable = await handle.createWritable();
  await writable.write(data);
  await writable.close();
}

async function removeFileFromDirectory(root, parts, name) {
  const dir = await getDirectory(root, parts);
  await dir.removeEntry(name);
}

async function writeLabelFile(entry, text) {
  const name = `${entry.stem}.txt`;
  if (state.sourceMode === "backend") {
    const labelPath = entry.labelRelPath || [...entry.rootParts, "labels", entry.split, name].join("/");
    const response = await fetch(backendApiUrl("api/labels"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: labelPath, text }),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (!data.ok) throw new Error(data.error || "后端保存失败");
    state.labelFileKeys.add(entry.key);
    return `FastAPI 已写回 ${data.path || labelPath}`;
  }

  if (state.datasetDir) {
    const dir = await ensureDirectory(state.datasetDir, [...entry.rootParts, "labels", entry.split]);
    const handle = await dir.getFileHandle(name, { create: true });
    const writable = await handle.createWritable();
    await writable.write(text);
    await writable.close();
    state.labelFileKeys.add(entry.key);
    return `已写回 ${[...entry.rootParts, "labels", entry.split, name].join("/")}`;
  }

  const blob = new Blob([text], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
  state.labelFileKeys.add(entry.key);
  return `已下载 ${name}`;
}

async function saveCurrent() {
  const entry = currentEntry();
  if (!entry) return;
  try {
    const message = await writeLabelFile(entry, labelsToText(currentLabels()));
    refreshAll();
    setStatus(message);
  } catch (error) {
    setStatus(`保存失败：${error.message || error}`);
  }
}

async function removeCurrentEntryFromList(message) {
  const entry = currentEntry();
  if (!entry) return;
  const index = state.images.indexOf(entry);
  if (entry.objectUrl) URL.revokeObjectURL(entry.url);
  if (index >= 0) state.images.splice(index, 1);
  state.labelsByKey.delete(entry.key);
  state.labelFileKeys.delete(entry.key);
  state.selectedShape = -1;
  state.image = null;
  state.draft = [];
  state.draftCursor = null;
  state.draftCloseHover = false;
  state.ellipseStart = null;
  state.ellipseEnd = null;
  state.ellipseFitDraft = [];
  state.ellipseFitCursor = null;
  state.interaction = null;

  refreshAll();
  if (state.images.length) {
    const nextIndex = visibleIndexes()[0] ?? Math.min(Math.max(index, 0), state.images.length - 1);
    await loadImage(nextIndex);
  } else {
    state.index = -1;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    document.getElementById("currentName").textContent = "";
    refreshAll();
    render();
  }
  setStatus(message);
}

async function rejectBackendEntry(entry) {
  const response = await fetch(backendApiUrl("api/reject"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      imagePath: entry.relPath,
      labelPath: entry.labelRelPath || [...entry.rootParts, "labels", entry.split, `${entry.stem}.txt`].join("/"),
    }),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();
  if (!data.ok) throw new Error(data.error || "后端剔除失败");
  return `已剔除到 rejected：${data.image || entry.relPath}`;
}

async function rejectWritableFileEntry(entry) {
  const labelName = `${entry.stem}.txt`;
  const imageParts = [...entry.rootParts, "images", entry.split];
  const labelParts = [...entry.rootParts, "labels", entry.split];
  const rejectedImageParts = [...entry.rootParts, "rejected", "images", entry.split];
  const rejectedLabelParts = [...entry.rootParts, "rejected", "labels", entry.split];

  await writeFileToDirectory(state.datasetDir, rejectedImageParts, entry.name, await entry.file.arrayBuffer());
  await writeFileToDirectory(state.datasetDir, rejectedLabelParts, labelName, labelsToText(state.labelsByKey.get(entry.key) || []));
  await removeFileFromDirectory(state.datasetDir, imageParts, entry.name);
  try {
    await removeFileFromDirectory(state.datasetDir, labelParts, labelName);
  } catch {
    // Empty label files may not exist yet; preserving the rejected copy is enough.
  }
  return `已剔除到 ${[...rejectedImageParts, entry.name].join("/")}`;
}

async function rejectCurrentImage() {
  const entry = currentEntry();
  if (!entry) return;
  const confirmed = confirm(`剔除当前图片？\n${entry.relPath}\n\nFastAPI/可写文件夹会移动到 rejected，不会永久删除。`);
  if (!confirmed) return;

  try {
    let message = "已从当前列表剔除；兼容上传模式不能直接改磁盘文件。";
    if (state.sourceMode === "backend") {
      message = await rejectBackendEntry(entry);
    } else if (state.datasetDir && entry.file) {
      message = await rejectWritableFileEntry(entry);
    }
    await removeCurrentEntryFromList(message);
  } catch (error) {
    setStatus(`剔除失败：${error.message || error}`);
  }
}

async function saveAll() {
  if (!state.images.length) return;
  if (state.sourceMode === "file" && !state.datasetDir && state.images.length > 8 && !confirm(`将下载 ${state.images.length} 个标签文件，继续？`)) return;
  let count = 0;
  try {
    for (const entry of state.images) {
      const labels = state.labelsByKey.get(entry.key) || [];
      await writeLabelFile(entry, labelsToText(labels));
      count++;
    }
    refreshAll();
    setStatus(`已保存 ${count} 个标签文件。`);
  } catch (error) {
    setStatus(`保存失败：${error.message || error}`);
  }
}
