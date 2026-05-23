async function ensureDirectory(root, parts) {
  let dir = root;
  for (const part of parts) dir = await dir.getDirectoryHandle(part, { create: true });
  return dir;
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
