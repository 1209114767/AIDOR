/**
 * 草稿任务本地 File 的 IndexedDB 持久化（刷新页面后可恢复）。
 */
const DraftFileStore = (() => {
  const DB_NAME = "aidor_draft_files";
  const DB_VERSION = 1;
  const STORE = "records";
  let dbPromise = null;
  const persistTimers = new Map();

  function key(kind, taskId) {
    return `${kind}:${taskId}`;
  }

  function openDb() {
    if (dbPromise) return dbPromise;
    dbPromise = new Promise((resolve, reject) => {
      if (!globalThis.indexedDB) {
        reject(new Error("IndexedDB unavailable"));
        return;
      }
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onerror = () => reject(req.error);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE)) db.createObjectStore(STORE);
      };
      req.onsuccess = () => resolve(req.result);
    });
    return dbPromise;
  }

  async function idbGet(k) {
    try {
      const db = await openDb();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, "readonly");
        const req = tx.objectStore(STORE).get(k);
        req.onsuccess = () => resolve(req.result ?? null);
        req.onerror = () => reject(req.error);
      });
    } catch {
      return null;
    }
  }

  async function idbSet(k, value) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, "readwrite");
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.objectStore(STORE).put(value, k);
    });
  }

  async function idbDelete(k) {
    try {
      const db = await openDb();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, "readwrite");
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
        tx.objectStore(STORE).delete(k);
      });
    } catch {
      /* ignore */
    }
  }

  async function idbAllKeys() {
    try {
      const db = await openDb();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, "readonly");
        const store = tx.objectStore(STORE);
        if (store.getAllKeys) {
          const req = store.getAllKeys();
          req.onsuccess = () => resolve(req.result || []);
          req.onerror = () => reject(req.error);
        } else {
          const keys = [];
          const req = store.openCursor();
          req.onsuccess = () => {
            const cursor = req.result;
            if (cursor) {
              keys.push(cursor.key);
              cursor.continue();
            } else resolve(keys);
          };
          req.onerror = () => reject(req.error);
        }
      });
    } catch {
      return [];
    }
  }

  async function blobFromFile(file) {
    if (file instanceof Blob) return file;
    return new Blob([await file.arrayBuffer()], { type: file.type || "application/octet-stream" });
  }

  async function serializeFile(file, relPath = "") {
    return {
      name: file.name,
      type: file.type || "",
      lastModified: file.lastModified || Date.now(),
      size: file.size,
      relPath: relPath || file.webkitRelativePath || file.name,
      blob: await blobFromFile(file),
    };
  }

  function deserializeFile(rec) {
    if (!rec?.blob) return null;
    const f = new File([rec.blob], rec.name, {
      type: rec.type || "",
      lastModified: rec.lastModified || Date.now(),
    });
    const rel = rec.relPath || rec.name;
    if (rel && rel !== rec.name) {
      try {
        Object.defineProperty(f, "webkitRelativePath", { value: rel, configurable: true });
      } catch {
        /* ignore */
      }
    }
    return f;
  }

  async function serializeProduce(data) {
    if (!data) return null;
    if (data.type === "file" && data.file) {
      return {
        v: 1,
        type: "file",
        label: data.label || data.file.name,
        file: await serializeFile(data.file),
      };
    }
    if (data.type === "folder" && data.folderFiles?.length) {
      const files = await Promise.all(Array.from(data.folderFiles).map((f) => serializeFile(f)));
      return {
        v: 1,
        type: "folder",
        label: data.label,
        videoCount: data.videoCount,
        files,
      };
    }
    return null;
  }

  async function deserializeProduce(rec) {
    if (!rec) return null;
    if (rec.type === "file" && rec.file) {
      const file = deserializeFile(rec.file);
      if (!file) return null;
      return { type: "file", file, label: rec.label || file.name };
    }
    if (rec.type === "folder" && rec.files?.length) {
      const folderFiles = rec.files.map(deserializeFile).filter(Boolean);
      if (!folderFiles.length) return null;
      return {
        type: "folder",
        folderFiles,
        label: rec.label,
        videoCount: rec.videoCount ?? folderFiles.length,
      };
    }
    return null;
  }

  async function serializeInfer(data) {
    if (!data?.file) return null;
    return {
      v: 1,
      mode: data.mode,
      label: data.label || data.file.name,
      file: await serializeFile(data.file),
    };
  }

  function deserializeInfer(rec) {
    if (!rec?.file) return null;
    const file = deserializeFile(rec.file);
    if (!file) return null;
    return { mode: rec.mode === "video" ? "video" : "image", file, label: rec.label || file.name };
  }

  async function serializeAutomation(data) {
    if (!data) return null;
    const out = { v: 1 };
    if (data.video?.file) {
      out.video = { label: data.video.label || data.video.file.name, file: await serializeFile(data.video.file) };
    }
    if (data.testImage?.file) {
      out.testImage = {
        label: data.testImage.label || data.testImage.file.name,
        file: await serializeFile(data.testImage.file),
      };
    }
    if (!out.video && !out.testImage) return null;
    return out;
  }

  function deserializeAutomation(rec) {
    if (!rec) return null;
    const out = {};
    if (rec.video?.file) {
      const file = deserializeFile(rec.video.file);
      if (file) out.video = { file, label: rec.video.label || file.name };
    }
    if (rec.testImage?.file) {
      const file = deserializeFile(rec.testImage.file);
      if (file) out.testImage = { file, label: rec.testImage.label || file.name };
    }
    return Object.keys(out).length ? out : null;
  }

  async function serializeTrain(data) {
    if (!data?.file) return null;
    return { v: 1, label: data.label || data.file.name, file: await serializeFile(data.file) };
  }

  function deserializeTrain(rec) {
    if (!rec?.file) return null;
    const file = deserializeFile(rec.file);
    if (!file) return null;
    return { file, label: rec.label || file.name };
  }

  async function persistNow(kind, taskId, memoryData) {
    if (!taskId) return;
    const k = key(kind, taskId);
    try {
      let payload = null;
      if (kind === "produce") payload = await serializeProduce(memoryData);
      else if (kind === "infer") payload = await serializeInfer(memoryData);
      else if (kind === "automation") payload = await serializeAutomation(memoryData);
      else if (kind === "train") payload = await serializeTrain(memoryData);
      if (payload) await idbSet(k, payload);
      else await idbDelete(k);
    } catch (e) {
      console.warn("DraftFileStore persist failed", kind, taskId, e);
    }
  }

  function schedulePersist(kind, taskId, getMemoryData) {
    if (!taskId) return;
    const tKey = key(kind, taskId);
    clearTimeout(persistTimers.get(tKey));
    persistTimers.set(
      tKey,
      setTimeout(() => {
        persistTimers.delete(tKey);
        const data = typeof getMemoryData === "function" ? getMemoryData() : getMemoryData;
        persistNow(kind, taskId, data).catch(() => {});
      }, 300)
    );
  }

  async function restore(kind, taskId) {
    const rec = await idbGet(key(kind, taskId));
    if (!rec) return null;
    if (kind === "produce") return deserializeProduce(rec);
    if (kind === "infer") return deserializeInfer(rec);
    if (kind === "automation") return deserializeAutomation(rec);
    if (kind === "train") return deserializeTrain(rec);
    return null;
  }

  async function removeTask(taskId, kind) {
    if (!taskId) return;
    if (kind) {
      await idbDelete(key(kind, taskId));
      return;
    }
    await Promise.all(["produce", "infer", "automation", "train"].map((k) => idbDelete(key(k, taskId))));
  }

  async function cloneTask(fromId, toId, kind) {
    if (!fromId || !toId || fromId === toId) return;
    const rec = await idbGet(key(kind, fromId));
    if (rec) await idbSet(key(kind, toId), rec);
  }

  async function prune(validTaskIds) {
    const valid = validTaskIds instanceof Set ? validTaskIds : new Set(validTaskIds || []);
    const keys = await idbAllKeys();
    await Promise.all(
      keys.map(async (k) => {
        const taskId = String(k).split(":").slice(1).join(":");
        if (!valid.has(taskId)) await idbDelete(k);
      })
    );
  }

  return {
    schedulePersist,
    persistNow,
    restore,
    removeTask,
    cloneTask,
    prune,
  };
})();
