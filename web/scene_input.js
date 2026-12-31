// Loading and transport only; decoding and rendering stay in C++.
window.sceneInput = (() => {
  let socket, retry, stopped = false;
  let controls, controlRetry, poll, pending = false, requestId = 0;
  let pendingAction = '', queuedEdit;
  const encoder = new TextEncoder();
  const primLabels = {
    ROOT: 'Root', XFORM: 'Xform', MESH: 'Mesh', MESH_INSTANCE: 'MeshInstance',
    CAMERA: 'Camera', LIGHT: 'Light', RESOURCE: 'Resource',
  };
  function withBytes(bytes, callback) {
    const pointer = Module._malloc(bytes.byteLength);
    if (!pointer) throw new Error('Could not allocate panel input.');
    try {
      Module.HEAPU8.set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), pointer);
      return callback(pointer);
    } finally { Module._free(pointer); }
  }
  function withText(text, callback) {
    return withBytes(encoder.encode(text + '\0'), callback);
  }
  // Keep these bits aligned with NodeFlag in viewer_panels.cpp.
  const nodeFlag = {
    Visible: 1 << 0,
    Active: 1 << 1,
    Effective: 1 << 2,
    External: 1 << 3,
    HasMaterial: 1 << 4,
    HasLight: 1 << 5,
    Removable: 1 << 6,
    HasRender: 1 << 7,
    DoubleSided: 1 << 8,
    CastsShadow: 1 << 9,
    HasCamera: 1 << 10,
    Orthographic: 1 << 11,
    UnusedResource: 1 << 12,
  };
  const matrixBytes = 16 * Float32Array.BYTES_PER_ELEMENT;
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const defaultMaterial = [1, 1, 1, 1, 0, 0.5, 0, 0, 0];
  const defaultLight = [1, 1, 1, 1];
  const defaultCamera = [45, 0.1, 100];
  // addNode copies the matrices, properties and UTF-8 strings synchronously.
  const materialOffset = 2 * identity.length;
  const lightOffset = materialOffset + defaultMaterial.length;
  const cameraOffset = lightOffset + defaultLight.length;
  const policyOffset = cameraOffset + defaultCamera.length;
  const values = new Float32Array(policyOffset + 1);
  const valueBytes = new Uint8Array(values.buffer);
  let panelBuffer = 0, panelCapacity = 0;

  function writeMatrix(matrix, offset) {
    if (!matrix) return values.set(identity, offset);
    for (let row = 0; row < 4; ++row) values.set(matrix[row], offset + row * 4);
  }

  function panelState(state) {
    let cursor;
    function writeText(text) {
      const pointer = cursor;
      const heap = Module.HEAPU8;
      const {written} = encoder.encodeInto(text, heap.subarray(pointer));
      cursor += written;
      heap[cursor++] = 0;
      return pointer;
    }

    Module._viewer_ui_state(state.mode, state.paused, state.reset, state.hotkeys, state.truncated);
    for (const node of state.prims) {
      const flags =
        (node.visible ? nodeFlag.Visible : 0) |
        (node.active ? nodeFlag.Active : 0) |
        (node.effective_render_state ? nodeFlag.Effective : 0) |
        (node.transform_source === 'ExternalBuffer' ? nodeFlag.External : 0) |
        (node.material !== null ? nodeFlag.HasMaterial : 0) |
        (node.light !== null ? nodeFlag.HasLight : 0) |
        (node.removable ? nodeFlag.Removable : 0) |
        (node.render ? nodeFlag.HasRender : 0) |
        (node.render?.double_sided ? nodeFlag.DoubleSided : 0) |
        (node.render?.casts_shadow ? nodeFlag.CastsShadow : 0) |
        (node.camera ? nodeFlag.HasCamera : 0) |
        (node.orthographic ? nodeFlag.Orthographic : 0) |
        (node.resource?.usage_count === 0 ? nodeFlag.UnusedResource : 0);
      const details = [
        node.resource && `${node.resource.type} #${node.resource.handle}  ${node.resource.display_name}\n${node.resource.uri}`,
        node.resources.mesh != null && `Mesh #${node.resources.mesh}`,
        node.resources.material != null && `Material #${node.resources.material}`,
        ...node.physics,
      ].filter(Boolean).join('\n');
      writeMatrix(node.local_matrix, 0);
      writeMatrix(node.world_matrix, 16);
      values.set(node.material || defaultMaterial, materialOffset);
      values.set(node.light || defaultLight, lightOffset);
      values.set(node.camera || defaultCamera, cameraOffset);
      values[policyOffset] = node.manipulation ?? -1;

      const label = primLabels[node.type] || node.type;
      const role = node.role || label;
      // UTF-8 uses at most three bytes per UTF-16 code unit, plus one NUL per string.
      const units = node.path.length + label.length + node.batch_id.length +
        node.instance_id.length + details.length + role.length;
      const required = values.byteLength + 3 * units + 6;
      if (required > panelCapacity) {
        const capacity = Math.max(required, 2 * panelCapacity);
        const buffer = Module._malloc(capacity);
        if (!buffer) throw new Error('Could not allocate panel input.');
        Module._free(panelBuffer);
        panelBuffer = buffer;
        panelCapacity = capacity;
      }
      Module.HEAPU8.set(valueBytes, panelBuffer);
      cursor = panelBuffer + values.byteLength;
      Module._viewer_ui_node(writeText(node.path), writeText(label), node.depth, flags,
        panelBuffer, panelBuffer + matrixBytes, writeText(node.batch_id), writeText(node.instance_id),
        panelBuffer + 2 * matrixBytes, writeText(details), writeText(role));
    }
    withText(state.selected, selected => withText(state.target, target =>
      Module._viewer_ui_end_state(selected, target)));
  }
  function command(action, path = '', visible = true, values = undefined, target = undefined) {
    if (controls?.readyState !== WebSocket.OPEN || stopped) return;
    if (pending) {
      // Status polling must not cancel a drag or discard its Apply click.
      if ((action !== 'status' && pendingAction === 'status') ||
          (action === 'gizmo' && pendingAction === 'gizmo')) {
        queuedEdit = [action, path, visible, values, target];
        Module._viewer_ui_pending(1);
      }
      return;
    }
    pending = true;
    pendingAction = action;
    Module._viewer_ui_pending(action !== 'status');
    controls.send(JSON.stringify({id: ++requestId, command: action, path, visible, values, target}));
  }
  function connectControls(address) {
    if (stopped) return;
    controls = new WebSocket(address);
    controls.onopen = () => command('status');
    controls.onmessage = event => {
      try {
        const reply = JSON.parse(event.data);
        if (reply.id !== requestId) throw new Error('Panel response does not match its request.');
        pending = false;
        pendingAction = '';
        if (reply.ok) panelState(reply.state);
        withText(reply.ok ? '' : reply.error, error => Module._viewer_ui_error(error));
        const next = queuedEdit;
        queuedEdit = undefined;
        if (next && reply.ok) command(...next);
        else Module._viewer_ui_pending(0);
        clearTimeout(poll);
        poll = setTimeout(() => command('status'), 500);
      } catch (error) {
        withText(String(error), text => Module._viewer_ui_error(text));
        controls.close(1003, 'Invalid panel response');
      }
    };
    controls.onclose = () => {
      pending = false;
      pendingAction = '';
      queuedEdit = undefined;
      clearTimeout(poll);
      Module._viewer_ui_disconnected();
      if (!stopped && viewer.state !== 'failed')
        controlRetry = setTimeout(() => connectControls(address), 1000);
    };
  }
  function apply(buffer) {
    const bytes = new Uint8Array(buffer);
    if (bytes.length < 68 || bytes.length > 64 * 1024 * 1024)
      throw new Error('Scene packet must be between 68 bytes and about 67 MB.');
    const pointer = Module._malloc(bytes.length);
    if (!pointer) throw new Error('Could not allocate scene input.');
    try {
      Module.HEAPU8.set(bytes, pointer);
      if (!Module._viewer_apply(pointer, bytes.length))
        throw new Error(viewer.inputError || 'Scene input was rejected.');
    } finally {
      Module._free(pointer);
    }
  }
  function openScene(bytes, directory = '') {
    if (bytes.length > 64 * 1024 * 1024) throw new Error('Scene exceeds the limit of about 67 MB.');
    if (String.fromCharCode(...bytes.subarray(0, 4)) === 'KSCN') {
      apply(bytes);
      return 'Render packet (view only)';
    }
    const opened = withText(directory, path => withBytes(bytes, pointer =>
      Module._viewer_open_editor(pointer, bytes.length, path)));
    if (!opened)
      throw new Error(viewer.inputError || 'Open editor files in the scene viewer.');
    return 'Scene loaded';
  }
  function connect(address) {
    if (stopped) return;
    socket = new WebSocket(address);
    socket.binaryType = 'arraybuffer';
    socket.onopen = () => viewer.showStatus('Connected');
    socket.onmessage = event => {
      try {
        if (!(event.data instanceof ArrayBuffer)) throw new Error('Expected a binary scene packet.');
        apply(event.data);
        // Echo the exact uint64 sequence bytes; never round identities through Number.
        socket.send(event.data.slice(12, 20));
      } catch (error) {
        stopped = true;
        viewer.inputError = String(error);
        viewer.showStatus(viewer.inputError, true);
        socket.close(1003, 'Scene input rejected');
      }
    };
    socket.onclose = () => {
      if (!stopped && viewer.state !== 'failed') {
        viewer.showStatus('Reconnecting…', true);
        retry = setTimeout(() => connect(address), 1000);
      }
    };
  }
  let localReady = false, importing = false, resolveModel;
  function selectModel(index) {
    resolveModel?.(index);
    resolveModel = undefined;
  }
  function download(blob, name) {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  }
  function saveEditor(pointer, size) {
    download(new Blob([Module.HEAPU8.subarray(pointer, pointer + size)]), 'scene.kscene');
  }
  function savePNG(pointer, width, height, name = 'camera.png') {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d');
    const image = context.createImageData(width, height);
    const pixels = Module.HEAPU8;
    for (let i = 0; i < image.data.length; i += 4) {
      image.data[i] = pixels[pointer++];
      image.data[i + 1] = pixels[pointer++];
      image.data[i + 2] = pixels[pointer++];
      image.data[i + 3] = 255;
    }
    context.putImageData(image, 0, 0);
    canvas.toBlob(blob => blob ? download(blob, name) : viewer.showStatus('PNG encoding failed', true));
  }
  function chooseFiles(folder) {
    if (!localReady || importing || stopped) return;
    const input = document.createElement('input');
    input.type = 'file';
    input.multiple = true;
    input.webkitdirectory = folder;
    input.onchange = () => importFiles([...input.files]);
    input.click();
  }
  function removeDirectory(fs, path) {
    if (!fs.analyzePath(path).exists) return;
    for (const name of fs.readdir(path)) {
      if (name === '.' || name === '..') continue;
      const child = path + '/' + name;
      if (fs.isDir(fs.stat(child).mode)) removeDirectory(fs, child);
      else fs.unlink(child);
    }
    fs.rmdir(path);
  }
  async function importFiles(files) {
    if (!localReady || importing || stopped || !files.length) return;
    importing = true;
    const fs = Module.FS;
    try {
      if (files.length > 1024 || files.reduce((sum, file) => sum + file.size, 0) > 64 * 1024 * 1024)
        throw new Error('Select up to 1,024 files totaling no more than about 67 MB.');
      const paths = files.map(file => file.webkitRelativePath || file.name);
      if (new Set(paths).size !== paths.length ||
          paths.some(path => path.includes('\\') || path.split('/').some(p => !p || p === '.' || p === '..')))
        throw new Error('Expected unique relative file paths.');
      const scenes = paths.filter(path => /\.kscene$/i.test(path));
      let roots = scenes;
      if (!roots.length) roots = paths.filter(path => /\.(xml|mjcf|urdf|fbx)$/i.test(path));
      if (!roots.length) roots = paths.filter(path => /\.(obj|stl|ply)$/i.test(path));
      if (!roots.length) throw new Error('Expected .kscene, OBJ, STL, PLY, FBX, MJCF or URDF.');
      let model = roots[0];
      if (roots.length > 1) {
        if (new URLSearchParams(location.search).get('ui') === '0')
          throw new Error('Enable the panel to choose among multiple models.');
        for (const root of roots.sort()) withText(root, path => Module._viewer_asset_option(path));
        const choice = await new Promise(resolve => { resolveModel = resolve; });
        if (choice < 0) return;
        model = roots[choice];
      }
      viewer.showStatus('Opening ' + model, true);
      // MEMFS is private to this page. The collector owns decoded data after import.
      for (const [index, file] of files.entries()) {
        const path = '/import/' + paths[index];
        fs.mkdirTree(path.slice(0, path.lastIndexOf('/')));
        fs.writeFile(path, new Uint8Array(await file.arrayBuffer()));
      }
      if (stopped) return;
      const path = '/import/' + model;
      let status = model;
      if (scenes.length) {
        status = openScene(fs.readFile(path), path.slice(0, path.lastIndexOf('/')));
      } else if (!withText(path, pointer => Module._viewer_import(pointer))) {
        throw new Error(viewer.inputError || 'Asset could not be opened.');
      }
      viewer.asset = model;
      viewer.showStatus(status);
    } catch (error) {
      viewer.inputError = String(error);
      viewer.showStatus(viewer.inputError, true);
    } finally {
      importing = false;
      removeDirectory(fs, '/import');
      removeDirectory(fs, '/tmp/kangengine/fbx_embedded_textures');
    }
  }
  window.addEventListener('dragover', event => event.preventDefault());
  window.addEventListener('drop', event => {
    event.preventDefault();
    importFiles([...event.dataTransfer.files]);
  });

  async function start() {
    const parameters = new URLSearchParams(location.search);
    const embedded = parameters.has('gallery');
    // An explicit scene or editor request takes precedence over the demo default.
    const demo = parameters.has('scene') || parameters.get('editor') === '1'
      ? '0' : document.documentElement.dataset.physics;
    const localPhysics = (parameters.get('physics') ?? demo) === '1';
    try {
      if (embedded) {
        const {startExample} = await import('./examples.js');
        await startExample(parameters, localPhysics, withBytes, removeDirectory, () => stopped);
      } else if (localPhysics) {
        if (['stream', 'clip', 'scene'].some(key => parameters.has(key)))
          throw new Error('Choose either local physics or a scene, clip or stream.');
        if (!Module._viewer_physics_start)
          throw new Error('This build has no PhysX. Use the PhysX-enabled viewer.');
        if (!Module._viewer_physics_start()) throw new Error(viewer.inputError || 'PhysX startup failed.');
        viewer.showStatus('PhysX CPU · Shift + drag to pull');
      } else if (parameters.has('stream')) {
        const url = new URL(parameters.get('stream'), location.href);
        if (url.protocol === 'http:') url.protocol = 'ws:';
        if (url.protocol === 'https:') url.protocol = 'wss:';
        connect(url.href);
        const controlURL = new URL('control', url);
        if (parameters.get('ui') !== '0') connectControls(controlURL.href);
      } else if (parameters.has('clip') ||
                 (!parameters.has('scene') && parameters.get('editor') !== '1' && document.documentElement.dataset.clip)) {
        const response = await fetch(new URL(parameters.get('clip') || document.documentElement.dataset.clip, location.href));
        if (!response.ok) throw new Error(`Motion download failed (${response.status}).`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (bytes.length < 16 || bytes.length > 512 * 1024 * 1024) throw new Error('Motion file is truncated or exceeds the limit of about 537 MB.');
        withBytes(bytes, pointer => {
          if (!Module._viewer_load_clip(pointer, bytes.length)) throw new Error(viewer.inputError);
        });
        viewer.showStatus('Recorded motion loaded');
      } else if (parameters.has('scene')) {
        const response = await fetch(new URL(parameters.get('scene'), location.href));
        if (!response.ok) throw new Error(`Scene download failed (${response.status}).`);
        viewer.showStatus(openScene(new Uint8Array(await response.arrayBuffer())));
      } else {
        Module._viewer_demo();
      }
    } catch (error) {
      viewer.inputError = String(error);
      viewer.showStatus(viewer.inputError, true);
    } finally {
      localReady = !embedded && !parameters.has('stream') && !(localPhysics && viewer.inputError);
    }
  }
  function close() {
    stopped = true;
    selectModel(-1);
    clearTimeout(retry);
    clearTimeout(controlRetry);
    clearTimeout(poll);
    socket?.close();
    controls?.close();
    if (panelBuffer) Module._free(panelBuffer);
    panelBuffer = panelCapacity = 0;
  }
  return {start, apply, close, command, withText, chooseFiles, importFiles, selectModel, savePNG, saveEditor};
})();
