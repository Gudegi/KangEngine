// Fetch only the assets for the selected example. Standalone viewers skip this module.
export async function startExample(parameters, localPhysics, withBytes, removeDirectory, stopped) {
  const name = parameters.get('gallery');
  if (parameters.get('ui') !== '0' || parameters.has('stream') ||
      ['drop', 'multi', 'robot'].includes(name) !== localPhysics)
    throw new Error('Open this scene from the example gallery.');

  const packaged = document.documentElement.dataset;
  const base = packaged.physics ? '../scene/' : packaged.clip ? '' : '../../gallery/';
  const settings = JSON.parse(new TextDecoder().decode(await read(base + 'gallery.json')));
  if (stopped()) return;
  if (!Object.hasOwn(settings, name)) throw new Error('Unknown gallery example.');
  viewer.config = settings[name];
  Module.FS.writeFile('/example.json', JSON.stringify(viewer.config));

  if (name === 'matching' || name === 'robot') {
    await startG1(name === 'matching');
  } else if (localPhysics) {
    if (parameters.has('clip') || parameters.has('scene'))
      throw new Error('Choose either local physics or a scene, clip or stream.');
    const start = name === 'multi' ? Module._viewer_multi_start : Module._viewer_drop_start;
    if (!start || !start()) throw new Error(viewer.inputError || 'PhysX startup failed.');
    viewer.showStatus('PhysX CPU · Shift + drag to pull');
  } else {
    await startScene();
  }

  async function read(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`Could not load ${path} (${response.status}).`);
    return new Uint8Array(await response.arrayBuffer());
  }

  async function startScene() {
    if (name === 'character') {
      const [model, motion] = await Promise.all([read(base + 'kw.xml'), read(base + 'character.kwalk')]);
      if (stopped()) return;
      Module.FS.writeFile('/kw.xml', model);
      try {
        withBytes(motion, pointer => {
          if (!Module._viewer_walk_start(pointer, motion.length))
            throw new Error(viewer.inputError || 'Could not load the KW walk.');
        });
      } finally {
        Module.FS.unlink('/kw.xml');
      }
    } else {
      if (!['hierarchy', 'materials', 'lighting'].includes(name))
        throw new Error('Unknown gallery scene.');
      const bytes = await read(base + name + '.kscene');
      if (stopped()) return;
      withBytes(bytes, pointer => {
        if (!Module['_viewer_' + name + '_start'](pointer, bytes.length))
          throw new Error(viewer.inputError || 'Could not open the example scene.');
      });
    }
    viewer.gallery = name;
  }

  async function startG1(matching) {
    if (matching && !Module._viewer_matching_start)
      throw new Error('Motion matching requires the scene viewer.');
    const {clip, physics} = document.documentElement.dataset;
    const packaged = !!(clip || physics);
    const base = packaged ? (matching ? '../rigid-body/g1/' : 'g1/') : '../../gallery/g1/';
    const xml = 'g1_29dof.xml';
    const [model, database] = await Promise.all([
      read(base + xml), matching ? read(packaged ? 'matching.kmm' : '../../gallery/matching.kmm') : null
    ]);
    const doc = new DOMParser().parseFromString(new TextDecoder().decode(model), 'text/xml');
    const meshes = await Promise.all([...doc.querySelectorAll('asset > mesh')].map(async mesh => {
      const name = mesh.getAttribute('file');
      if (!/^[\w.-]+\.stl$/i.test(name)) throw new Error('Invalid G1 mesh name.');
      return [name, await read(base + 'meshes/' + name)];
    }));
    if (stopped()) return;
    const fs = Module.FS;
    fs.mkdirTree('/g1/meshes');
    try {
      fs.writeFile('/g1/' + xml, model);
      for (const [name, bytes] of meshes) fs.writeFile('/g1/meshes/' + name, bytes);
      if (!matching) {
        if (!Module._viewer_robot_start())
          throw new Error(viewer.inputError || 'Could not start G1 control.');
        return;
      }
      withBytes(database, pointer => {
        if (!Module._viewer_matching_start(pointer, database.length))
          throw new Error(viewer.inputError || 'Could not start motion matching.');
      });
    } finally {
      removeDirectory(fs, '/g1');
    }
    viewer.showStatus('G1 motion matching');
  }
}
