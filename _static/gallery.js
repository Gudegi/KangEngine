(() => {
  const gallery = document.getElementById('ke-gallery');
  const root = new URL(gallery.dataset.root, location.href);
  const dialog = gallery.querySelector('dialog');
  const viewport = dialog.querySelector('.ke-viewport');
  const status = dialog.querySelector('[role=status]');
  const controls = dialog.querySelector('.ke-controls');
  const sliders = dialog.querySelector('.ke-sliders');
  const time = dialog.querySelector('.ke-time');
  const button = action => dialog.querySelector('[data-action=' + action + ']');
  const code = dialog.querySelector('.ke-code');
  const download = dialog.querySelector('.ke-source a');
  let session;

  function showSource(card) {
    const files = [...card.querySelectorAll('template')];
    const select = dialog.querySelector('.ke-source select');
    const title = dialog.querySelector('.ke-source strong');
    select.hidden = files.length === 1;
    title.hidden = !select.hidden;
    select.replaceChildren(...files.map(t => new Option(t.dataset.file)));
    select.onchange = () => showFile(files[select.selectedIndex]);
    showFile(files[0]);
  }

  function showFile(template) {
    URL.revokeObjectURL(download.href);
    dialog.querySelector('.ke-source strong').textContent = template.dataset.file;
    code.replaceChildren(template.content.cloneNode(true));
    const text = code.querySelector('pre').textContent;
    download.download = template.dataset.file;
    download.href = URL.createObjectURL(new Blob([text], {type: 'text/plain'}));
    const copy = button('copy');
    copy.textContent = 'Copy';
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(text);
        copy.textContent = 'Copied';
      } catch {
        window.getSelection().selectAllChildren(code.querySelector('pre'));
        copy.textContent = 'Selected';
      }
    };
    const lines = code.querySelectorAll('.hll');
    const focus = lines[lines.length - 1];
    code.scrollTop = 0;
    code.scrollTop = focus.getBoundingClientRect().top - code.getBoundingClientRect().top
      - code.clientHeight * 0.45;
  }

  function expand(active) {
    dialog.classList.toggle('expanded', active);
    button('full').setAttribute('aria-pressed', String(active));
    button('full').textContent = active ? 'Shrink' : 'Expand';
  }

  function dispose() {
    session?.abort();
    session = null;
    URL.revokeObjectURL(download.href);
    viewport.replaceChildren();
    button('view').before(time);
    sliders.replaceChildren();
    controls.hidden = true;
    expand(false);
  }

  button('close').onclick = () => dialog.close();
  button('full').onclick = () => expand(!dialog.classList.contains('expanded'));
  dialog.addEventListener('close', () => {
    if (!dialog.open) dispose();
  });

  function slider(title, min, max, step, format, apply) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    const output = document.createElement('output');
    output.setAttribute('aria-live', 'off');
    Object.assign(input, {type: 'range', min, max, step, value: 0});
    input.setAttribute('aria-label', title);
    label.append(title, input, output);
    sliders.append(label);
    function show(value) {
      input.value = value;
      output.value = format(value);
      input.setAttribute('aria-valuetext', output.value);
    }
    input.oninput = () => {
      show(input.valueAsNumber);
      apply(input.valueAsNumber);
    };
    show(0);
    return show;
  }

  function bindMovement(win, signal) {
    const {Module} = win;
    const keys = new Set();
    const touches = new Map();
    const pad = document.createElement('div');
    pad.className = 'ke-movement';
    const run = document.createElement('button');
    run.textContent = 'Run';
    run.setAttribute('aria-pressed', 'false');
    const held = key => keys.has(key) || [...touches.values()].includes(key);
    function move() {
      const sprint = keys.has('ShiftLeft') || keys.has('ShiftRight');
      const running = sprint || run.getAttribute('aria-pressed') === 'true';
      for (const b of pad.querySelectorAll('[data-key]'))
        b.setAttribute('aria-pressed', held(b.dataset.key));
      run.classList.toggle('held', sprint);
      Module._viewer_matching_move(held('KeyW') - held('KeyS'),
        held('KeyD') - held('KeyA'), running);
    }
    function clear() {
      keys.clear();
      touches.clear();
      move();
    }
    for (const letter of 'WASD') {
      const b = document.createElement('button');
      b.textContent = letter;
      b.dataset.key = 'Key' + letter;
      b.onpointerdown = event => {
        // Keep focus in the canvas when pressing a direction outside the iframe.
        event.preventDefault();
        b.setPointerCapture(event.pointerId);
        touches.set(event.pointerId, b.dataset.key);
        move();
      };
      b.onlostpointercapture = event => {
        touches.delete(event.pointerId);
        move();
      };
      b.onkeydown = event => {
        if (event.code === 'Space' || event.code === 'Enter') {
          event.preventDefault();
          keys.add(b.dataset.key);
          move();
        }
      };
      b.onkeyup = b.onblur = () => { keys.delete(b.dataset.key); move(); };
      pad.append(b);
    }
    run.onclick = () => {
      run.setAttribute('aria-pressed', run.getAttribute('aria-pressed') !== 'true');
      move();
    };
    pad.append(run, time);
    sliders.append(pad);
    function handle(event) {
      const down = event.type === 'keydown';
      if (down && (event.ctrlKey || event.altKey || event.metaKey)) return;
      if (event.code === 'Escape' && down && event.view === win) {
        dialog.close();
        return;
      }
      if (!['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ShiftLeft', 'ShiftRight'].includes(event.code)) return;
      event.stopPropagation();
      if (!event.code.startsWith('Shift')) event.preventDefault();
      if (event.repeat) return;
      if (down) keys.add(event.code);
      else keys.delete(event.code);
      move();
    }
    for (const target of [window, win]) {
      target.addEventListener('keydown', handle, {signal, capture: true});
      target.addEventListener('keyup', handle, {signal, capture: true});
    }
    window.addEventListener('blur', clear, {signal});
    win.addEventListener('blur', () => { keys.clear(); move(); }, {signal});
    clear();
    return () => {
      run.setAttribute('aria-pressed', 'false');
      clear();
      Module._viewer_playback(3, 0);
    };
  }

  function option(title, type, apply) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    label.className = 'ke-option';
    input.type = type;
    input.setAttribute('aria-label', title);
    input.oninput = apply;
    label.append(input, title);
    sliders.append(label);
    return input;
  }

  function bindScene(key, {Module, viewer}) {
    if (key === 'materials') {
      const lights = option('Local lights', 'checkbox', () => Module._viewer_local_lights(lights.checked));
      lights.checked = viewer.config.lights;
      return () => {
        lights.checked = viewer.config.lights;
        Module._viewer_local_lights(lights.checked);
      };
    }
    if (key === 'lighting') {
      let exposure;
      const show = slider('Exposure', 0.2, 2.5, 0.01, x => x.toFixed(2), value => {
        exposure = value;
        Module._viewer_studio(aces.checked, value);
      });
      const aces = option('ACES tone mapping', 'checkbox',
        () => Module._viewer_studio(aces.checked, exposure));
      function reset() {
        aces.checked = viewer.config.aces;
        exposure = viewer.config.exposure;
        show(exposure);
        Module._viewer_studio(aces.checked, exposure);
      }
      reset();
      return reset;
    }

    let x, tilt, scale;
    const move = slider('Parent X', -2, 3, 0.01, n => n.toFixed(2) + ' m', n => { x = n; update(); });
    const rotate = slider('Tilt', -90, 90, 1, n => n + '°', n => { tilt = n; update(); });
    const resize = slider('Scale', 0.25, 1.5, 0.01, n => n.toFixed(2) + '×', n => { scale = n; update(); });
    sliders.append(time);
    function update() {
      Module._viewer_hierarchy(x, tilt, scale);
      const {local, world} = viewer.child;
      const xyz = v => '(' + v.map(n => Number(n.toFixed(2))).join(', ') + ')';
      time.value = '/box/box2 · Local ' + xyz(local) + ' · World ' + xyz(world);
    }
    function reset() {
      x = viewer.config.x;
      tilt = 0;
      scale = 1;
      move(x);
      rotate(tilt);
      resize(scale);
      update();
    }
    reset();
    return reset;
  }

  function bindWalk(Module, seek, {count, speed: initialSpeed}) {
    const position = slider('Frame', 0, count - 1, 1, n => n, seek);
    let rate = initialSpeed;
    const speed = slider('Speed', 0, 4, 0.1, x => x.toFixed(1) + '×', value => {
      rate = value;
      update();
    });
    const stationary = option('In place', 'checkbox', update);
    const skeleton = option('Skeleton', 'checkbox', update);
    function update() {
      Module._viewer_walk_options(rate, stationary.checked, skeleton.checked);
    }
    speed(rate);
    return {position, reset() {
      rate = initialSpeed;
      speed(rate);
      stationary.checked = skeleton.checked = false;
      update();
      seek(0);
    }};
  }

  function bind(card, frame, signal) {
    const {viewer, Module, sceneInput} = frame.contentWindow;
    const key = card.dataset.example;
    const live = !!viewer.physics;
    const matching = !!viewer.matching;
    const animated = live || matching || !!viewer.walk;
    const initial = viewer.getCamera();
    const [x, y, z] = initial.position.map((v, i) => v - initial.target[i]);
    const distance = Math.hypot(x, y, z);
    const yUp = key === 'hierarchy';
    const setView = () => viewer.setOrbit(Math.atan2(x, yUp ? z : -y),
      Math.asin((yUp ? y : z) / distance), distance,
      matching ? viewer.matching.target : initial.target);
    time.value = '';
    time.hidden = !animated && !yUp;
    for (const action of ['play', 'step']) button(action).hidden = !animated;
    const seek = n => Module._viewer_playback(2, n);
    const physics = action => Module._viewer_physics_control(action);
    const playing = () => matching ? !viewer.matching.paused
      : live ? !viewer.physics.paused : viewer.walk.playing;
    const targets = [];
    let walk;
    let resetInputs;
    let resetFrame;
    let pending = [];
    let resetMovement;

    // PhysX replaces its actors on the next frame. Apply new input to those actors.
    function onPhysics(action) {
      if (viewer.frames === resetFrame) pending.push(action);
      else action();
    }

    if (key === 'robot') {
      const config = viewer.config;
      function joint(title, name) {
        const index = config.names.indexOf(name);
        const [lo, hi] = config.limits[index];
        const show = slider(title, Math.ceil(lo * 100) / 100, Math.floor(hi * 100) / 100,
          0.01, x => x.toFixed(2), value => onPhysics(() => {
          animate.checked = false;
          const ok = sceneInput.withText(name, ptr => Module._viewer_drive_target(ptr, value));
          if (ok) physics(1);
          else status.textContent = 'Could not set the target for ' + title + '.';
        }));
        targets.push(() => show(config.targets[index]));
      }
      joint('Shoulder pitch', 'left_shoulder_pitch_joint');
      joint('Elbow', 'left_elbow_joint');
      const animate = option('Animate', 'checkbox', () => onPhysics(() => {
        Module._viewer_animate(animate.checked);
        if (animate.checked) physics(1);
      }));
      resetInputs = () => {
        animate.checked = config.animate;
        targets.forEach(reset => reset());
      };
      resetInputs();
    } else if (matching) {
      resetMovement = bindMovement(frame.contentWindow, signal);
    } else if (viewer.walk) {
      walk = bindWalk(Module, seek, viewer.walk);
      resetInputs = walk.reset;
    } else if (!live) {
      resetInputs = bindScene(key, frame.contentWindow);
    }

    button('play').onclick = () => {
      if (live) onPhysics(() => physics(playing() ? 0 : 1));
      else Module._viewer_playback(playing() ? 0 : 1, 0);
    };
    button('step').onclick = () => {
      if (live) onPhysics(() => physics(2));
      else if (matching) Module._viewer_playback(2, 0);
      else seek((viewer.walk.frame + 1) % viewer.walk.count);
    };
    button('reset').onclick = () => {
      if (live) {
        resetFrame = viewer.frames;
        pending = [];
        physics(3);
      } else if (matching) resetMovement();
      resetInputs?.();
    };
    button('view').onclick = setView;

    let lastTick;
    function refresh() {
      if (signal.aborted) return;
      if (viewer.error || viewer.inputError) {
        status.textContent = viewer.error || viewer.inputError;
        controls.hidden = true;
        return;
      }
      if (!animated) return;
      if (pending.length && viewer.frames !== resetFrame) {
        pending.forEach(action => action());
        pending = [];
      }
      const label = playing() ? 'Pause' : 'Play';
      if (button('play').textContent !== label) button('play').textContent = label;
      const tick = matching ? viewer.matching.steps : live ? viewer.physics.steps : viewer.walk.frame;
      if (lastTick !== tick) {
        if (matching) {
          const {name, cost, frame} = viewer.matching;
          time.value = name + ' · Frame ' + frame + ' · Cost ' + cost.toFixed(2);
        } else if (key === 'multi') {
          const {low, high} = viewer.physics;
          time.value = (tick / viewer.physics.hz).toFixed(2) + ' s · Low ' + low.toFixed(2) +
            ' · High ' + high.toFixed(2) + ' m/s';
        } else if (live) {
          time.value = key === 'drop' ? 'Height ' + viewer.physics.z.toFixed(2) + ' m' : 'Step ' + tick;
        } else {
          time.value = (tick / viewer.walk.fps).toFixed(2) + ' s';
          walk.position(tick);
        }
        lastTick = tick;
      }
      requestAnimationFrame(refresh);
    }
    status.textContent = '';
    controls.hidden = false;
    frame.style.visibility = 'visible';
    refresh();
    signal.addEventListener('abort', () => {
      for (const action of ['play', 'step', 'reset', 'view']) button(action).onclick = null;
    });
  }

  async function load(card, signal) {
    if (!/^https?:$/.test(location.protocol)) throw Error('Serve the documentation over localhost or HTTPS to run this example.');
    if (!navigator.gpu) throw Error('Open this page in a WebGPU browser over HTTPS or localhost.');
    const key = card.dataset.example;
    const live = ['robot', 'drop', 'multi'].includes(key);
    const url = new URL('demos/' + (live ? 'rigid-body/' : 'scene/'), root);
    const manifest = await fetch(new URL('manifest.json', url), {signal});
    if (!manifest.ok) throw Error('This copy of the documentation does not include the web demos.');
    signal.throwIfAborted();
    url.searchParams.set('ui', '0');
    url.searchParams.set('gallery', key);
    const frame = document.createElement('iframe');
    frame.title = dialog.querySelector('strong').textContent;
    frame.style.visibility = 'hidden';
    frame.src = url;
    viewport.replaceChildren(frame);
    const win = frame.contentWindow;

    async function ready(condition) {
      const start = performance.now();
      while (!condition(win.viewer)) {
        if (win.viewer?.error || win.viewer?.inputError) throw Error(win.viewer.error || win.viewer.inputError);
        if (performance.now() - start > 60000) throw Error('Loading timed out. Close the example and try again.');
        await new Promise(resolve => setTimeout(resolve, 40));
        signal.throwIfAborted();
      }
    }
    await ready(v => v?.frames && (live ? v.physics : key === 'matching' ? v.matching
      : key === 'character' ? v.walk : v.gallery === key));
    bind(card, frame, signal);
  }

  function open(card, run) {
    // A close event can still be queued when a second card opens.
    if (session) dispose();
    dialog.querySelector('#ke-demo-title').textContent = card.querySelector('strong').textContent;
    dialog.querySelector('#ke-demo-hint').textContent = card.dataset.hint;
    const poster = card.querySelector('img').cloneNode();
    viewport.replaceChildren(poster);
    status.textContent = '';
    dialog.showModal();
    dialog.scrollTop = 0;
    showSource(card);
    session = new AbortController();
    const {signal} = session;

    function start() {
      status.textContent = 'Loading 3D scene…';
      load(card, signal).catch(error => {
        if (signal.aborted) return;
        session.abort();
        viewport.replaceChildren(poster);
        status.textContent = error.message;
      });
    }
    if (run) start();
    else {
      const play = document.createElement('button');
      play.type = 'button';
      play.textContent = 'Run in browser';
      play.onclick = start;
      status.append(play);
    }
  }

  for (const card of gallery.querySelectorAll('.ke-card')) {
    card.querySelector('.ke-launch').onclick = () => open(card, true);
    const viewCode = card.querySelector('.ke-view-code');
    if (viewCode) viewCode.onclick = () => open(card, false);
  }
})();
