/* Owl Builders Level 1. The owl picks every piece. The camera stays guided. */
(function () {
  "use strict";

  var TOKEN_KEY = "owl-builders-player";
  var MUTE_KEY = "owl-builders-muted";
  var audioBase = document.body.getAttribute("data-audio-base") || "/static/owl_builders/audio";
  var manifest = {};
  var memoryToken = "";
  var state = null;
  var csrf = "";
  var busy = false;
  var playToken = 0;
  var currentAudio = null;
  var resumeClip = null;
  var mode = "guided";
  var draft = null;
  var dragging = false;
  var grab = null;
  var renderer = null;
  var scene = null;
  var camera = null;
  var lockedGroup = null;
  var ghostGroup = null;
  var activeGroup = null;
  var raycaster = null;
  var ground = null;
  var pointer = new THREE.Vector2();
  var lastPieces = "";
  var opusOk = null;

  var caption = document.getElementById("caption");
  var stepLabel = document.getElementById("step-label");
  var pieceLabel = document.getElementById("piece-label");
  var homeTitle = document.getElementById("home-title");
  var canvas = document.getElementById("scene");
  var beginBtn = document.getElementById("begin");
  var placeBtn = document.getElementById("place");
  var ownBtn = document.getElementById("own");
  var againBtn = document.getElementById("again");
  var replayBtn = document.getElementById("replay");
  var muteBtn = document.getElementById("mute");
  var soon = document.getElementById("coming-soon");
  var soonBack = document.getElementById("soon-back");
  var deleteBtn = document.getElementById("delete-builds");
  var deletePanel = document.getElementById("delete-confirm");
  var deleteYes = document.getElementById("delete-yes");
  var deleteNo = document.getElementById("delete-no");
  var fallback = document.getElementById("webgl-fallback");
  var startScreen = document.getElementById("start-screen");
  var startHeading = document.getElementById("start-heading");
  var startNote = document.getElementById("start-note");
  var startPlay = document.getElementById("start-play");
  var startResume = document.getElementById("start-resume");
  var startFresh = document.getElementById("start-fresh");
  var freshPanel = document.getElementById("fresh-confirm");
  var freshYes = document.getElementById("fresh-yes");
  var freshNo = document.getElementById("fresh-no");

  var STEP_LABEL = {
    intro: "Let's begin",
    wall_1: "Wall one",
    wall_2: "Wall two",
    wall_3: "Wall three",
    wall_4: "Close the room",
    floor: "The floor",
    door: "The door",
    roof: "The roof",
    celebrate: "Your home"
  };

  function readManifest() {
    try {
      var node = document.getElementById("owl-builders-manifest");
      manifest = JSON.parse(node.textContent || "{}");
    } catch (err) {
      manifest = {};
    }
  }

  function readStoredToken() {
    var existing = "";
    try { existing = localStorage.getItem(TOKEN_KEY) || ""; } catch (err) { existing = ""; }
    if (/^[A-Za-z0-9_-]{32,128}$/.test(existing)) return existing;
    return "";
  }

  function playerToken() {
    if (memoryToken) return memoryToken;
    var existing = readStoredToken();
    if (existing) {
      memoryToken = existing;
      return memoryToken;
    }
    var bytes = new Uint8Array(32);
    crypto.getRandomValues(bytes);
    var binary = "";
    for (var i = 0; i < bytes.length; i += 1) binary += String.fromCharCode(bytes[i]);
    memoryToken = btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
    try { localStorage.setItem(TOKEN_KEY, memoryToken); } catch (err) { /* keep it in memory */ }
    return memoryToken;
  }

  function muted() {
    try { return localStorage.getItem(MUTE_KEY) === "1"; } catch (err) { return false; }
  }

  function setMuted(value) {
    try { localStorage.setItem(MUTE_KEY, value ? "1" : "0"); } catch (err) { /* ignore */ }
    muteBtn.setAttribute("aria-pressed", value ? "true" : "false");
    muteBtn.setAttribute("aria-label", value ? "Unmute" : "Mute");
    muteBtn.classList.toggle("is-muted", !!value);
    var label = muteBtn.querySelector(".btn-label");
    if (label) label.textContent = value ? "Unmute" : "Mute";
    if (value) {
      if (currentAudio) {
        try { currentAudio.pause(); } catch (err) { /* already stopped */ }
      }
      return;
    }
    if (currentAudio && currentAudio.paused && !currentAudio.ended) {
      var again = currentAudio.play();
      if (again && again.catch) again.catch(function () {});
      return;
    }
    if (resumeClip) {
      var clip = resumeClip;
      resumeClip = null;
      playOne(clip.id, clip.done);
    }
  }

  function showAudioControls(on) {
    replayBtn.hidden = !on;
    muteBtn.hidden = !on;
  }

  function syncOverlay() {
    var open = (startScreen && !startScreen.hidden)
      || (freshPanel && !freshPanel.hidden)
      || (deletePanel && !deletePanel.hidden)
      || (soon && !soon.hidden);
    if (canvas) canvas.style.pointerEvents = open ? "none" : "auto";
  }

  function clipText(id) {
    var clip = manifest.clips && manifest.clips[id];
    return clip && clip.text ? clip.text : "";
  }

  function promptsFor(step) {
    var block = (manifest.steps && manifest.steps[step]) || {};
    var ids = [];
    if (block.prompt) ids.push(block.prompt);
    (block.follow || []).forEach(function (id) { ids.push(id); });
    return ids;
  }

  function canOpus() {
    if (opusOk !== null) return opusOk;
    var probe = document.createElement("audio");
    opusOk = probe.canPlayType('audio/ogg; codecs="opus"') !== "";
    return opusOk;
  }

  function audioUrl(id, ext) {
    return audioBase + "/" + encodeURIComponent(id) + "." + ext;
  }

  function preload(id) {
    if (!id) return;
    try {
      var warm = new Audio(audioUrl(id, canOpus() ? "opus" : "mp3"));
      warm.preload = "auto";
      warm.load();
    } catch (err) { /* text still shows */ }
  }

  function haltAudio() {
    var audio = currentAudio;
    if (!audio) return;
    audio.onended = null;
    audio.onerror = null;
    try { audio.pause(); } catch (err) { /* already stopped */ }
    currentAudio = null;
  }

  function stopVoice() {
    playToken += 1;
    resumeClip = null;
    haltAudio();
  }

  function playList(ids) {
    var token = ++playToken;
    resumeClip = null;
    haltAudio();
    var index = 0;
    function next() {
      if (token !== playToken) return;
      if (!ids || index >= ids.length) return;
      var id = ids[index];
      index += 1;
      playOne(id, next);
    }
    if (ids && ids.length > 1) preload(ids[1]);
    next();
  }

  function playOne(id, done) {
    var token = playToken;
    var text = clipText(id);
    if (text) caption.textContent = text;
    if (!id) {
      if (done) done();
      return;
    }
    if (muted() || token !== playToken) {
      if (token === playToken) resumeClip = { id: id, done: done };
      return;
    }
    var triedMp3 = !canOpus();
    var audio;
    try {
      audio = new Audio(audioUrl(id, triedMp3 ? "mp3" : "opus"));
    } catch (err) {
      if (done) done();
      return;
    }
    var settled = false;
    function finish() {
      if (settled) return;
      settled = true;
      if (currentAudio === audio) currentAudio = null;
      if (token !== playToken) return;
      if (done) done();
    }
    currentAudio = audio;
    audio.preload = "auto";
    audio.onended = finish;
    audio.onerror = function () {
      if (triedMp3) {
        finish();
        return;
      }
      triedMp3 = true;
      try {
        var mp3 = new Audio(audioUrl(id, "mp3"));
        mp3.onended = finish;
        mp3.onerror = finish;
        if (currentAudio === audio) currentAudio = mp3;
        audio = mp3;
        var retry = mp3.play();
        if (retry && retry.catch) retry.catch(finish);
      } catch (err) {
        finish();
      }
    };
    var started;
    try {
      started = audio.play();
    } catch (err) {
      finish();
      return;
    }
    if (started && started.then) {
      started.then(function () {
        if (token !== playToken) {
          try { audio.pause(); } catch (err) { /* replaced */ }
          return;
        }
        if (muted()) {
          try { audio.pause(); } catch (err) { /* already stopped */ }
        }
      }).catch(function () {
        finish();
      });
    }
  }

  function show(data) {
    state = data;
    csrf = data.csrf_token || csrf;
    mode = data.camera === "inside" ? "inside" : "guided";
    if (data.free_camera === true) mode = "guided";
    homeTitle.textContent = data.home_title || "Your first home";
    stepLabel.textContent = STEP_LABEL[data.step] || "Your home";
    pieceLabel.textContent = offerWords(data.offer);
    if (data.caption) caption.textContent = data.caption;
    var building = data.step && data.step !== "intro" && data.step !== "celebrate";
    beginBtn.hidden = data.step !== "intro";
    placeBtn.hidden = !building;
    ownBtn.hidden = data.build_on_your_own !== true;
    againBtn.hidden = data.step !== "celebrate";
    if (data.step !== "celebrate") soon.hidden = true;
    startScreen.hidden = true;
    freshPanel.hidden = true;
    draft = null;
    showAudioControls(true);
    syncHouse();
    syncOverlay();
    if (data.preload) preload(data.preload);
  }

  function offerWords(offer) {
    if (!offer) return "";
    if (offer.type === "wall") return offer.size_ft + " ft wall";
    if (offer.type === "floor") return "Floor";
    if (offer.type === "door") return "Door";
    if (offer.type === "roof") return "Roof";
    return "";
  }

  async function post(path, body) {
    var headers = {
      "Content-Type": "application/json",
      "Accept": "application/json",
      "X-Owl-Player": playerToken()
    };
    if (csrf) headers["X-Owl-Csrf"] = csrf;
    var response = await fetch(path, {
      method: "POST",
      headers: headers,
      body: JSON.stringify(body),
      credentials: "same-origin"
    });
    var data = await response.json();
    return { status: response.status, data: data };
  }

  function paintStart(mode, title) {
    startScreen.hidden = false;
    freshPanel.hidden = true;
    beginBtn.hidden = true;
    placeBtn.hidden = true;
    ownBtn.hidden = true;
    againBtn.hidden = true;
    stepLabel.textContent = "";
    pieceLabel.textContent = "";
    if (mode === "saved") {
      startHeading.textContent = "Your home";
      startNote.textContent = title || "You have a home saved here.";
      if (title) homeTitle.textContent = title;
      caption.textContent = "You have a home saved here.";
      startPlay.hidden = true;
      startResume.hidden = false;
      startFresh.hidden = false;
    } else if (mode === "wait") {
      startHeading.textContent = "Your home";
      startNote.textContent = "Looking for your home.";
      caption.textContent = "Looking for your home.";
      startPlay.hidden = true;
      startResume.hidden = true;
      startFresh.hidden = true;
    } else if (mode === "error") {
      startHeading.textContent = "Your home";
      startNote.textContent = "The owl blinked. Tap Let's build to try again.";
      caption.textContent = "The owl blinked. Tap Let's build to try again.";
      startPlay.hidden = false;
      startResume.hidden = true;
      startFresh.hidden = true;
    } else {
      startHeading.textContent = "Build a home";
      startNote.textContent = "The owl will help you.";
      homeTitle.textContent = "Your first home";
      caption.textContent = "The owl will help you build a home.";
      startPlay.hidden = false;
      startResume.hidden = true;
      startFresh.hidden = true;
    }
    showAudioControls(false);
    syncOverlay();
  }

  function showStartError(message) {
    startScreen.hidden = false;
    freshPanel.hidden = true;
    startHeading.textContent = "Build a home";
    startNote.textContent = message;
    caption.textContent = message;
    startPlay.hidden = false;
    startResume.hidden = true;
    startFresh.hidden = true;
    beginBtn.hidden = true;
    placeBtn.hidden = true;
    showAudioControls(false);
    syncOverlay();
  }

  function savedHomeTitle(homes) {
    var openHome = null;
    var last = "";
    (homes || []).forEach(function (home) {
      if (!home) return;
      if (home.title) last = home.title;
      if (home.is_complete !== true && home.title) openHome = home.title;
    });
    return openHome || last;
  }

  async function openStart() {
    var token = readStoredToken();
    if (!token) {
      paintStart("new");
      return;
    }
    memoryToken = token;
    paintStart("wait");
    try {
      var response = await fetch("/api/owl-builders/progress?touch=0", {
        method: "GET",
        headers: {
          "Accept": "application/json",
          "X-Owl-Player": token
        },
        credentials: "same-origin"
      });
      var data = await response.json();
      var homes = data && data.homes;
      if (response.status === 200 && data && data.ok === true && homes && homes.length > 0) {
        paintStart("saved", savedHomeTitle(homes));
        return;
      }
      if (response.status === 200 && data && data.ok === true) {
        paintStart("new");
        return;
      }
      paintStart("error");
    } catch (err) {
      paintStart("error");
    }
  }

  async function beginGame() {
    if (busy) return;
    busy = true;
    startPlay.disabled = true;
    startResume.disabled = true;
    startNote.textContent = "The owl is getting ready.";
    try {
      var result = await post("/api/owl-builders/session", { replay: false });
      if (!result.data || result.data.ok !== true) {
        showStartError((result.data && result.data.caption) || "The owl blinked. Tap Let's build to try again.");
        return;
      }
      var data = result.data;
      if (data.step === "intro" && data.resumed !== true) {
        csrf = data.csrf_token || "";
        var introIds = data.playlist || promptsFor("intro");
        var moved = await post("/api/owl-builders/step", {
          action: "continue",
          session_id: data.session_id
        });
        if (moved.data && moved.data.ok === true && moved.data.step) {
          show(moved.data);
          playList(introIds.concat(moved.data.playlist || []));
          return;
        }
      }
      show(data);
      playList(data.playlist || promptsFor(data.step));
    } catch (err) {
      showStartError("The owl blinked. Tap Let's build to try again.");
    } finally {
      busy = false;
      startPlay.disabled = false;
      startResume.disabled = false;
    }
  }

  async function send(body) {
    if (busy || !state) return;
    busy = true;
    placeBtn.disabled = true;
    beginBtn.disabled = true;
    try {
      body.session_id = state.session_id;
      var result = await post("/api/owl-builders/step", body);
      var data = result.data || {};
      if (data.caption) caption.textContent = data.caption;
      if (data.step) show(data);
      if (data.ok === false) springBack();
      playList(data.playlist || []);
    } catch (err) {
      caption.textContent = "The owl blinked. Tap Place it to try again.";
    } finally {
      busy = false;
      placeBtn.disabled = false;
      beginBtn.disabled = false;
    }
  }

  function currentPiece() {
    var offer = state && state.offer;
    if (!offer) return null;
    if (!draft) {
      return {
        type: offer.type,
        size_ft: offer.size_ft,
        x: offer.x,
        y: offer.y,
        rotation: offer.rotation
      };
    }
    return {
      type: offer.type,
      size_ft: offer.size_ft,
      x: draft.x,
      y: draft.y,
      rotation: offer.rotation
    };
  }

  function setupScene() {
    if (typeof THREE === "undefined") {
      fallback.hidden = false;
      return;
    }
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    } catch (err) {
      fallback.hidden = false;
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x070b18);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.domElement.style.display = "block";
    renderer.domElement.style.touchAction = "none";
    canvas.replaceWith(renderer.domElement);
    canvas = renderer.domElement;
    canvas.id = "scene";
    canvas.setAttribute("aria-label", "A glowing glass home on a dark night grid");
    scene = new THREE.Scene();
    scene.fog = new THREE.Fog(0x070b18, 50, 140);
    camera = new THREE.PerspectiveCamera(48, 1, 0.1, 300);
    scene.add(new THREE.AmbientLight(0xc5d7ff, 0.7));
    var moonLight = new THREE.DirectionalLight(0xfff1c9, 1.1);
    moonLight.position.set(-20, 40, -10);
    scene.add(moonLight);
    var moon = new THREE.Mesh(
      new THREE.SphereGeometry(3.2, 24, 16),
      new THREE.MeshBasicMaterial({ color: 0xfff3c4 })
    );
    moon.position.set(-16, 28, -22);
    scene.add(moon);
    addStars();
    var grid = new THREE.GridHelper(60, 60, 0x1d4e6e, 0x13283a);
    grid.position.set(10, 0.02, 10);
    scene.add(grid);
    ground = new THREE.Mesh(
      new THREE.PlaneGeometry(80, 80),
      new THREE.MeshBasicMaterial({ visible: false })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(10, 0, 10);
    scene.add(ground);
    lockedGroup = new THREE.Group();
    ghostGroup = new THREE.Group();
    activeGroup = new THREE.Group();
    scene.add(lockedGroup);
    scene.add(ghostGroup);
    scene.add(activeGroup);
    raycaster = new THREE.Raycaster();
    resize();
    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("resize", resize);
    requestAnimationFrame(tick);
  }

  function addStars() {
    var count = 180;
    var positions = new Float32Array(count * 3);
    var seed = 7;
    function rnd() {
      seed = (seed * 16807) % 2147483647;
      return (seed & 2147483647) / 2147483647;
    }
    for (var i = 0; i < count; i += 1) {
      positions[i * 3] = (rnd() - 0.5) * 120;
      positions[i * 3 + 1] = 12 + rnd() * 46;
      positions[i * 3 + 2] = (rnd() - 0.5) * 120;
    }
    var points = new THREE.BufferGeometry();
    points.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    scene.add(new THREE.Points(points, new THREE.PointsMaterial({ color: 0xd7e6ff, size: 0.35 })));
  }

  function resize() {
    if (!renderer || !camera) return;
    var parent = renderer.domElement.parentElement;
    var width = parent.clientWidth || window.innerWidth;
    var height = parent.clientHeight || 400;
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(1, height);
    camera.updateProjectionMatrix();
  }

  function glass(color, opacity) {
    return new THREE.MeshStandardMaterial({
      color: color,
      emissive: color,
      emissiveIntensity: 0.45,
      transparent: true,
      opacity: opacity,
      roughness: 0.18,
      metalness: 0.04,
      depthWrite: false,
      side: THREE.DoubleSide
    });
  }

  function pieceGroup(piece, kind) {
    var group = new THREE.Group();
    var color = kind === "ghost" ? 0x7af7ff : lockedColor(piece.type);
    var opacity = kind === "ghost" ? 0.28 : (kind === "active" ? 0.62 : 0.5);
    var material = glass(color, opacity);
    var mesh = new THREE.Mesh(geometryFor(piece), material);
    placeMesh(mesh, piece);
    group.add(mesh);
    var edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(mesh.geometry),
      new THREE.LineBasicMaterial({ color: kind === "ghost" ? 0xe8fdff : 0xfff6d0 })
    );
    edges.position.copy(mesh.position);
    edges.rotation.copy(mesh.rotation);
    group.add(edges);
    if (piece.type === "roof") {
      var ridge = new THREE.Mesh(
        new THREE.BoxGeometry(piece.size_ft * 0.55, 1.1, 0.8),
        glass(color, opacity)
      );
      ridge.position.set(piece.x + piece.size_ft / 2, 9.1, piece.y + piece.size_ft / 2);
      group.add(ridge);
    }
    return group;
  }

  function lockedColor(type) {
    if (type === "floor") return 0x5eead4;
    if (type === "door") return 0xff8a1e;
    if (type === "roof") return 0xc4b5fd;
    return 0xf0c36a;
  }

  function geometryFor(piece) {
    if (piece.type === "floor") return new THREE.BoxGeometry(piece.size_ft, 0.22, piece.size_ft);
    if (piece.type === "roof") return new THREE.BoxGeometry(piece.size_ft + 1.2, 0.34, piece.size_ft + 1.2);
    if (piece.type === "door") return new THREE.BoxGeometry(piece.size_ft, 6.6, 0.7);
    return new THREE.BoxGeometry(piece.size_ft, 8, 0.55);
  }

  function placeMesh(mesh, piece) {
    var rad = (piece.rotation || 0) * Math.PI / 180;
    if (piece.type === "floor") {
      mesh.position.set(piece.x + piece.size_ft / 2, 0.12, piece.y + piece.size_ft / 2);
      return;
    }
    if (piece.type === "roof") {
      mesh.position.set(piece.x + piece.size_ft / 2, 8.15, piece.y + piece.size_ft / 2);
      return;
    }
    var x2 = piece.x + Math.cos(rad) * piece.size_ft;
    var y2 = piece.y + Math.sin(rad) * piece.size_ft;
    var height = piece.type === "door" ? 3.3 : 4;
    mesh.position.set((piece.x + x2) / 2, height, (piece.y + y2) / 2);
    mesh.rotation.y = -rad;
  }

  function clearGroup(group) {
    if (!group) return;
    while (group.children.length) {
      group.remove(group.children[0]);
    }
  }

  function syncHouse() {
    if (!lockedGroup) return;
    var pieces = (state && state.pieces) || [];
    var key = JSON.stringify(pieces);
    if (key !== lastPieces) {
      lastPieces = key;
      clearGroup(lockedGroup);
      pieces.forEach(function (piece) {
        lockedGroup.add(pieceGroup(piece, "locked"));
      });
    }
    clearGroup(ghostGroup);
    clearGroup(activeGroup);
    if (state && state.offer && mode !== "inside") {
      ghostGroup.add(pieceGroup(state.offer, "ghost"));
      if (draft) activeGroup.add(pieceGroup(shownPiece(), "active"));
    }
  }

  function shownPiece() {
    var offer = state.offer;
    if (!draft) return offer;
    return {
      type: offer.type,
      size_ft: offer.size_ft,
      x: draft.x,
      y: draft.y,
      rotation: offer.rotation
    };
  }

  function springBack() {
    draft = null;
    syncHouse();
  }

  function feetAt(event) {
    if (!renderer || !camera || !ground) return null;
    var rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    var hits = raycaster.intersectObject(ground);
    if (!hits.length) return null;
    return { x: hits[0].point.x, y: hits[0].point.z };
  }

  function onPointerDown(event) {
    if (mode !== "guided" || !state || !state.offer || busy) return;
    var point = feetAt(event);
    if (!point) return;
    var origin = draft || { x: state.offer.x, y: state.offer.y };
    grab = { dx: point.x - origin.x, dy: point.y - origin.y };
    dragging = true;
    if (renderer && renderer.domElement.setPointerCapture) {
      try { renderer.domElement.setPointerCapture(event.pointerId); } catch (err) { /* ignore */ }
    }
  }

  function onPointerMove(event) {
    if (!dragging || !grab || !state || !state.offer) return;
    var point = feetAt(event);
    if (!point) return;
    draft = { x: point.x - grab.dx, y: point.y - grab.dy };
    clearGroup(activeGroup);
    activeGroup.add(pieceGroup(shownPiece(), "active"));
  }

  function onPointerUp() {
    dragging = false;
    grab = null;
  }

  function frameCamera(now) {
    if (!camera) return;
    var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (mode === "inside") {
      var sway = reduced ? 0 : Math.sin(now / 1800) * 0.35;
      camera.position.set(10, 4.4, 11);
      camera.lookAt(10, 4.2, 0.2 + sway);
      return;
    }
    var angle = reduced ? 0.8 : now / 4200;
    var radius = 46;
    camera.position.set(10 + Math.cos(angle) * radius, 26, 10 + Math.sin(angle) * radius);
    camera.lookAt(10, 3, 10);
  }

  function tick(now) {
    frameCamera(now);
    if (ghostGroup && mode !== "inside") {
      var pulse = 0.42 + Math.sin(now / 280) * 0.14;
      ghostGroup.traverse(function (child) {
        if (child.isMesh && child.material && child.material.transparent) {
          child.material.opacity = pulse;
        }
      });
    }
    if (renderer && scene && camera) renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  beginBtn.addEventListener("click", function () {
    send({ action: "continue" });
  });

  placeBtn.addEventListener("click", function () {
    var piece = currentPiece();
    if (!piece) return;
    send({ action: "place", piece: piece });
  });

  replayBtn.addEventListener("click", function () {
    if (!state) {
      openStart();
      return;
    }
    playList(promptsFor(state.step));
  });

  startPlay.addEventListener("click", function () {
    beginGame();
  });

  startResume.addEventListener("click", function () {
    beginGame();
  });

  startFresh.addEventListener("click", function () {
    if (busy) return;
    startScreen.hidden = true;
    freshPanel.hidden = false;
    caption.textContent = "Start fresh erases the homes you saved.";
    syncOverlay();
    freshNo.focus();
  });

  freshNo.addEventListener("click", function () {
    var title = startNote.textContent;
    paintStart("saved", title);
  });

  freshYes.addEventListener("click", async function () {
    if (busy) return;
    busy = true;
    freshYes.disabled = true;
    var deleted = false;
    try {
      var result = await post("/api/owl-builders/delete", { confirm: true });
      var data = result.data || {};
      if (result.status !== 200 || data.ok !== true) {
        paintStart("saved", startNote.textContent);
        caption.textContent = data.caption || "The owl blinked. Your home is still here.";
        return;
      }
      deleted = true;
      var started = await post("/api/owl-builders/session", { replay: false });
      if (!started.data || started.data.ok !== true) {
        caption.textContent = (started.data && started.data.caption) || "The owl blinked. Tap Let's build.";
        paintStart("new");
        return;
      }
      show(started.data);
      playList(started.data.playlist || promptsFor(started.data.step));
    } catch (err) {
      if (deleted) {
        paintStart("new");
        caption.textContent = "The owl blinked. Tap Let's build.";
      } else {
        paintStart("saved", startNote.textContent);
        caption.textContent = "The owl blinked. Your home is still here.";
      }
    } finally {
      busy = false;
      freshYes.disabled = false;
    }
  });

  muteBtn.addEventListener("click", function () {
    setMuted(!muted());
  });

  ownBtn.addEventListener("click", function () {
    soon.hidden = false;
    syncOverlay();
    var block = (manifest.steps && manifest.steps.celebrate) || {};
    var id = block.coming_soon || (state && state.coming_soon_audio_id);
    if (id) playList([id]);
    else caption.textContent = "Building on your own is coming soon. For now, enjoy this home you made.";
  });

  soonBack.addEventListener("click", function () {
    soon.hidden = true;
    syncOverlay();
  });

  function forgetPlayer() {
    memoryToken = "";
    try { localStorage.removeItem(TOKEN_KEY); } catch (err) { /* already gone */ }
    state = null;
    csrf = "";
    draft = null;
    lastPieces = "";
    if (lockedGroup) clearGroup(lockedGroup);
    if (ghostGroup) clearGroup(ghostGroup);
    if (activeGroup) clearGroup(activeGroup);
    beginBtn.hidden = false;
    placeBtn.hidden = true;
    ownBtn.hidden = true;
    againBtn.hidden = true;
    homeTitle.textContent = "Your first home";
    stepLabel.textContent = "Let's begin";
    pieceLabel.textContent = "";
    paintStart("new");
  }

  deleteBtn.addEventListener("click", function () {
    deletePanel.hidden = false;
    syncOverlay();
  });

  deleteNo.addEventListener("click", function () {
    deletePanel.hidden = true;
    syncOverlay();
  });

  deleteYes.addEventListener("click", async function () {
    if (busy) return;
    busy = true;
    try {
      var result = await post("/api/owl-builders/delete", { confirm: true });
      var data = result.data || {};
      if (result.status !== 200 || data.ok !== true) {
        caption.textContent = data.caption || "The owl blinked. Your builds are still here.";
        return;
      }
      forgetPlayer();
      deletePanel.hidden = true;
      syncOverlay();
      caption.textContent = "Your builds are deleted.";
    } catch (err) {
      caption.textContent = "The owl blinked. Your builds are still here.";
    } finally {
      busy = false;
    }
  });

  againBtn.addEventListener("click", async function () {
    if (busy) return;
    busy = true;
    try {
      var result = await post("/api/owl-builders/session", { replay: true });
      var data = result.data || {};
      if (data.ok !== true) {
        caption.textContent = data.caption || "Let's finish this home first.";
        return;
      }
      soon.hidden = true;
      show(data);
      playList(data.playlist || promptsFor(data.step));
    } catch (err) {
      caption.textContent = "The owl blinked. Tap Build with Owl again.";
    } finally {
      busy = false;
    }
  });

  readManifest();
  setMuted(muted());
  try {
    setupScene();
  } catch (err) {
    fallback.hidden = false;
  }
  syncOverlay();
  openStart();
})();
