/* Owl Builders levels 1–4. The owl picks every piece. Free build stays locked. */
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
  var guideGroup = null;
  var raycaster = null;
  var ground = null;
  var holoGrid = null;
  var level1Grid = null;
  var nightBackdrop = null;
  var level1Backdrop = null;
  var interiorLight = null;
  var interiorCool = null;
  var composer = null;
  var bloomPass = null;
  var pointer = new THREE.Vector2();
  var lastPieces = "";
  var opusOk = null;

  var caption = document.getElementById("caption");
  var stepLabel = document.getElementById("step-label");
  var pieceLabel = document.getElementById("piece-label");
  var homeTitle = document.getElementById("home-title");
  var canvas = document.getElementById("scene");
  var level1Art = document.getElementById("level1-art");
  var level1ArtReady = {};
  var LEVEL1_ART = {
    intro: "level1-base.png",
    wall_1: "level1-base.png",
    wall_2: "level1-wall-2.png",
    wall_3: "level1-wall-3.png",
    wall_4: "level1-wall-4.png",
    floor: "level1-floor.png",
    door: "level1-door.png",
    roof: "level1-roof.png",
    celebrate: "level1-complete.png"
  };
  var LEVEL1_ART_FILES = [
    "level1-base.png",
    "level1-wall-1.png",
    "level1-wall-2.png",
    "level1-wall-3.png",
    "level1-wall-4.png",
    "level1-floor.png",
    "level1-door.png",
    "level1-roof.png",
    "level1-complete.png"
  ];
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
  var nextBtn = document.getElementById("next-level");
  var swatches = document.getElementById("swatches");
  var levelSwitch = document.getElementById("level-switch");
  var gameRoot = document.querySelector(".game");
  var keyLight = null;
  var warmScene = false;
  var orbit = { yaw: 0, drag: null };
  var spinFrom = null;

  var STEP_LABEL = {
    intro: "Let's begin",
    wall_1: "Wall one",
    wall_2: "Wall two",
    wall_3: "Wall three",
    wall_4: "Close the room",
    floor: "The floor",
    door: "The door",
    roof: "The roof",
    celebrate: "Your home",
    expand: "Downstairs",
    stair: "The upstairs",
    upper: "Glass walls",
    wrap: "The outside",
    wings: "New wings",
    garden: "The garden"
  };

  var NEXT_LABEL = {
    1: "Build upstairs",
    2: "Add real walls",
    3: "Dream home"
  };

  var LEVEL_PIECE = {
    expand: "Downstairs rooms",
    stair: "Stair and balcony",
    upper: "Upstairs glass",
    wrap: "Brick, siding, or stone",
    wings: "Tower and porch",
    garden: "Pool and trees"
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
    var level = data.level || 1;
    if (gameRoot) {
      gameRoot.setAttribute("data-level", String(level));
      gameRoot.setAttribute("data-style", data.exterior_style || "mixed");
    }
    homeTitle.textContent = data.home_title || "Your first home";
    var stepName = STEP_LABEL[data.step] || "Your home";
    stepLabel.textContent = level > 1 ? ("Level " + level + " · " + stepName) : stepName;
    pieceLabel.textContent = offerWords(data.offer, data);
    if (data.caption) caption.textContent = data.caption;
    var building = data.step && data.step !== "intro" && data.step !== "celebrate";
    beginBtn.hidden = data.step !== "intro";
    placeBtn.hidden = !building;
    ownBtn.hidden = data.build_on_your_own !== true;
    againBtn.hidden = data.step !== "celebrate";
    againBtn.textContent = level > 1 ? "Play this level again" : "Build with Owl again";
    if (nextBtn) {
      nextBtn.hidden = !(data.step === "celebrate" && data.next_level);
      if (data.next_level) nextBtn.textContent = NEXT_LABEL[level] || "Next level";
    }
    markSwatches(data.exterior_style || "mixed");
    if (swatches) {
      swatches.hidden = !(level === 3 && (data.step === "wrap" || data.step === "celebrate"));
    }
    if (levelSwitch && data.step !== "celebrate") levelSwitch.hidden = true;
    if (data.step !== "celebrate") soon.hidden = true;
    if (data.step === "celebrate") {
      orbit.yaw = 0;
      spinFrom = null;
    }
    startScreen.hidden = true;
    freshPanel.hidden = true;
    draft = null;
    showAudioControls(true);
    syncHouse();
    syncOverlay();
    if (data.preload) preload(data.preload);
    if (data.step === "celebrate") refreshSwitch();
  }

  function offerWords(offer, data) {
    var view = data || state;
    if (view && view.level > 1) return LEVEL_PIECE[view.step] || "";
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
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
        preserveDrawingBuffer: true
      });
    } catch (err) {
      fallback.hidden = false;
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x061120, 1);
    if (THREE.SRGBColorSpace) renderer.outputColorSpace = THREE.SRGBColorSpace;
    if (THREE.ACESFilmicToneMapping) {
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.02;
    }
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.domElement.style.display = "block";
    renderer.domElement.style.touchAction = "none";
    canvas.replaceWith(renderer.domElement);
    canvas = renderer.domElement;
    canvas.id = "scene";
    canvas.setAttribute("aria-label", "A glowing glass home on a dark night grid");
    scene = new THREE.Scene();
    nightBackdrop = navyBackdrop();
    scene.background = nightBackdrop;
    scene.fog = new THREE.Fog(0x071628, 86, 180);
    camera = new THREE.PerspectiveCamera(36, 1, 0.1, 300);
    installEnvironment();
    scene.add(new THREE.HemisphereLight(0x9fd0e6, 0x0a1829, 0.5));
    keyLight = new THREE.DirectionalLight(0xe9f8ff, 1.25);
    keyLight.position.set(-18, 30, -16);
    scene.add(keyLight);
    var rim = new THREE.DirectionalLight(0x8ae0ff, 0.72);
    rim.position.set(22, 12, 18);
    scene.add(rim);
    addStars();
    addHoloGrid();
    interiorLight = new THREE.PointLight(0x8ae0ff, 1.6, 30, 2);
    interiorLight.position.set(10, 4.2, 10);
    scene.add(interiorLight);
    interiorCool = new THREE.PointLight(0xdcf6ff, 0.35, 18, 2);
    interiorCool.position.set(10, 7.4, 10);
    scene.add(interiorCool);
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
    guideGroup = new THREE.Group();
    guideGroup.name = "snap-guide";
    scene.add(guideGroup);
    raycaster = new THREE.Raycaster();
    resize();
    installBloom();
    if (window.OwlArchitect && window.OwlArchitect.whenOwlReady) {
      window.OwlArchitect.whenOwlReady(function () {
        lastPieces = "";
        syncHouse();
      });
    }
    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("resize", resize);
    requestAnimationFrame(tick);
  }

  function level1Navy() {
    var board = document.createElement("canvas");
    board.width = 16;
    board.height = 256;
    var ctx = board.getContext("2d");
    var grad = ctx.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0, "#123056");
    grad.addColorStop(0.55, "#0d2444");
    grad.addColorStop(1, "#0a1c36");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 16, 256);
    var tex = new THREE.CanvasTexture(board);
    tex.colorSpace = THREE.SRGBColorSpace || tex.colorSpace;
    return tex;
  }

  function navyBackdrop() {
    var board = document.createElement("canvas");
    board.width = 16;
    board.height = 256;
    var ctx = board.getContext("2d");
    var grad = ctx.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0, "#0e223d");
    grad.addColorStop(0.55, "#0a1a30");
    grad.addColorStop(1, "#061120");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 16, 256);
    var tex = new THREE.CanvasTexture(board);
    tex.colorSpace = THREE.SRGBColorSpace || tex.colorSpace;
    return tex;
  }

  function addHoloGrid() {
    var size = 72;
    var y = 0.02;
    var cx = 10;
    var cz = 10;
    var positions = [];
    var colors = [];
    function fade(x, z) {
      var dist = Math.hypot(x - cx, z - cz) / 28;
      var glow = Math.max(0, 1 - dist);
      glow = glow * glow * 0.34;
      return [0.42 * glow, 0.78 * glow, 0.95 * glow];
    }
    function fadeLevel1(x, z) {
      var dist = Math.hypot(x - cx, z - cz) / 26;
      var glow = Math.max(0, 1 - dist);
      glow = glow * glow * 0.72;
      return [0.55 * glow, 0.86 * glow, 1.0 * glow];
    }
    function push(x1, z1, x2, z2) {
      var c1 = fade(x1, z1);
      var c2 = fade(x2, z2);
      positions.push(x1, y, z1, x2, y, z2);
      colors.push(c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]);
    }
    var i;
    for (i = -size / 2; i <= size / 2; i += 2) {
      push(cx - size / 2, cz + i, cx + size / 2, cz + i);
      push(cx + i, cz - size / 2, cx + i, cz + size / 2);
    }
    var geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    holoGrid = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.55,
      depthWrite: false
    }));
    scene.add(holoGrid);
    var keptPos = [];
    var keptCol = [];
    // Floor grid wraps the Level 1 platform on every side and stops before the
    // glass walls, the landing, and the compact front steps.
    var blocks = [
      [-4.0, 24.0, -2.8, 23.4],
      [9.1, 16.1, -5.6, -2.6],
      [-48.0, -11.2, -24.0, 96.0],
      [31.2, 68.0, -24.0, 96.0],
      [-48.0, 68.0, 18.2, 110.0],
      [-11.2, -4.0, -1.2, 18.2],
      [24.0, 31.2, -1.2, 18.2]
    ];
    function keepSeg(ax, az, bx, bz, ca, cb) {
      if (Math.abs(ax - bx) < 0.001 && Math.abs(az - bz) < 0.001) return;
      keptPos.push(ax, y, az, bx, y, bz);
      keptCol.push(ca[0], ca[1], ca[2], cb[0], cb[1], cb[2]);
    }
    function blocked(x, z) {
      var b;
      for (b = 0; b < blocks.length; b += 1) {
        if (x >= blocks[b][0] && x <= blocks[b][1] && z >= blocks[b][2] && z <= blocks[b][3]) return true;
      }
      return false;
    }
    function clipAxis(a0, a1, fixed, horizontal, ca, cb) {
      var start = Math.min(a0, a1);
      var end = Math.max(a0, a1);
      var cuts = [start, end];
      var b;
      for (b = 0; b < blocks.length; b += 1) {
        var lo = horizontal ? blocks[b][0] : blocks[b][2];
        var hi = horizontal ? blocks[b][1] : blocks[b][3];
        var flo = horizontal ? blocks[b][2] : blocks[b][0];
        var fhi = horizontal ? blocks[b][3] : blocks[b][1];
        if (fixed < flo || fixed > fhi) continue;
        if (hi < start || lo > end) continue;
        cuts.push(Math.max(start, lo), Math.min(end, hi));
      }
      cuts.sort(function (p, q) { return p - q; });
      var c;
      for (c = 0; c < cuts.length - 1; c += 1) {
        var s = cuts[c];
        var e = cuts[c + 1];
        if (e - s < 0.04) continue;
        var mid = (s + e) / 2;
        if (horizontal ? blocked(mid, fixed) : blocked(fixed, mid)) continue;
        if (horizontal) keepSeg(s, fixed, e, fixed, ca, cb);
        else keepSeg(fixed, s, fixed, e, ca, cb);
      }
    }
    for (i = 0; i < positions.length; i += 6) {
      var ax = positions[i];
      var az = positions[i + 2];
      var bx = positions[i + 3];
      var bz = positions[i + 5];
      var ca = fadeLevel1(ax, az);
      var cb = fadeLevel1(bx, bz);
      if (Math.abs(az - bz) < 0.001) clipAxis(ax, bx, az, true, ca, cb);
      else clipAxis(az, bz, ax, false, ca, cb);
    }
    var levelGeo = new THREE.BufferGeometry();
    levelGeo.setAttribute("position", new THREE.Float32BufferAttribute(keptPos, 3));
    levelGeo.setAttribute("color", new THREE.Float32BufferAttribute(keptCol, 3));
    level1Grid = new THREE.LineSegments(levelGeo, new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.78,
      depthWrite: false
    }));
    level1Grid.renderOrder = -1;
    scene.add(level1Grid);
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
    scene.add(new THREE.Points(points, new THREE.PointsMaterial({
      color: 0xd7e6ff,
      size: 0.22,
      transparent: true,
      opacity: 0.45,
      depthWrite: false
    })));
  }

  function resize() {
    if (!renderer || !camera) return;
    var parent = renderer.domElement.parentElement;
    var width = parent.clientWidth || window.innerWidth;
    var height = parent.clientHeight || 400;
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(1, height);
    camera.updateProjectionMatrix();
    if (composer) composer.setSize(width, height);
    if (bloomPass) bloomPass.setSize(width, height);
  }

  function installEnvironment() {
    if (!THREE.PMREMGenerator || !renderer) return;
    var pmrem = new THREE.PMREMGenerator(renderer);
    var env = new THREE.Scene();
    env.background = new THREE.Color(0x0e223d);
    env.add(new THREE.HemisphereLight(0xb7dcff, 0x061120, 1.15));
    var glow = new THREE.DirectionalLight(0xffe2b0, 1.4);
    glow.position.set(-3, 5, 2);
    env.add(glow);
    var rim = new THREE.DirectionalLight(0x8ad8ff, 0.9);
    rim.position.set(4, 2, -3);
    env.add(rim);
    scene.environment = pmrem.fromScene(env, 0.04).texture;
    pmrem.dispose();
  }

  function installBloom() {
    if (!THREE.EffectComposer || !THREE.RenderPass || !THREE.UnrealBloomPass) return;
    composer = new THREE.EffectComposer(renderer);
    composer.addPass(new THREE.RenderPass(scene, camera));
    var size = renderer.getSize(new THREE.Vector2());
    bloomPass = new THREE.UnrealBloomPass(size, 0.28, 0.22, 0.94);
    composer.addPass(bloomPass);
  }

  function frostMaterial(kind) {
    var preview = kind !== "locked";
    return new THREE.MeshPhysicalMaterial({
      color: preview ? 0x8ae0ff : 0x6ccff6,
      emissive: 0x146888,
      emissiveIntensity: preview ? 0.7 : 0.34,
      roughness: 0.48,
      metalness: 0,
      transmission: preview ? 0.22 : 0.58,
      thickness: 0.65,
      transparent: true,
      opacity: preview ? 0.2 : 0.4,
      side: THREE.DoubleSide,
      depthWrite: false,
      clearcoat: 0.2,
      clearcoatRoughness: 0.6
    });
  }

  function edgeMaterial(kind) {
    return new THREE.LineBasicMaterial({
      color: kind === "ghost" ? 0xffffff : 0xdcf6ff,
      transparent: true,
      opacity: kind === "locked" ? 0.92 : 1
    });
  }

  function addPanel(group, w, h, d, x, y, z, kind) {
    var geo = new THREE.BoxGeometry(w, h, d);
    var mesh = new THREE.Mesh(geo, frostMaterial(kind));
    mesh.position.set(x, y, z);
    mesh.userData.baseGlow = mesh.material.emissiveIntensity;
    group.add(mesh);
    var lines = new THREE.LineSegments(new THREE.EdgesGeometry(geo), edgeMaterial(kind));
    lines.position.set(x, y, z);
    group.add(lines);
    var glow = new THREE.Mesh(
      new THREE.BoxGeometry(Math.max(0.05, w - 0.35), Math.max(0.05, h - 0.28), Math.max(0.02, d * 0.35)),
      new THREE.MeshBasicMaterial({
        color: 0x8ae0ff,
        transparent: true,
        opacity: kind === "locked" ? 0.1 : 0.16,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide
      })
    );
    glow.position.set(x, y, z);
    group.add(glow);
    var inset = new THREE.BoxGeometry(
      Math.max(0.08, w * 0.9),
      Math.max(0.08, h * 0.86),
      d + 0.06
    );
    var facet = new THREE.LineSegments(new THREE.EdgesGeometry(inset), edgeMaterial(kind));
    facet.position.set(x, y, z);
    group.add(facet);
  }

  function buildWall(group, piece, kind) {
    var length = piece.size_ft;
    var height = 8;
    addPanel(group, length, height, 0.22, 0, 0, 0, kind);
    var segs = [];
    var x;
    for (x = -length / 2 + 5; x < length / 2 - 0.4; x += 5) {
      segs.push(x, -height / 2 + 0.2, 0.14, x, height / 2 - 0.2, 0.14);
    }
    if (!segs.length) return;
    var geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(segs, 3));
    group.add(new THREE.LineSegments(geo, edgeMaterial(kind)));
  }

  function buildFloor(group, piece, kind) {
    var span = piece.size_ft;
    var apron = span + 3.4;
    var half = apron / 2;
    var y = 0.03;
    addPanel(group, span, 0.46, span, 0, 0.24, 0, kind);
    var ring = [
      -half, y, -half, half, y, -half,
      half, y, -half, half, y, half,
      half, y, half, -half, y, half,
      -half, y, half, -half, y, -half
    ];
    var geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(ring, 3));
    group.add(new THREE.LineSegments(geo, edgeMaterial(kind)));
  }

  function buildRoof(group, piece, kind) {
    addPanel(group, piece.size_ft + 2.8, 0.58, piece.size_ft + 2.8, 0, 0.42, 0, kind);
  }

  function buildDoor(group, piece, kind) {
    var width = piece.size_ft;
    var height = 6.7;
    var depth = 0.5;
    addPanel(group, 0.16, height, depth, -width / 2, 0, 0, kind);
    addPanel(group, 0.16, height, depth, width / 2, 0, 0, kind);
    addPanel(group, width, 0.16, depth, 0, height / 2 - 0.08, 0, kind);
    addPanel(group, width - 0.46, height - 0.55, 0.1, 0, -0.12, 0.08, kind);
    addPanel(group, width + 1.15, 0.18, 1.25, 0, -3.18, -0.9, kind);
  }

  function pieceGroup(piece, kind) {
    var group = new THREE.Group();
    if (piece.type === "floor") buildFloor(group, piece, kind);
    else if (piece.type === "roof") buildRoof(group, piece, kind);
    else if (piece.type === "door") buildDoor(group, piece, kind);
    else buildWall(group, piece, kind);
    placePiece(group, piece);
    return group;
  }

  function placePiece(group, piece) {
    var rad = (piece.rotation || 0) * Math.PI / 180;
    if (piece.type === "floor") {
      group.position.set(piece.x + piece.size_ft / 2, 0, piece.y + piece.size_ft / 2);
      return;
    }
    if (piece.type === "roof") {
      group.position.set(piece.x + piece.size_ft / 2, 8.2, piece.y + piece.size_ft / 2);
      return;
    }
    var x2 = piece.x + Math.cos(rad) * piece.size_ft;
    var y2 = piece.y + Math.sin(rad) * piece.size_ft;
    var height = piece.type === "door" ? 3.3 : 4;
    group.position.set((piece.x + x2) / 2, height, (piece.y + y2) / 2);
    group.rotation.y = -rad;
  }

  function clearGroup(group) {
    if (!group) return;
    while (group.children.length) {
      var child = group.children[0];
      group.remove(child);
      child.traverse(function (node) {
        if (node.geometry && node.geometry.dispose && !(node.geometry.userData && node.geometry.userData.keep)) {
          node.geometry.dispose();
        }
        var mats = node.material ? [].concat(node.material) : [];
        mats.forEach(function (mat) {
          if (mat && mat.dispose && !(mat.userData && mat.userData.keep)) mat.dispose();
        });
      });
    }
  }

  function houseSpec() {
    var level = (state && state.level) || 1;
    var step = (state && state.step) || "intro";
    var pieces = (state && state.pieces) || [];
    var walls = 0;
    var hasFloor = false;
    var hasDoor = false;
    var hasRoof = false;
    pieces.forEach(function (piece) {
      if (!piece) return;
      if (piece.type === "wall") walls += 1;
      else if (piece.type === "floor") hasFloor = true;
      else if (piece.type === "door") hasDoor = true;
      else if (piece.type === "roof") hasRoof = true;
    });
    var phase = "plinth";
    if (level <= 1) {
      if (step === "celebrate" || hasRoof) phase = "starter";
      else if (hasDoor) phase = "door";
      else if (hasFloor || walls >= 4) phase = "enclosed";
      else if (walls >= 1) phase = "walls";
    } else if (level === 2) {
      if (step === "intro" || step === "expand") phase = "starter";
      else if (step === "stair") phase = "expand";
      else if (step === "upper") phase = "upstairs";
      else phase = "twostory";
    } else if (level === 3) {
      phase = step === "intro" ? "twostory" : "wrapped";
    } else if (step === "intro" || step === "wings") {
      phase = "wrapped";
    } else if (step === "garden") {
      phase = "wings";
    } else {
      phase = "dream";
    }
    return {
      phase: phase,
      style: (state && state.exterior_style) || "mixed",
      step: step,
      level: level,
      walls: walls,
      hasFloor: hasFloor,
      hasDoor: hasDoor,
      hasRoof: hasRoof
    };
  }

  function tuneLights(spec) {
    warmScene = spec.phase === "wrapped" || spec.phase === "wings" || spec.phase === "dream";
    if ((spec.level || 1) === 1) {
      if (interiorLight) {
        interiorLight.color.set(0xffd2a4);
        interiorLight.intensity = 1.15;
      }
      if (keyLight) {
        keyLight.color.set(0xd7f4ff);
        keyLight.intensity = 1.05;
      }
      return;
    }
    if (interiorLight) interiorLight.color.set(warmScene ? 0xffb36b : 0x8ae0ff);
    if (keyLight) {
      keyLight.color.set(warmScene ? 0xffe2c4 : 0xe9f8ff);
      keyLight.intensity = warmScene ? 1.05 : 1.25;
    }
  }

  function preloadLevel1Art() {
    LEVEL1_ART_FILES.forEach(function (name) {
      if (level1ArtReady[name]) return;
      var image = new Image();
      image.decoding = "async";
      image.onload = function () { level1ArtReady[name] = image; };
      image.src = "/static/owl_builders/art/" + name;
      level1ArtReady[name] = image;
    });
  }

  function syncLevel1Art(spec) {
    if (!level1Art) return;
    var onLevel1 = (spec.level || 1) === 1 && state;
    if (!onLevel1) {
      level1Art.hidden = true;
      return;
    }
    preloadLevel1Art();
    var name = LEVEL1_ART[state.step] || "level1-base.png";
    var next = "/static/owl_builders/art/" + name;
    if (level1Art.getAttribute("src") !== next) level1Art.setAttribute("src", next);
    level1Art.hidden = false;
  }

  function goldLevel1Owl(owl) {
    // Level 1 draws the owl without the bloom composer, so the shared orange
    // glass reads too strong. Clone materials on this overlay only.
    owl.traverse(function (child) {
      if (!child.material) return;
      var source = child.material;
      var mat = source.clone();
      if (source.uniforms && source.uniforms.uColor && THREE.UniformsUtils) {
        mat.uniforms = THREE.UniformsUtils.clone(source.uniforms);
        mat.uniforms.uColor.value.set(0xf0d49c);
        mat.uniforms.uEdge.value.set(0xffefc4);
        mat.uniforms.uOpacity.value = 0.84;
      } else if (mat.color && child.isLineSegments) {
        mat.color.set(0xfff4d0);
        mat.opacity = 1;
      } else if (mat.color && source.color) {
        var hex = source.color.getHex();
        if (hex === 0xffd970) mat.color.set(0xffd970);
        else if (hex === 0xfff1b0) mat.color.set(0xfff1b0);
        else if (hex === 0x140c08 || hex === 0x120c08) mat.color.set(0x140c08);
      }
      mat.toneMapped = false;
      child.material = mat;
    });
    owl.traverse(function (child) {
      if (!child.isPointLight) return;
      child.color.set(0xffe8b8);
      child.intensity = 0.55;
    });
  }

  function placeLevel1Owl(spec) {
    if (!lockedGroup || !window.OwlArchitect || !window.OwlArchitect.makeOwl) return;
    var finished = spec.phase === "starter" || (state && state.step === "celebrate");
    var owl = window.OwlArchitect.makeOwl(1);
    goldLevel1Owl(owl);
    // The Level 1 camera sits on +Z, so turn the face toward it.
    owl.rotation.y = 0.42;
    owl.userData.level1Owl = true;
    owl.userData.finished = finished;
    lockedGroup.add(owl);
    ignorePointer(owl);
  }

  function frameLevel1Owl() {
    if (!camera || !renderer || !lockedGroup) return;
    var owl = lockedGroup.children[0];
    if (!owl || !owl.userData.level1Owl) return;
    var width = renderer.domElement.clientWidth || 1;
    var height = renderer.domElement.clientHeight || 1;
    var artW = 1152;
    var artH = 864;
    var scale = Math.min(width / artW, height / artH);
    var drawW = artW * scale;
    var drawH = artH * scale;
    var left = (width - drawW) / 2;
    var top = (height - drawH) / 2;
    var finished = !!owl.userData.finished;
    // Roof perch on the finished plate; intermediate perch stays right of the doorway.
    var imgX = finished ? 552 : 868;
    var imgY = finished ? 318 : 528;
    var screenX = left + imgX * scale;
    var screenY = top + imgY * scale;
    camera.fov = 30;
    camera.aspect = width / Math.max(1, height);
    camera.position.set(0, 0, 10);
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    var ndc = new THREE.Vector3((screenX / width) * 2 - 1, -((screenY / height) * 2 - 1), 0.5);
    ndc.unproject(camera);
    var dir = ndc.sub(camera.position).normalize();
    var hit = camera.position.clone().add(dir.multiplyScalar(-camera.position.z / dir.z));
    owl.position.copy(hit);
    owl.scale.setScalar((finished ? 0.40 : 0.32) * Math.max(0.7, scale));
  }

  function syncHouse() {
    if (!lockedGroup) return;
    var pieces = (state && state.pieces) || [];
    var spec = houseSpec();
    if (holoGrid) {
      var onLevel1 = (spec.level || 1) === 1;
      holoGrid.visible = !onLevel1;
      if (level1Grid) level1Grid.visible = onLevel1;
    }
    syncLevel1Art(spec);
    if (scene && nightBackdrop) {
      if ((spec.level || 1) === 1) {
        scene.background = null;
        if (scene.fog) scene.fog.visible = false;
        if (renderer) renderer.setClearColor(0x000000, 0);
        if (holoGrid) holoGrid.visible = false;
        if (level1Grid) level1Grid.visible = false;
      } else {
        scene.background = nightBackdrop;
        if (scene.fog) {
          scene.fog.visible = true;
          scene.fog.color.set(0x071628);
        }
        if (renderer) renderer.setClearColor(0x061120, 1);
      }
    }
    var key = JSON.stringify({
      level: state && state.level,
      step: state && state.step,
      style: spec.style,
      phase: spec.phase,
      walls: spec.walls,
      hasFloor: spec.hasFloor,
      hasDoor: spec.hasDoor,
      hasRoof: spec.hasRoof
    });
    if (gameRoot) gameRoot.setAttribute("data-phase", spec.phase);
    if (key !== lastPieces) {
      lastPieces = key;
      clearGroup(lockedGroup);
      var built = false;
      if ((spec.level || 1) === 1) {
        placeLevel1Owl(spec);
        built = true;
      } else if (window.OwlArchitect) {
        try {
          var house = window.OwlArchitect.createHouse(spec);
          var shift = spec.phase === "dream" || spec.phase === "wings" ? -1 : 0;
          house.position.set(10 + shift, 0, 10);
          lockedGroup.add(house);
          built = true;
        } catch (err) {
          built = false;
        }
      }
      if (!built) {
        pieces.forEach(function (piece) {
          lockedGroup.add(pieceGroup(piece, "locked"));
        });
      }
    }
    tuneLights(spec);
    clearGroup(ghostGroup);
    clearGroup(activeGroup);
    if ((spec.level || 1) !== 1 && state && state.offer && mode !== "inside") {
      var ghost = pieceGroup(state.offer, "ghost");
      if ((state.level || 1) === 1) seatLevel1Ghost(ghost, state.offer);
      ghostGroup.add(ghost);
      if (draft) activeGroup.add(pieceGroup(shownPiece(), "active"));
    }
    syncGuide();
  }

  function footprint(piece) {
    var rad = (piece.rotation || 0) * Math.PI / 180;
    var span = piece.size_ft;
    if (piece.type === "wall" || piece.type === "door") {
      var ox = Math.sin(rad) * 0.9;
      var oz = -Math.cos(rad) * 0.9;
      return [
        [piece.x + ox, piece.y + oz],
        [piece.x + Math.cos(rad) * span + ox, piece.y + Math.sin(rad) * span + oz]
      ];
    }
    var pad = 0.7;
    return [
      [piece.x - pad, piece.y - pad],
      [piece.x + span + pad, piece.y - pad],
      [piece.x + span + pad, piece.y + span + pad],
      [piece.x - pad, piece.y + span + pad],
      [piece.x - pad, piece.y - pad]
    ];
  }

  function ignorePointer(object) {
    object.traverse(function (node) {
      node.raycast = function () {};
    });
  }

  function makeSpark() {
    var spark = new THREE.Group();
    spark.name = "snap-spark";
    var core = new THREE.MeshBasicMaterial({ color: 0xfff6d4 });
    core.toneMapped = false;
    var armA = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.07, 0.07), core);
    var armB = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.07, 1.35), core);
    var armC = new THREE.Mesh(new THREE.BoxGeometry(0.07, 1.05, 0.07), core);
    spark.add(armA, armB, armC);
    var halo = new THREE.Mesh(
      new THREE.CircleGeometry(0.72, 18),
      new THREE.MeshBasicMaterial({
        color: 0xffe7a8,
        transparent: true,
        opacity: 0.42,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide
      })
    );
    halo.material.toneMapped = false;
    halo.rotation.x = -Math.PI / 2;
    halo.position.y = 0.03;
    spark.add(halo);
    var flare = new THREE.PointLight(0xfff1c4, 1.4, 9, 2);
    flare.position.y = 0.4;
    spark.add(flare);
    ignorePointer(spark);
    return spark;
  }

  function makeOwlBeacon() {
    if (window.OwlArchitect && window.OwlArchitect.makeOwl) {
      var crystal = window.OwlArchitect.makeOwl(0.48);
      crystal.name = "owl-beacon";
      ignorePointer(crystal);
      return crystal;
    }
    var owl = new THREE.Group();
    owl.name = "owl-beacon";
    var gold = new THREE.MeshStandardMaterial({
      color: 0xf2c56a,
      emissive: 0xc4892c,
      emissiveIntensity: 0.55,
      roughness: 0.38,
      metalness: 0.12,
      flatShading: true
    });
    var body = new THREE.Mesh(new THREE.OctahedronGeometry(0.52, 0), gold);
    body.scale.set(0.82, 1.12, 0.68);
    body.position.y = 0.1;
    var head = new THREE.Mesh(new THREE.OctahedronGeometry(0.36, 0), gold);
    head.position.y = 0.78;
    var earL = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.26, 4), gold);
    earL.position.set(-0.16, 1.12, 0);
    var earR = earL.clone();
    earR.position.x = 0.16;
    var eyeMat = new THREE.MeshBasicMaterial({ color: 0xfff8e8 });
    var eyeL = new THREE.Mesh(new THREE.SphereGeometry(0.065, 6, 5), eyeMat);
    eyeL.position.set(-0.11, 0.8, 0.26);
    var eyeR = eyeL.clone();
    eyeR.position.x = 0.11;
    owl.add(body, head, earL, earR, eyeL, eyeR);
    var halo = new THREE.PointLight(0xffd27a, 0.4, 8, 2);
    halo.position.y = -0.15;
    owl.add(halo);
    ignorePointer(owl);
    return owl;
  }

  function drawStageGuide() {
    var spans = { expand: 11, stair: 12, upper: 12, wrap: 12, wings: 16, garden: 18 };
    var span = spans[state.step] || 10;
    var path = [
      [10 - span, 10 - span * 0.72],
      [10 + span, 10 - span * 0.72],
      [10 + span, 10 + span * 0.72],
      [10 - span, 10 + span * 0.72],
      [10 - span, 10 - span * 0.72]
    ];
    var vectors = [];
    var i;
    for (i = 0; i < path.length; i += 1) vectors.push(new THREE.Vector3(path[i][0], 0.16, path[i][1]));
    var geo = new THREE.BufferGeometry().setFromPoints(vectors);
    var dashed = new THREE.Line(geo, new THREE.LineDashedMaterial({
      color: 0x9af6ff,
      dashSize: 0.85,
      gapSize: 0.42,
      transparent: true,
      opacity: 1
    }));
    dashed.computeLineDistances();
    guideGroup.add(dashed);
    var spark = makeSpark();
    spark.position.set(path[1][0], 0.22, path[1][1]);
    guideGroup.add(spark);
    if (!lockedGroup || !lockedGroup.getObjectByName("glass-owl")) {
      var owl = makeOwlBeacon();
      owl.position.set(10, 11.2, 10 - span * 0.3);
      owl.userData.baseY = 11.2;
      guideGroup.add(owl);
    }
    ignorePointer(guideGroup);
  }

  function seatLevel1Ghost(group, offer) {
    if (!group || !offer) return;
    var span = 16.6;
    var base = 1.72;
    var height = 10.05;
    if (offer.type === "door") {
      group.position.set(10 + 2.55, base + 3.65, 10 - 15.2 / 2 + 0.1);
      group.traverse(function (child) { if (child !== group) child.visible = false; });
      var leafMat = new THREE.MeshLambertMaterial({
        color: 0xc5e7f2,
        emissive: 0x6aa8c0,
        emissiveIntensity: 0.1,
        transparent: true,
        opacity: 0.22,
        side: THREE.DoubleSide,
        depthWrite: false
      });
      var leftLeaf = new THREE.Mesh(new THREE.BoxGeometry(1.35, 7.4, 0.06), leafMat);
      var rightLeaf = new THREE.Mesh(new THREE.BoxGeometry(1.35, 7.4, 0.06), leafMat);
      leftLeaf.position.set(-0.74, 0.05, 0.05);
      rightLeaf.position.set(0.74, 0.05, 0.05);
      group.add(leftLeaf, rightLeaf);
      var seam = new THREE.Mesh(
        new THREE.BoxGeometry(0.04, 7.2, 0.04),
        new THREE.MeshBasicMaterial({ color: 0xffb15a, transparent: true, opacity: 0.8, depthWrite: false })
      );
      seam.material.toneMapped = false;
      seam.position.set(0, 0.05, 0.1);
      group.add(seam);
      return;
    } else if (offer.type === "roof") {
      group.position.set(10, base + height + 0.7, 10);
      group.scale.set(1, 1, 1);
      group.traverse(function (child) { if (child !== group) child.visible = false; });
      if (window.OwlArchitect && window.OwlArchitect.makeLevel1RoofPreview) {
        group.add(window.OwlArchitect.makeLevel1RoofPreview());
      }
      return;
    } else if (offer.type === "wall") {
      group.position.y = base + height / 2;
      if (offer.rotation === 0) group.position.z = 10 - 15.2 / 2;
      else if (offer.rotation === 90) group.position.x = 10 + span / 2;
      else if (offer.rotation === 180) group.position.z = 10 + 15.2 / 2;
      else if (offer.rotation === 270) group.position.x = 10 - span / 2;
    }
    group.traverse(function (child) {
      if (child.isLine || child.isLineSegments) child.visible = false;
      if (!child.isMesh || !child.material) return;
      if (child.material.blending === THREE.AdditiveBlending) {
        child.visible = false;
        return;
      }
      if (child.material.opacity == null) return;
      child.material = child.material.clone();
      child.material.transparent = true;
      child.material.opacity = offer.type === "roof" ? 0.2 : 0.26;
      if (child.material.color) child.material.color.set(0xb7e4f2);
      if (child.material.emissive) child.material.emissive.set(0x6aa8c0);
      if (child.material.emissiveIntensity != null) child.material.emissiveIntensity = 0.08;
      if (child.material.transmission != null) child.material.transmission = 0.72;
    });
  }

  function syncGuide() {
    if (!guideGroup) return;
    clearGroup(guideGroup);
    if (!state || mode === "inside") return;
    if ((state.level || 1) === 1) return;
    if (!state.offer) {
      if (state.step && state.step !== "intro" && state.step !== "celebrate") drawStageGuide();
      return;
    }
    var path = footprint(state.offer);
    var vectors = [];
    var i;
    for (i = 0; i < path.length; i += 1) {
      vectors.push(new THREE.Vector3(path[i][0], 0.16, path[i][1]));
    }
    var geo = new THREE.BufferGeometry().setFromPoints(vectors);
    var dashed = new THREE.Line(geo, new THREE.LineDashedMaterial({
      color: 0x7af4ff,
      dashSize: 0.55,
      gapSize: 0.28,
      transparent: true,
      opacity: 1
    }));
    dashed.material.toneMapped = false;
    dashed.computeLineDistances();
    guideGroup.add(dashed);
    var step = 0.72;
    var cursor = 0;
    var travel = 0;
    for (i = 1; i < path.length; i += 1) {
      var ax = path[i - 1][0];
      var az = path[i - 1][1];
      var bx = path[i][0];
      var bz = path[i][1];
      var seg = Math.hypot(bx - ax, bz - az) || 1;
      while (cursor < travel + seg) {
        var t = (cursor - travel) / seg;
        var dot = new THREE.Mesh(
          new THREE.SphereGeometry(0.2, 10, 8),
          new THREE.MeshBasicMaterial({ color: 0x7af6ff })
        );
        dot.material.toneMapped = false;
        dot.position.set(ax + (bx - ax) * t, 0.58, az + (bz - az) * t);
        guideGroup.add(dot);
        cursor += step;
      }
      travel += seg;
    }
    var end = path[path.length - 1];
    if (path.length > 2 && path[0][0] === end[0] && path[0][1] === end[1]) end = path[path.length - 2];
    var spark = makeSpark();
    spark.position.set(end[0], 0.62, end[1]);
    spark.scale.setScalar(1.35);
    guideGroup.add(spark);
    var a = path[0];
    var b = path[1];
    var owl = makeOwlBeacon();
    owl.position.set((a[0] + b[0]) / 2, 11.2, (a[1] + b[1]) / 2);
    owl.userData.baseY = 11.2;
    owl.scale.setScalar(1.45);
    guideGroup.add(owl);
    ignorePointer(guideGroup);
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
    if (mode === "inside") {
      orbit.drag = { x: event.clientX, yaw: orbit.yaw };
      return;
    }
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
    if (orbit.drag) {
      orbit.yaw = orbit.drag.yaw - (event.clientX - orbit.drag.x) * 0.005;
      return;
    }
    if (!dragging || !grab || !state || !state.offer) return;
    var point = feetAt(event);
    if (!point) return;
    draft = { x: point.x - grab.dx, y: point.y - grab.dy };
    clearGroup(activeGroup);
    activeGroup.add(pieceGroup(shownPiece(), "active"));
  }

  function onPointerUp() {
    orbit.drag = null;
    dragging = false;
    grab = null;
  }

  var PHASE_DIST = {
    plinth: 24, walls: 26, enclosed: 26, door: 27, starter: 28,
    expand: 32, upstairs: 34, twostory: 40, wrapped: 40, wings: 42, dream: 44
  };
  var PHASE_LOOK = {
    plinth: 2.4, walls: 2.8, enclosed: 3, door: 3.1, starter: 3.2,
    expand: 3.6, upstairs: 4.6, twostory: 5.2, wrapped: 5.2, wings: 6.2, dream: 6.4
  };

  function frameCamera(now) {
    if (!camera) return;
    if (state && (state.level || 1) === 1 && level1Art && !level1Art.hidden) {
      frameLevel1Owl();
      return;
    }
    var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (mode === "inside") {
      if (spinFrom === null) spinFrom = now;
    } else {
      spinFrom = null;
    }
    var elapsed = spinFrom === null ? 0 : now - spinFrom;
    var auto = (!reduced && mode === "inside" && !orbit.drag && elapsed > 4000) ? (elapsed - 4000) * 0.00012 : 0;
    var spec = houseSpec();
    var hero = spec.phase === "wrapped" || spec.phase === "wings" || spec.phase === "dream";
    var level1 = (spec.level || 1) === 1;
    var wantFov = level1 ? 30 : 36;
    if (camera.fov !== wantFov) {
      camera.fov = wantFov;
      camera.updateProjectionMatrix();
    }
    var angle = (level1 ? 0.62 : (hero ? 0.62 : 0.48)) + orbit.yaw + auto;
    var elev = (level1 ? 22 : (hero ? 16 : 20)) * Math.PI / 180;
    var box = new THREE.Box3();
    if (lockedGroup) box.setFromObject(lockedGroup);
    if (!level1 && guideGroup && guideGroup.children.length) box.expandByObject(guideGroup);
    if (box.isEmpty()) box.set(new THREE.Vector3(2, 0, 2), new THREE.Vector3(18, 6, 18));
    var size = box.getSize(new THREE.Vector3());
    var center = box.getCenter(new THREE.Vector3());
    var fov = camera.fov * Math.PI / 180;
    // Fit the model and leave at least 15% of the frame empty above its top.
    var fitH = (size.y * 1.22) / (2 * Math.tan(fov / 2) * 0.7);
    var fitW = (Math.max(size.x, size.z) * 1.08) / (2 * Math.tan(fov / 2) * Math.max(0.6, camera.aspect) * 0.78);
    var dist = Math.max(16, fitH, fitW) * (level1 ? 1.3 : (hero ? 1.06 : 1.2));
    camera.position.set(
      center.x - Math.sin(angle) * dist * Math.cos(elev),
      center.y + dist * Math.sin(elev) + size.y * (level1 ? 0.02 : 0.08),
      center.z - Math.cos(angle) * dist * Math.cos(elev)
    );
    camera.lookAt(center.x, center.y + size.y * (level1 ? -0.04 : -0.14), center.z);
  }

  function tick(now) {
    frameCamera(now);
    var closed = mode === "inside";
    var level1Light = state && (state.level || 1) === 1;
    if (interiorLight) interiorLight.intensity = level1Light ? (closed ? 0.8 : 1.0) : (warmScene ? 0.45 : (closed ? 2.2 : 1.5));
    if (interiorCool) interiorCool.intensity = warmScene ? 0.12 : (closed ? 0.7 : 0.4);
    if (window.OwlArchitect && lockedGroup) {
      var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      window.OwlArchitect.tick(lockedGroup, now, reducedMotion);
    }
    if (ghostGroup && !closed) {
      var pulse = 0.72 + Math.sin(now / 280) * 0.28;
      ghostGroup.traverse(function (child) {
        if (child.isMesh && child.material && child.material.emissive) {
          var base = child.userData.baseGlow == null ? 0.5 : child.userData.baseGlow;
          child.material.emissiveIntensity = base * pulse;
        }
      });
    }
    if (guideGroup) {
      var spark = guideGroup.getObjectByName("snap-spark");
      if (spark) {
        var flare = 1 + Math.sin(now / 160) * 0.18;
        spark.scale.set(flare, flare, flare);
        spark.rotation.y = now / 900;
      }
      var owl = guideGroup.getObjectByName("owl-beacon");
      if (owl) owl.position.y = (owl.userData.baseY || 9.4) + Math.sin(now / 680) * 0.28;
    }
    var level1ArtOn = state && (state.level || 1) === 1 && level1Art && !level1Art.hidden;
    if (level1ArtOn && renderer && scene && camera) renderer.render(scene, camera);
    else if (composer) composer.render();
    else if (renderer && scene && camera) renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  beginBtn.addEventListener("click", function () {
    send({ action: "continue" });
  });

  placeBtn.addEventListener("click", function () {
    if (state && state.level > 1) {
      var body = { action: "place" };
      if (state.level >= 3) body.exterior_style = state.exterior_style || "mixed";
      send(body);
      return;
    }
    var piece = currentPiece();
    if (!piece) return;
    send({ action: "place", piece: piece });
  });

  function markSwatches(style) {
    ["brick", "siding", "stone"].forEach(function (name) {
      var btn = document.getElementById("swatch-" + name);
      if (!btn) return;
      var on = style === name;
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      btn.classList.toggle("is-selected", on);
    });
  }

  function fillSwatches() {
    if (!window.OwlArchitect || !window.OwlArchitect.fillSwatch) return;
    ["brick", "siding", "stone"].forEach(function (name) {
      var btn = document.getElementById("swatch-" + name);
      var chip = btn && btn.querySelector("canvas");
      if (chip) window.OwlArchitect.fillSwatch(chip, name);
    });
  }

  function refreshSwitch() {
    if (!levelSwitch || !state || state.step !== "celebrate") {
      if (levelSwitch) levelSwitch.hidden = true;
      return;
    }
    fetch("/api/owl-builders/progress", {
      method: "GET",
      headers: {
        "Accept": "application/json",
        "X-Owl-Player": playerToken()
      },
      credentials: "same-origin"
    }).then(function (response) {
      return response.json();
    }).then(function (data) {
      if (!state || state.step !== "celebrate" || !levelSwitch) return;
      var rows = (data && data.levels) || [];
      levelSwitch.textContent = "";
      rows.forEach(function (row) {
        if (!row || row.status === "locked") return;
        var btn = document.createElement("button");
        btn.type = "button";
        btn.setAttribute("data-level", String(row.level));
        btn.textContent = "Level " + row.level;
        if (Number(row.level) === (state.level || 1)) btn.setAttribute("aria-pressed", "true");
        levelSwitch.appendChild(btn);
      });
      levelSwitch.hidden = levelSwitch.children.length < 2;
    }).catch(function () {
      if (levelSwitch) levelSwitch.hidden = true;
    });
  }

  async function startLevel(level, replay) {
    if (busy) return;
    busy = true;
    try {
      var result = await post("/api/owl-builders/session", { replay: !!replay, level: level });
      var data = result.data || {};
      if (data.ok !== true) {
        caption.textContent = data.caption || "Let's finish the home before this one.";
        return;
      }
      soon.hidden = true;
      show(data);
      playList(data.playlist || []);
    } catch (err) {
      caption.textContent = "The owl blinked. Tap again.";
    } finally {
      busy = false;
    }
  }

  replayBtn.addEventListener("click", function () {
    if (!state) {
      openStart();
      return;
    }
    if ((state.level || 1) > 1) {
      if (state.caption) caption.textContent = state.caption;
      return;
    }
    playList(promptsFor(state.step));
  });

  if (nextBtn) {
    nextBtn.addEventListener("click", function () {
      if (!state || !state.next_level) return;
      startLevel(state.next_level, false);
    });
  }

  if (swatches) {
    swatches.addEventListener("click", function (event) {
      var btn = event.target.closest("button[data-style]");
      if (!btn || busy || !state) return;
      var style = btn.getAttribute("data-style");
      var next = state.exterior_style === style ? "mixed" : style;
      send({ action: "style", exterior_style: next });
    });
  }

  if (levelSwitch) {
    levelSwitch.addEventListener("click", function (event) {
      var btn = event.target.closest("button[data-level]");
      if (!btn) return;
      var level = Number(btn.getAttribute("data-level"));
      if (!level || (state && (state.level || 1) === level)) return;
      startLevel(level, false);
    });
  }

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
    stopVoice();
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
    if (nextBtn) nextBtn.hidden = true;
    if (swatches) swatches.hidden = true;
    if (levelSwitch) levelSwitch.hidden = true;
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

  againBtn.addEventListener("click", function () {
    var level = (state && state.level) || 1;
    startLevel(level, true);
  });

  readManifest();
  preloadLevel1Art();
  fillSwatches();
  setMuted(muted());
  try {
    setupScene();
  } catch (err) {
    fallback.hidden = false;
  }
  syncOverlay();
  openStart();
})();
