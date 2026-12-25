/* Owl Builders Level 1. The golden owl carries every Moon Nest piece. */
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
  var animating = false;
  var playToken = 0;
  var currentAudio = null;
  var resumeClip = null;
  var captionTimer = null;
  var captionClip = null;
  var mode = "guided";
  var renderer = null;
  var scene = null;
  var camera = null;
  var opusOk = null;
  var audioCtx = null;
  var hootNodes = [];
  var planIndex = 0;
  var owlSlot = 0;
  var owlDepth = 1;
  var wallTurn = 90;
  var carrying = null;
  var PLAN_ORDER = ["base", "step", "wall"];
  var SLOT_FOR_STEP = {
    base: 1,
    step: 1,
    notched_wall: 2,
    roof_1: 0,
    roof_2: 1,
    roof_3: 2
  };
  var SLOT_ART = {
    base: { x: 576, y: 590 },
    step: { x: 500, y: 668 },
    notched_wall: { x: 640, y: 500 },
    roof_1: { x: 500, y: 338 },
    roof_2: { x: 576, y: 318 },
    roof_3: { x: 660, y: 338 }
  };
  var PIECE_FOR_STEP = {
    base: "base",
    step: "step",
    notched_wall: "notched_wall",
    roof_1: "roof",
    roof_2: "roof",
    roof_3: "roof"
  };

  var caption = document.getElementById("caption");
  var stepLabel = document.getElementById("step-label");
  var pieceLabel = document.getElementById("piece-label");
  var homeTitle = document.getElementById("home-title");
  var canvas = document.getElementById("scene");
  var level1Art = document.getElementById("level1-art");
  var level1Owl = document.getElementById("level1-owl");
  var gameRoot = document.querySelector(".game");
  var level1ArtReady = {};
  var LEVEL1_ART = {
    intro: "level1-empty.png",
    base: "level1-empty.png",
    step: "level1-foundation.png",
    notched_wall: "level1-base.png",
    roof_1: "level1-wall-4.png",
    roof_2: "level1-roof-1.png",
    roof_3: "level1-roof-2.png",
    celebrate: "level1-complete.png"
  };
  var LEVEL1_ART_FILES = [
    "level1-empty.png",
    "level1-foundation.png",
    "level1-base.png",
    "level1-wall-1.png",
    "level1-wall-2.png",
    "level1-wall-3.png",
    "level1-wall-4.png",
    "level1-floor.png",
    "level1-door.png",
    "level1-roof.png",
    "level1-roof-1.png",
    "level1-roof-2.png",
    "level1-complete.png",
    "level1-golden-owl.png"
  ];
  var STEP_LABEL = {
    intro: "Plan the nest",
    base: "Foundation base",
    step: "The steps",
    notched_wall: "Glass wall",
    roof_1: "Roof piece one",
    roof_2: "Roof piece two",
    roof_3: "Roof piece three",
    celebrate: "Your home"
  };
  var beginBtn = document.getElementById("begin");
  var placeBtn = document.getElementById("place");
  var ownBtn = document.getElementById("own");
  var againBtn = document.getElementById("again");
  var replayBtn = document.getElementById("replay");
  var stopBtn = document.getElementById("stop-voice");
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
  var planIcons = document.getElementById("plan-icons");
  var archive = document.getElementById("piece-archive");
  var touchPad = document.getElementById("touch-pad");
  var slotGlow = document.getElementById("slot-glow");
  var carryPiece = document.getElementById("carry-piece");
  var hootCue = document.getElementById("hoot-cue");
  var furniture = document.getElementById("furniture");
  var tinyEgg = document.getElementById("tiny-egg");
  var moonDust = document.getElementById("moon-dust");
  var completeBadge = document.getElementById("complete-badge");
  var planPrompt = document.getElementById("plan-prompt");
  var nestAura = document.getElementById("nest-aura");
  var moveLeft = document.getElementById("move-left");
  var moveRight = document.getElementById("move-right");
  var rotateBtn = document.getElementById("rotate-piece");
  var placePieceBtn = document.getElementById("place-piece");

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
      stopHoot();
      if (captionTimer && captionClip) {
        resumeClip = captionClip;
        captionClip = null;
        clearCaptionTimer();
      }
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
    if (stopBtn) stopBtn.hidden = !on;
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
    if (!id || level1CaptionsOnly()) return;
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

  function stopHoot() {
    hootNodes.forEach(function (node) {
      try { node.stop(); } catch (err) { /* already stopped */ }
    });
    hootNodes = [];
  }

  function level1CaptionsOnly() {
    return !gameRoot || gameRoot.getAttribute("data-level") === "1";
  }

  function clearCaptionTimer() {
    if (captionTimer) {
      clearTimeout(captionTimer);
      captionTimer = null;
    }
  }

  function stopVoice() {
    playToken += 1;
    resumeClip = null;
    captionClip = null;
    clearCaptionTimer();
    haltAudio();
    stopHoot();
    if (hootCue) hootCue.hidden = true;
  }

  function unlockAudio() {
    try {
      var Ctor = window.AudioContext || window.webkitAudioContext;
      if (!Ctor) return;
      if (!audioCtx) audioCtx = new Ctor();
      if (audioCtx.state === "suspended" && audioCtx.resume) audioCtx.resume();
    } catch (err) { /* silent fallback */ }
  }

  function playHoot(kind) {
    unlockAudio();
    if (hootCue) {
      hootCue.hidden = false;
      hootCue.textContent = kind === "victory" ? "hoo-hoo!" : "hoo-hoo";
    }
    setOwlMood("owl-hoot");
    if (kind === "victory") caption.textContent = "Hoo-hoo! Moon dust dances.";
    if (muted() || !audioCtx) return;
    try {
      stopHoot();
      var now = audioCtx.currentTime;
      [[now, 392], [now + 0.28, 330]].forEach(function (pair) {
        var osc = audioCtx.createOscillator();
        var gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(pair[1], pair[0]);
        gain.gain.setValueAtTime(0.0001, pair[0]);
        gain.gain.exponentialRampToValueAtTime(kind === "victory" ? 0.09 : 0.06, pair[0] + 0.04);
        gain.gain.exponentialRampToValueAtTime(0.0001, pair[0] + 0.24);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(pair[0]);
        osc.stop(pair[0] + 0.26);
        hootNodes.push(osc);
      });
    } catch (err) { /* silent fallback */ }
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
    if (level1CaptionsOnly()) {
      var hold = Math.min(3600, Math.max(1200, (text || "").length * 42));
      clearCaptionTimer();
      captionClip = { id: id, done: done };
      captionTimer = setTimeout(function () {
        captionTimer = null;
        captionClip = null;
        if (token !== playToken) return;
        if (done) done();
      }, hold);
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

  function offerWords(offer) {
    if (!offer) return "";
    if (offer.type === "base") return "Wide flat base";
    if (offer.type === "step") return "Long flat plank";
    if (offer.type === "notched_wall") return "Notched glass wall";
    if (offer.type === "roof") return "Roof piece";
    return "";
  }

  function hidePlayChrome() {
    if (planIcons) planIcons.hidden = true;
    if (archive) archive.hidden = true;
    if (touchPad) touchPad.hidden = true;
    if (slotGlow) slotGlow.hidden = true;
    if (carryPiece) carryPiece.hidden = true;
    if (furniture) furniture.hidden = true;
    if (tinyEgg) tinyEgg.hidden = true;
    if (moonDust) moonDust.hidden = true;
    if (completeBadge) completeBadge.hidden = true;
    if (planPrompt) planPrompt.hidden = true;
    if (nestAura) nestAura.hidden = true;
    if (gameRoot) gameRoot.classList.remove("is-clear");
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
    beginBtn.hidden = true;
    placeBtn.hidden = true;
    ownBtn.hidden = data.build_on_your_own !== true;
    againBtn.hidden = data.step !== "celebrate";
    if (data.step !== "celebrate") soon.hidden = true;
    startScreen.hidden = true;
    freshPanel.hidden = true;
    showAudioControls(true);
    carrying = null;
    wallTurn = data.step === "notched_wall" ? 90 : 0;
    owlSlot = 0;
    syncHouse();
    syncPlayChrome();
    syncOverlay();
    if (data.preload) preload(data.preload);
    if (data.step === "celebrate") playClearPayoff();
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

  function paintStart(modeName, title) {
    startScreen.hidden = false;
    freshPanel.hidden = true;
    beginBtn.hidden = true;
    placeBtn.hidden = true;
    ownBtn.hidden = true;
    againBtn.hidden = true;
    stepLabel.textContent = "";
    pieceLabel.textContent = "";
    hidePlayChrome();
    if (modeName === "saved") {
      startHeading.textContent = "Your home";
      startNote.textContent = title || "You have a home saved here.";
      if (title) homeTitle.textContent = title;
      caption.textContent = "You have a home saved here.";
      startPlay.hidden = true;
      startResume.hidden = false;
      startFresh.hidden = false;
    } else if (modeName === "wait") {
      startHeading.textContent = "Your home";
      startNote.textContent = "Looking for your home.";
      caption.textContent = "Looking for your home.";
      startPlay.hidden = true;
      startResume.hidden = true;
      startFresh.hidden = true;
    } else if (modeName === "error") {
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
    hideLevel1Art();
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
    unlockAudio();
    try {
      var result = await post("/api/owl-builders/session", { replay: false });
      if (!result.data || result.data.ok !== true) {
        showStartError((result.data && result.data.caption) || "The owl blinked. Tap Let's build to try again.");
        return;
      }
      var data = result.data;
      planIndex = 0;
      show(data);
      playList(data.playlist || promptsFor(data.step));
      if (data.step === "intro") setOwlMood("owl-land");
    } catch (err) {
      showStartError("The owl blinked. Tap Let's build to try again.");
    } finally {
      busy = false;
      startPlay.disabled = false;
      startResume.disabled = false;
    }
  }

  async function send(body) {
    if (busy || animating || !state) return;
    busy = true;
    setControlsDisabled(true);
    try {
      body.session_id = state.session_id;
      var result = await post("/api/owl-builders/step", body);
      var data = result.data || {};
      if (data.caption) caption.textContent = data.caption;
      if (data.step) show(data);
      if (data.ok === false) {
        setOwlMood("owl-shake");
        caption.textContent = data.caption || "Almost. Slide me over the glow, then tap Lower.";
      } else if (body.action === "place") {
        playHoot("happy");
      }
      playList(data.playlist || []);
    } catch (err) {
      caption.textContent = "The owl blinked. Try Place again.";
    } finally {
      busy = false;
      setControlsDisabled(false);
    }
  }

  function setControlsDisabled(on) {
    [placeBtn, beginBtn, moveLeft, moveRight, rotateBtn, placePieceBtn].forEach(function (btn) {
      if (btn) btn.disabled = !!on;
    });
  }

  function setupScene() {
    if (typeof THREE === "undefined") {
      fallback.hidden = false;
      return;
    }
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    } catch (err) {
      fallback.hidden = false;
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x0a1829);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.domElement.style.display = "block";
    canvas.replaceWith(renderer.domElement);
    canvas = renderer.domElement;
    canvas.id = "scene";
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(38, 1, 0.1, 300);
    resize();
    window.addEventListener("resize", resize);
    requestAnimationFrame(tick);
  }

  function resize() {
    frameLevel1Owl();
    frameSlot();
    if (!renderer || !camera) return;
    var parent = renderer.domElement.parentElement;
    var width = parent.clientWidth || window.innerWidth;
    var height = parent.clientHeight || 400;
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(1, height);
    camera.updateProjectionMatrix();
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

  function hideLevel1Art() {
    if (level1Art) {
      level1Art.hidden = true;
      level1Art.removeAttribute("src");
    }
    if (level1Owl) level1Owl.hidden = true;
    if (canvas) canvas.style.opacity = "";
  }

  function artForState() {
    if (!state) return "level1-empty.png";
    if (state.step === "celebrate") return "level1-complete.png";
    var pieces = state.pieces || [];
    function placed(type) {
      return pieces.some(function (piece) { return piece.type === type; });
    }
    var roofs = pieces.filter(function (piece) { return piece.type === "roof"; }).length;
    if (roofs >= 2 || state.step === "roof_3") return "level1-roof-2.png";
    if (roofs >= 1 || state.step === "roof_2") return "level1-roof-1.png";
    if (placed("notched_wall") || state.step === "roof_1") return "level1-wall-4.png";
    if (placed("step")) return "level1-base.png";
    if (placed("base")) return "level1-foundation.png";
    return "level1-empty.png";
  }

  function syncLevel1Art() {
    if (!level1Art) return;
    if (!state) {
      hideLevel1Art();
      return;
    }
    preloadLevel1Art();
    var name = artForState();
    var next = "/static/owl_builders/art/" + name;
    if (level1Art.getAttribute("src") !== next) level1Art.setAttribute("src", next);
    level1Art.hidden = false;
    if (canvas) canvas.style.opacity = "0";
  }

  function placeLevel1Owl() {
    if (!level1Owl) return;
    var finished = state && state.step === "celebrate";
    level1Owl.dataset.finished = finished ? "1" : "0";
    if (level1Owl.getAttribute("src") !== "/static/owl_builders/art/level1-golden-owl.png") {
      level1Owl.setAttribute("src", "/static/owl_builders/art/level1-golden-owl.png");
    }
    level1Owl.hidden = false;
    frameLevel1Owl();
  }

  function stageBox() {
    var stage = (level1Art && level1Art.parentElement) || (canvas && canvas.parentElement);
    if (!stage) return { width: 1, height: 1, left: 0, top: 0, scale: 1, drawW: 1, drawH: 1 };
    var width = stage.clientWidth || 1;
    var height = stage.clientHeight || 1;
    var artW = 1152;
    var artH = 864;
    var scale = Math.min(width / artW, height / artH);
    var drawW = artW * scale;
    var drawH = artH * scale;
    return {
      width: width,
      height: height,
      left: (width - drawW) / 2,
      top: (height - drawH) * 0.42,
      scale: scale,
      drawW: drawW,
      drawH: drawH
    };
  }

  function frameLevel1Owl() {
    if (!level1Owl || level1Owl.hidden) return;
    var box = stageBox();
    var finished = level1Owl.dataset.finished === "1";
    var roofing = state && String(state.step || "").indexOf("roof_") === 0;
    var slot = SLOT_ART[state && state.step] || { x: 576, y: 560 };
    var footX = finished ? 700 : (slot.x + (owlSlot - legalSlot()) * 54);
    var footY = finished ? 300 : (slot.y - 28 - owlDepth * 10);
    var owlW = (finished ? 188 : 168) * box.scale;
    var owlH = owlW * (696 / 1116);
    var owlLeft = box.left + footX * box.scale - owlW / 2;
    var owlTop = box.top + footY * box.scale - owlH * 0.92;
    if (carrying) owlTop -= owlH * 0.34;
    level1Owl.style.width = owlW + "px";
    level1Owl.style.height = owlH + "px";
    level1Owl.style.left = owlLeft + "px";
    level1Owl.style.top = owlTop + "px";
    if (carryPiece && !carryPiece.hidden) {
      carryPiece.style.left = (owlLeft + owlW * 0.36) + "px";
      carryPiece.style.top = (owlTop + owlH * 0.78) + "px";
      carryPiece.style.transform = "rotate(" + (carrying === "notched_wall" ? wallTurn : 0) + "deg)";
    }
    if (hootCue && !hootCue.hidden) {
      var cueLeft = owlLeft + owlW + 18;
      var cueTop = Math.max(8, owlTop - 18);
      var maxLeft = box.width - 150;
      if (cueLeft > maxLeft) cueLeft = Math.max(8, owlLeft - 150);
      hootCue.style.left = cueLeft + "px";
      hootCue.style.top = cueTop + "px";
    }
  }

  function legalSlot() {
    if (!state) return 1;
    return SLOT_FOR_STEP[state.step] == null ? 1 : SLOT_FOR_STEP[state.step];
  }

  function aligned() {
    if (!state || !carrying) return false;
    if (owlSlot !== legalSlot()) return false;
    if (state.step === "notched_wall" && wallTurn % 360 !== 0) return false;
    return true;
  }

  function frameSlot() {
    if (!slotGlow || slotGlow.hidden || !state) return;
    var box = stageBox();
    var art = SLOT_ART[state.step] || { x: 576, y: 590 };
    var w = 92;
    var h = 28;
    var left = box.left + art.x * box.scale - w / 2;
    var top = box.top + art.y * box.scale - h / 2;
    left = Math.max(8, Math.min(left, box.width - w - 8));
    top = Math.max(8, Math.min(top, box.height - h - 8));
    slotGlow.style.left = left + "px";
    slotGlow.style.top = top + "px";
    slotGlow.classList.toggle("is-amber", aligned());
    slotGlow.dataset.glow = aligned() ? "amber" : "pale";
  }

  function setOwlMood(name) {
    if (!level1Owl) return;
    level1Owl.classList.remove("owl-left", "owl-right", "owl-forward", "owl-back", "owl-carry", "owl-hoot", "owl-tilt", "owl-shake", "owl-land");
    if (name) level1Owl.classList.add(name);
    level1Owl.dataset.mood = name || "";
    window.setTimeout(function () {
      if (level1Owl) level1Owl.classList.remove(name);
    }, 750);
  }

  function syncPlayChrome() {
    hidePlayChrome();
    if (!state || (startScreen && !startScreen.hidden)) return;
    if (state.step === "intro") {
      planIcons.hidden = false;
      if (planPrompt) planPrompt.hidden = false;
      carryPiece.hidden = true;
      level1Owl.classList.remove("owl-carry");
      Array.prototype.forEach.call(planIcons.querySelectorAll(".plan-icon"), function (btn, index) {
        btn.classList.toggle("is-done", index < planIndex);
      });
      return;
    }
    if (state.step === "celebrate") {
      furniture.hidden = false;
      tinyEgg.hidden = false;
      completeBadge.hidden = false;
      if (nestAura) nestAura.hidden = false;
      gameRoot.classList.add("is-clear");
      frameAura();
      return;
    }
    archive.hidden = false;
    touchPad.hidden = false;
    rotateBtn.hidden = state.step !== "notched_wall";
    Array.prototype.forEach.call(archive.querySelectorAll(".archive-piece"), function (btn) {
      var kind = btn.getAttribute("data-piece");
      var roof = btn.classList.contains("roof-piece");
      if (state.step.indexOf("roof_") === 0) {
        btn.hidden = !roof;
      } else if (kind === "round") {
        btn.hidden = false;
      } else {
        btn.hidden = roof;
      }
    });
    slotGlow.hidden = false;
    if (carrying) {
      carryPiece.hidden = false;
      carryPiece.dataset.kind = carrying;
      level1Owl.classList.add("owl-carry");
    }
    frameSlot();
    frameLevel1Owl();
  }

  function placeOnArt(node, artX, artY, width, height) {
    if (!node) return;
    var box = stageBox();
    node.style.width = (width * box.scale) + "px";
    node.style.height = (height * box.scale) + "px";
    node.style.left = (box.left + artX * box.scale) + "px";
    node.style.top = (box.top + artY * box.scale) + "px";
  }

  function frameFurniture() {
    if (!state || state.step !== "celebrate") return;
    placeOnArt(document.querySelector(".leaf-bed"), 448, 456, 196, 112);
    placeOnArt(document.querySelector(".twig-table"), 628, 468, 128, 96);
    placeOnArt(document.querySelector(".firefly-lantern"), 742, 412, 92, 118);
    placeOnArt(tinyEgg, 508, 468, 62, 76);
  }

  function frameAura() {
    if (!nestAura || nestAura.hidden) return;
    var box = stageBox();
    var size = 420 * box.scale;
    nestAura.style.width = size + "px";
    nestAura.style.height = size * 0.72 + "px";
    nestAura.style.left = (box.left + 576 * box.scale - size / 2) + "px";
    nestAura.style.top = (box.top + 430 * box.scale - size * 0.36) + "px";
  }

  function spawnMoonDust() {
    if (!moonDust) return;
    moonDust.innerHTML = "";
    var spots = [
      [430, 250, 11], [520, 210, 8], [610, 240, 13], [700, 200, 7],
      [780, 260, 10], [470, 330, 8], [640, 300, 12], [760, 340, 7],
      [400, 420, 9], [820, 390, 8], [560, 180, 7], [690, 170, 10]
    ];
    var box = stageBox();
    spots.forEach(function (spot, index) {
      var bit = document.createElement("span");
      bit.className = "dust-bit";
      bit.style.width = (spot[2] * box.scale) + "px";
      bit.style.height = (spot[2] * box.scale) + "px";
      bit.style.left = (box.left + spot[0] * box.scale) + "px";
      bit.style.top = (box.top + spot[1] * box.scale) + "px";
      bit.style.animationDelay = (index * 0.28) + "s";
      moonDust.appendChild(bit);
    });
  }

  function playClearPayoff() {
    furniture.hidden = false;
    tinyEgg.hidden = false;
    completeBadge.hidden = false;
    moonDust.hidden = false;
    if (nestAura) nestAura.hidden = false;
    gameRoot.classList.add("is-clear");
    frameFurniture();
    frameAura();
    spawnMoonDust();
    playHoot("victory");
  }

  function syncHouse() {
    syncLevel1Art();
    if (state) placeLevel1Owl();
  }

  function frameCamera() {
    if (level1Art && !level1Art.hidden) {
      frameLevel1Owl();
      frameSlot();
      frameFurniture();
      frameAura();
    }
  }

  function tick() {
    frameCamera();
    if (renderer && scene && camera) renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  function moveOwl(dx, dy, mood) {
    if (!state || state.step === "intro" || state.step === "celebrate" || busy || animating) return;
    owlSlot = Math.max(0, Math.min(2, owlSlot + dx));
    owlDepth = Math.max(0, Math.min(2, owlDepth + dy));
    setOwlMood(mood);
    frameLevel1Owl();
    frameSlot();
  }

  function rotateWall() {
    if (!state || state.step !== "notched_wall" || busy || animating) return;
    wallTurn = (wallTurn + 90) % 360;
    frameLevel1Owl();
    frameSlot();
  }

  function currentOfferPiece() {
    var offer = state && state.offer;
    if (!offer) return null;
    return {
      type: offer.type,
      size_ft: offer.size_ft,
      x: offer.x,
      y: offer.y,
      rotation: state.step === "notched_wall" ? wallTurn : offer.rotation
    };
  }

  function tryPlace() {
    if (!state || busy || animating) return;
    if (!carrying) {
      caption.textContent = "Pick the nest piece, then I can carry it.";
      return;
    }
    if (!aligned()) {
      setOwlMood("owl-shake");
      if (slotGlow) {
        slotGlow.classList.remove("is-amber");
        slotGlow.dataset.glow = "pale";
      }
      caption.textContent = "Almost. Slide me over the glow, then tap Lower.";
      return;
    }
    var piece = currentOfferPiece();
    if (!piece) return;
    send({ action: "place", piece: piece });
  }

  function choosePlan(kind) {
    if (!state || state.step !== "intro" || busy || animating) return;
    unlockAudio();
    if (PLAN_ORDER[planIndex] !== kind) {
      setOwlMood("owl-tilt");
      caption.textContent = "The owl tilts its head, curious.";
      return;
    }
    planIndex += 1;
    playHoot("happy");
    syncPlayChrome();
    if (planIndex >= PLAN_ORDER.length) {
      send({ action: "continue" });
    }
  }

  function grabPiece(kind, button) {
    if (!state || busy || animating) return;
    unlockAudio();
    if (kind === "round") {
      if (button) {
        button.classList.remove("is-rolling");
        void button.offsetWidth;
        button.classList.add("is-rolling");
        window.setTimeout(function () {
          button.hidden = true;
          button.classList.remove("is-rolling");
        }, 800);
      }
      caption.textContent = "The round piece rolls away, giggling.";
      setOwlMood("owl-tilt");
      return;
    }
    var needed = PIECE_FOR_STEP[state.step];
    if (kind !== needed) {
      setOwlMood("owl-tilt");
      caption.textContent = "The owl tilts its head, curious.";
      return;
    }
    animating = true;
    setOwlMood("owl-forward");
    window.setTimeout(function () {
      carrying = kind;
      animating = false;
      owlSlot = 0;
      syncPlayChrome();
      caption.textContent = "Slide me over the glow, then tap Lower.";
    }, 280);
  }

  beginBtn.addEventListener("click", function () {
    send({ action: "continue" });
  });

  placeBtn.addEventListener("click", function () {
    tryPlace();
  });

  if (placePieceBtn) placePieceBtn.addEventListener("click", tryPlace);
  if (moveLeft) moveLeft.addEventListener("click", function () { moveOwl(-1, 0, "owl-left"); });
  if (moveRight) moveRight.addEventListener("click", function () { moveOwl(1, 0, "owl-right"); });
  if (rotateBtn) rotateBtn.addEventListener("click", rotateWall);

  if (planIcons) {
    planIcons.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-plan]");
      if (btn) choosePlan(btn.getAttribute("data-plan"));
    });
  }

  if (archive) {
    archive.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-piece]");
      if (btn) grabPiece(btn.getAttribute("data-piece"), btn);
    });
  }

  window.addEventListener("keydown", function (event) {
    if (!state || (startScreen && !startScreen.hidden)) return;
    unlockAudio();
    var key = event.key;
    if (key === "ArrowLeft" || key === "a" || key === "A") {
      event.preventDefault();
      moveOwl(-1, 0, "owl-left");
    } else if (key === "ArrowRight" || key === "d" || key === "D") {
      event.preventDefault();
      moveOwl(1, 0, "owl-right");
    } else if (key === "ArrowUp" || key === " " || key === "Enter") {
      event.preventDefault();
      if (state.step === "intro") return;
      tryPlace();
    } else if (key === "ArrowDown" || key === "r" || key === "R") {
      event.preventDefault();
      rotateWall();
    } else if (key === "w" || key === "W") {
      event.preventDefault();
      moveOwl(0, -1, "owl-forward");
    } else if (key === "s" || key === "S") {
      event.preventDefault();
      moveOwl(0, 1, "owl-back");
    }
  });

  window.addEventListener("pointerdown", unlockAudio, { once: false });

  replayBtn.addEventListener("click", function () {
    if (!state) {
      openStart();
      return;
    }
    playList(promptsFor(state.step));
  });

  if (stopBtn) {
    stopBtn.addEventListener("click", function () {
      stopVoice();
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
      planIndex = 0;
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
    hideLevel1Art();
    hidePlayChrome();
    beginBtn.hidden = true;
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
      planIndex = 0;
      show(data);
      playList(data.playlist || promptsFor(data.step));
    } catch (err) {
      caption.textContent = "The owl blinked. Tap Build with Owl again.";
    } finally {
      busy = false;
    }
  });

  readManifest();
  preloadLevel1Art();
  setMuted(muted());
  window.addEventListener("resize", frameLevel1Owl);
  try {
    setupScene();
  } catch (err) {
    fallback.hidden = false;
  }
  syncOverlay();
  openStart();
})();
