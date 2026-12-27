/* Owl Builders Level 1. Pick a pencil-sketch nest piece, then drag it onto the nest. */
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
  var settling = false;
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
  var hootTimer = null;
  var pickerOpen = false;
  var lifted = null;
  var drag = null;
  var PIECE_FOR_STEP = {
    base: "base",
    step: "step",
    notched_wall: "notched_wall",
    roof_1: "roof",
    roof_2: "roof",
    roof_3: "roof"
  };
  var COACH = {
    base: "Okay, now you have chosen the base first. So drag and drop it on the base.",
    step: "Okay, now you chose the step. So drag and drop it on the step.",
    notched_wall: "Okay, now you chose the wall. Now drag and drop it on any of the walls.",
    roof: "Okay, now you chose a roof piece. So drag and drop it on the roof."
  };
  var MISS_LINE = "Almost. Drag it onto its spot on the nest.";
  var WRONG_LINE = "The owl tilts its head, curious.";
  var ROUND_LINE = "The round piece wiggles, giggling.";
  var DONE_LINE = "You did it! The nest is cozy, and a tiny egg is resting here.";
  var SLOT_ART = {
    base: [{ x: 575, y: 566 }],
    step: [{ x: 532, y: 673 }],
    notched_wall: [
      { x: 468, y: 461 },
      { x: 860, y: 500 },
      { x: 250, y: 500 },
      { x: 576, y: 380 }
    ],
    roof_1: [{ x: 360, y: 329 }],
    roof_2: [{ x: 570, y: 314 }],
    roof_3: [{ x: 803, y: 330 }]
  };
  var SNAP_PX = 80;
  var KEY_STEP = 28;

  var caption = document.getElementById("caption");
  var captionBar = document.querySelector(".caption-bar");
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
    "level1-golden-owl.png",
    "piece-base.png",
    "piece-step.png",
    "piece-wall.png",
    "piece-round.png",
    "piece-roof.png",
    "piece-roof-left.png",
    "piece-roof-middle.png",
    "piece-roof-right.png"
  ];
  var STEP_LABEL = {
    intro: "Foundation base",
    base: "Foundation base",
    step: "The steps",
    notched_wall: "Nest wall",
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
  var picker = document.getElementById("piece-picker");
  var pickBtn = document.getElementById("pick-piece");
  var liftedPiece = document.getElementById("lifted-piece");
  var dropSpot = document.getElementById("drop-spot");
  var destOutline = document.getElementById("dest-outline");
  var hootCue = document.getElementById("hoot-cue");
  var furniture = document.getElementById("furniture");
  var tinyEgg = document.getElementById("tiny-egg");
  var moonDust = document.getElementById("moon-dust");
  var completeBadge = document.getElementById("complete-badge");
  var nestAura = document.getElementById("nest-aura");

  function reducedMotion() {
    return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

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
      cancelSpeech();
      if (captionTimer && captionClip) {
        resumeClip = captionClip;
        captionClip = null;
        clearCaptionTimer();
      }
      if (currentAudio) {
        try { currentAudio.pause(); } catch (err) { /* already stopped */ }
      }
    }
  }

  function showAudioControls(on) {
    replayBtn.hidden = true;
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
    if (!id || level1UsesSpeech()) return;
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

  function level1UsesSpeech() {
    return !gameRoot || gameRoot.getAttribute("data-level") === "1";
  }

  function clearCaptionTimer() {
    if (captionTimer) {
      clearTimeout(captionTimer);
      captionTimer = null;
    }
  }

  function cancelSpeech() {
    try {
      if (window.speechSynthesis) window.speechSynthesis.cancel();
    } catch (err) { /* captions still show */ }
  }

  function speakLine(text) {
    if (!text) return;
    caption.textContent = text;
    if (muted() || !level1UsesSpeech()) return;
    try {
      if (!window.speechSynthesis || typeof window.SpeechSynthesisUtterance !== "function") return;
      cancelSpeech();
      var line = new window.SpeechSynthesisUtterance(text);
      line.rate = 0.95;
      window.speechSynthesis.speak(line);
    } catch (err) { /* captions still show */ }
  }

  function clearHootCue() {
    if (hootTimer) {
      clearTimeout(hootTimer);
      hootTimer = null;
    }
    if (hootCue) hootCue.hidden = true;
  }

  function stopVoice() {
    playToken += 1;
    resumeClip = null;
    captionClip = null;
    clearCaptionTimer();
    haltAudio();
    stopHoot();
    cancelSpeech();
    clearHootCue();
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
      hootCue.textContent = "hoo-hoo";
    }
    setOwlMood("owl-hoot");
    if (hootTimer) clearTimeout(hootTimer);
    hootTimer = setTimeout(clearHootCue, 1500);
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
    if (text && !lifted) speakLine(safeCaption(text));
    if (!id) {
      if (done) done();
      return;
    }
    if (muted() || token !== playToken) {
      if (token === playToken) resumeClip = { id: id, done: done };
      return;
    }
    if (level1UsesSpeech()) {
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

  function safeCaption(text) {
    var value = String(text || "");
    if (/lower|slide me|glow|turn it/i.test(value)) {
      if (state && state.step === "celebrate") return DONE_LINE;
      return "Pick a piece";
    }
    return value;
  }

  function hidePlayChrome() {
    if (picker) picker.hidden = true;
    if (pickBtn) pickBtn.hidden = true;
    if (liftedPiece) liftedPiece.hidden = true;
    if (dropSpot) dropSpot.hidden = true;
    if (destOutline) destOutline.setAttribute("hidden", "");
    if (furniture) furniture.hidden = true;
    if (tinyEgg) tinyEgg.hidden = true;
    if (moonDust) moonDust.hidden = true;
    if (completeBadge) completeBadge.hidden = true;
    if (nestAura) nestAura.hidden = true;
    if (gameRoot) gameRoot.classList.remove("is-clear");
  }

  function showDelete(on) {
    if (deleteBtn) deleteBtn.hidden = !on;
  }

  function show(data) {
    state = data;
    csrf = data.csrf_token || csrf;
    mode = data.camera === "inside" ? "inside" : "guided";
    if (data.free_camera === true) mode = "guided";
    homeTitle.textContent = "Moon Nest";
    if (stepLabel) stepLabel.textContent = STEP_LABEL[data.step] || "Your home";
    if (pieceLabel) pieceLabel.textContent = "";
    if (data.step === "celebrate") speakLine(DONE_LINE);
    else if (data.caption) speakLine(safeCaption(data.caption));
    beginBtn.hidden = true;
    placeBtn.hidden = true;
    ownBtn.hidden = data.build_on_your_own !== true;
    againBtn.hidden = data.step !== "celebrate";
    if (data.step !== "celebrate") soon.hidden = true;
    startScreen.hidden = true;
    freshPanel.hidden = true;
    showAudioControls(true);
    lifted = null;
    drag = null;
    settling = false;
    pickerOpen = false;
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
    if (stepLabel) stepLabel.textContent = "";
    if (pieceLabel) pieceLabel.textContent = "";
    hidePlayChrome();
    showDelete(true);
    homeTitle.textContent = "Moon Nest";
    if (modeName === "saved") {
      startHeading.textContent = "Your home";
      startNote.textContent = title || "You have a home saved here.";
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
    showDelete(true);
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

  async function skipPlanning(data) {
    if (!data || data.step !== "intro") return data;
    state = data;
    csrf = data.csrf_token || csrf;
    var moved = await post("/api/owl-builders/step", {
      action: "continue",
      session_id: data.session_id
    });
    if (!moved.data || moved.data.ok !== true || !moved.data.step) {
      throw new Error("plan");
    }
    return moved.data;
  }

  async function enterPlay(data) {
    var ready = await skipPlanning(data);
    show(ready);
    playList(ready.playlist || promptsFor(ready.step));
    if (ready.step === "base") setOwlMood("owl-land");
    return ready;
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
      await enterPlay(result.data);
    } catch (err) {
      showStartError("The owl blinked. Tap Let's build to try again.");
    } finally {
      busy = false;
      startPlay.disabled = false;
      startResume.disabled = false;
    }
  }

  async function send(body) {
    if (busy || !state) return false;
    busy = true;
    try {
      body.session_id = state.session_id;
      var result = await post("/api/owl-builders/step", body);
      var data = result.data || {};
      if (data.ok === false) {
        setOwlMood("owl-tilt");
        speakLine(MISS_LINE);
        return false;
      }
      if (data.step) show(data);
      if (body.action === "place") playHoot("happy");
      if (data.step === "celebrate") speakLine(DONE_LINE);
      else playList(data.playlist || []);
      return data.ok === true;
    } catch (err) {
      speakLine("The owl blinked. Try Place again.");
      return false;
    } finally {
      busy = false;
    }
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
    frameLevel1Art();
    frameLevel1Owl();
    frameLifted();
    frameDropSpot();
    frameDestOutline();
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
    level1Art.dataset.plate = name === "level1-empty.png" ? "empty" : "built";
    level1Art.hidden = false;
    if (canvas) canvas.style.opacity = "0";
    frameLevel1Art();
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
    var content = { x: 148, y: 208, w: 860, h: 530 };
    var phone = (window.innerWidth || width) <= 480;
    var pickReserve = phone ? 88 : 0;
    var usableH = Math.max(1, height - pickReserve);
    var targetW = phone ? width : Math.min(width - 160, 1120);
    var targetH = phone ? usableH : Math.min(height - 16, 652);
    var emptyDesktop = !phone && level1Art && (level1Art.getAttribute("src") || "").indexOf("level1-empty.png") !== -1;
    // The empty platform can use the desktop width. Later plates keep the current fit.
    var scale = emptyDesktop ? targetW / content.w : Math.min(targetW / content.w, targetH / content.h);
    var drawW = artW * scale;
    var drawH = artH * scale;
    var left = (width - content.w * scale) / 2 - content.x * scale;
    var top = (phone ? usableH : height) / 2 - (content.y + content.h / 2) * scale;
    return {
      width: width,
      height: height,
      left: left,
      top: top,
      scale: scale,
      drawW: drawW,
      drawH: drawH
    };
  }

  function frameLevel1Art() {
    if (!level1Art || level1Art.hidden) return;
    var box = stageBox();
    level1Art.style.left = box.left + "px";
    level1Art.style.top = box.top + "px";
    level1Art.style.width = box.drawW + "px";
    level1Art.style.height = box.drawH + "px";
  }

  function frameLevel1Owl() {
    if (!level1Owl || level1Owl.hidden) return;
    var box = stageBox();
    var finished = level1Owl.dataset.finished === "1";
    var spots = currentSpots();
    var slot = spots[0] || { x: 576, y: 560 };
    var owlW = finished ? 168 : 132;
    var owlH = owlW * (696 / 1116);
    var center = nestCenter();
    var owlLeft;
    var owlTop;
    if (finished) {
      owlLeft = box.left + 760 * box.scale - owlW / 2;
      owlTop = box.top + 300 * box.scale - owlH * 0.7;
    } else if (lifted) {
      owlLeft = Math.min(box.width - owlW - 16, center.x + 118);
      owlTop = Math.max(12, center.y + 36);
    } else {
      owlLeft = box.left + (slot.x + 168) * box.scale - owlW / 2;
      owlTop = box.top + (slot.y - 8) * box.scale - owlH * 0.92;
    }
    level1Owl.style.width = owlW + "px";
    level1Owl.style.height = owlH + "px";
    level1Owl.style.left = owlLeft + "px";
    level1Owl.style.top = owlTop + "px";
  }

  function currentSpots() {
    if (!state) return [];
    return SLOT_ART[state.step] || [];
  }

  function artToStage(artX, artY) {
    var box = stageBox();
    return {
      x: box.left + artX * box.scale,
      y: box.top + artY * box.scale
    };
  }

  function nestCenter() {
    var box = stageBox();
    return {
      x: box.width / 2,
      y: box.height / 2
    };
  }

  function frameDropSpot() {
    if (!dropSpot || dropSpot.hidden || !state) return;
    var spots = currentSpots();
    if (!spots.length) return;
    var point = artToStage(spots[0].x, spots[0].y);
    dropSpot.style.left = point.x + "px";
    dropSpot.style.top = point.y + "px";
    dropSpot.dataset.step = state.step;
  }

  function destShapes() {
    if (!state) return [];
    if (state.step === "base") {
      return [[{ x: 326, y: 556 }, { x: 544, y: 440 }, { x: 884, y: 552 }, { x: 636, y: 649 }]];
    }
    if (state.step === "step") {
      return [[
        { x: 337, y: 598 }, { x: 477, y: 606 }, { x: 497, y: 620 }, { x: 496, y: 672 },
        { x: 420, y: 708 }, { x: 290, y: 700 }, { x: 261, y: 689 }
      ]];
    }
    if (state.step === "notched_wall") {
      return [
        [{ x: 296, y: 338 }, { x: 640, y: 400 }, { x: 638, y: 612 }, { x: 300, y: 534 }],
        [{ x: 642, y: 400 }, { x: 918, y: 330 }, { x: 910, y: 532 }, { x: 640, y: 612 }],
        [{ x: 264, y: 312 }, { x: 302, y: 338 }, { x: 304, y: 536 }, { x: 266, y: 508 }],
        [{ x: 314, y: 322 }, { x: 892, y: 316 }, { x: 864, y: 498 }, { x: 334, y: 508 }]
      ];
    }
    if (String(state.step || "").indexOf("roof_") === 0) {
      var index = state.step === "roof_1" ? 0 : state.step === "roof_2" ? 1 : 2;
      var left = { x: 258, y: 302 };
      var back = { x: 546, y: 232 };
      var right = { x: 926, y: 296 };
      var front = { x: 640, y: 424 };
      var t0 = index / 3;
      var t1 = (index + 1) / 3;
      function along(a, b, t) {
        return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
      }
      function near(t) { return t <= 0.5 ? along(left, front, t * 2) : along(front, right, (t - 0.5) * 2); }
      function far(t) { return t <= 0.5 ? along(left, back, t * 2) : along(back, right, (t - 0.5) * 2); }
      return [[far(t0), far(t1), near(t1), near(t0)]];
    }
    return [];
  }

  function frameDestOutline() {
    if (!destOutline || destOutline.hasAttribute("hidden") || !state) return;
    var box = stageBox();
    destOutline.style.left = box.left + "px";
    destOutline.style.top = box.top + "px";
    destOutline.style.width = box.drawW + "px";
    destOutline.style.height = box.drawH + "px";
    destOutline.setAttribute("viewBox", "0 0 1152 864");
    var shapes = destShapes();
    var markup = "";
    shapes.forEach(function (shape) {
      var d = shape.map(function (point, index) {
        return (index ? "L" : "M") + point.x.toFixed(1) + " " + point.y.toFixed(1);
      }).join(" ") + " Z";
      markup += '<path d="' + d + '" fill="rgba(232,224,208,0.16)" stroke="rgba(244,236,220,0.98)" stroke-width="5.2" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="9 5"/>';
      markup += '<path d="' + d + '" fill="none" stroke="rgba(176,168,152,0.82)" stroke-width="2.1" stroke-linejoin="round" stroke-dasharray="3 6"/>';
    });
    destOutline.innerHTML = markup;
    destOutline.dataset.step = state.step;
  }

  function frameLifted() {
    if (!liftedPiece || liftedPiece.hidden || !lifted) return;
    var w = liftedPiece.offsetWidth || 160;
    var h = liftedPiece.offsetHeight || 72;
    liftedPiece.style.left = (lifted.x - w / 2) + "px";
    liftedPiece.style.top = (lifted.y - h / 2) + "px";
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

  function visibleCards() {
    if (!picker) return [];
    return Array.prototype.filter.call(picker.querySelectorAll(".picker-card"), function (btn) {
      return !btn.hidden;
    });
  }

  function syncPickerCards() {
    if (!picker || !state) return;
    var roofing = String(state.step || "").indexOf("roof_") === 0;
    Array.prototype.forEach.call(picker.querySelectorAll(".picker-card"), function (btn) {
      var kind = btn.getAttribute("data-piece");
      var roof = btn.classList.contains("roof-piece");
      if (roofing) btn.hidden = !roof;
      else if (kind === "round") btn.hidden = false;
      else btn.hidden = roof;
    });
    picker.classList.toggle("is-roofing", roofing);
    picker.classList.toggle("is-settling", !!settling);
  }

  function syncPlayChrome() {
    hidePlayChrome();
    if (!state || (startScreen && !startScreen.hidden)) {
      showDelete(true);
      return;
    }
    showDelete(state.step === "celebrate");
    if (state.step === "celebrate") {
      furniture.hidden = false;
      tinyEgg.hidden = false;
      completeBadge.hidden = false;
      if (nestAura) nestAura.hidden = false;
      gameRoot.classList.add("is-clear");
      frameAura();
      return;
    }
    pickBtn.hidden = !!lifted || pickerOpen;
    if (pickerOpen) {
      picker.hidden = false;
      syncPickerCards();
    }
    if (lifted) {
      liftedPiece.hidden = false;
      liftedPiece.dataset.kind = lifted.kind;
      dropSpot.hidden = false;
      if (destOutline) destOutline.removeAttribute("hidden");
      frameLifted();
      frameDropSpot();
      frameDestOutline();
    }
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
    speakLine(DONE_LINE);
  }

  function syncHouse() {
    syncLevel1Art();
    if (state) placeLevel1Owl();
  }

  function frameCamera() {
    if (level1Art && !level1Art.hidden) {
      frameLevel1Art();
      frameLevel1Owl();
      frameLifted();
      frameDropSpot();
      frameDestOutline();
      frameFurniture();
      frameAura();
    }
  }

  function tick() {
    frameCamera();
    if (renderer && scene && camera) renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  function currentOfferPiece() {
    var offer = state && state.offer;
    if (!offer) return null;
    return {
      type: offer.type,
      size_ft: offer.size_ft,
      x: offer.x,
      y: offer.y,
      rotation: offer.rotation
    };
  }

  function nearSpot() {
    if (!lifted || !state) return false;
    var spots = currentSpots();
    for (var i = 0; i < spots.length; i += 1) {
      var point = artToStage(spots[i].x, spots[i].y);
      var dx = lifted.x - point.x;
      var dy = lifted.y - point.y;
      if (Math.sqrt(dx * dx + dy * dy) <= SNAP_PX) return true;
    }
    return false;
  }

  function liftToCenter(kind, roof) {
    var center = nestCenter();
    lifted = { kind: kind, roof: roof || "", x: center.x, y: center.y };
    pickerOpen = false;
    settling = false;
    syncPlayChrome();
    var coach = kind === "roof" ? COACH.roof : COACH[kind];
    speakLine(coach);
    if (liftedPiece) liftedPiece.focus();
  }

  function returnToCenter() {
    if (!lifted) return;
    var center = nestCenter();
    settling = true;
    if (picker) picker.classList.add("is-settling");
    if (!reducedMotion() && liftedPiece) liftedPiece.classList.add("is-returning");
    lifted.x = center.x;
    lifted.y = center.y;
    frameLifted();
    setOwlMood("owl-tilt");
    speakLine(MISS_LINE);
    // The piece is already back on the nest, so the next drag can start
    // while the short return motion finishes.
    settling = false;
    if (picker) picker.classList.remove("is-settling");
    window.setTimeout(function () {
      if (liftedPiece) liftedPiece.classList.remove("is-returning");
    }, reducedMotion() ? 0 : 450);
  }

  async function tryDrop() {
    if (!state || !lifted || busy || settling) return;
    if (!nearSpot()) {
      returnToCenter();
      return;
    }
    var piece = currentOfferPiece();
    if (!piece) return;
    settling = true;
    if (picker) picker.classList.add("is-settling");
    var spots = currentSpots();
    var target = artToStage(spots[0].x, spots[0].y);
    lifted.x = target.x;
    lifted.y = target.y;
    frameLifted();
    var ok = await send({ action: "place", piece: piece });
    settling = false;
    if (!ok && lifted) returnToCenter();
  }

  function openPicker() {
    if (!state || state.step === "celebrate" || busy || settling || lifted) return;
    unlockAudio();
    pickerOpen = true;
    syncPlayChrome();
    var cards = visibleCards();
    if (cards[0]) cards[0].focus();
  }

  function chooseCard(button) {
    if (!state || !pickerOpen || settling || busy) return;
    unlockAudio();
    var kind = button.getAttribute("data-piece");
    if (kind === "round") {
      button.classList.remove("is-wiggling");
      void button.offsetWidth;
      button.classList.add("is-wiggling");
      speakLine(ROUND_LINE);
      setOwlMood("owl-tilt");
      window.setTimeout(function () {
        button.classList.remove("is-wiggling");
      }, 600);
      return;
    }
    var needed = PIECE_FOR_STEP[state.step];
    var roof = button.getAttribute("data-roof") || "";
    // Any roof card is the next roof piece. The child still drags it onto the next roof spot.
    if (kind !== needed) {
      setOwlMood("owl-tilt");
      speakLine(WRONG_LINE);
      return;
    }
    liftToCenter(kind, roof);
  }

  function moveLifted(dx, dy) {
    if (!lifted || settling || busy) return;
    var stage = liftedPiece.parentElement;
    var w = stage.clientWidth;
    var h = stage.clientHeight;
    lifted.x = Math.max(24, Math.min(w - 24, lifted.x + dx));
    lifted.y = Math.max(24, Math.min(h - 24, lifted.y + dy));
    frameLifted();
  }

  function pointerPoint(event) {
    var stage = liftedPiece.parentElement.getBoundingClientRect();
    return { x: event.clientX - stage.left, y: event.clientY - stage.top };
  }

  if (pickBtn) {
    pickBtn.addEventListener("click", function () {
      openPicker();
    });
  }

  if (picker) {
    picker.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-piece]");
      if (btn) chooseCard(btn);
    });
  }

  if (liftedPiece) {
    liftedPiece.addEventListener("pointerdown", function (event) {
      if (!lifted || settling || busy) return;
      event.preventDefault();
      liftedPiece.setPointerCapture(event.pointerId);
      var point = pointerPoint(event);
      drag = { id: event.pointerId, dx: lifted.x - point.x, dy: lifted.y - point.y };
      liftedPiece.classList.add("is-dragging");
      liftedPiece.focus();
    });
    liftedPiece.addEventListener("pointermove", function (event) {
      if (!drag || drag.id !== event.pointerId || !lifted) return;
      var point = pointerPoint(event);
      lifted.x = point.x + drag.dx;
      lifted.y = point.y + drag.dy;
      frameLifted();
    });
    function endDrag(event) {
      if (!drag || (event && drag.id !== event.pointerId)) return;
      drag = null;
      liftedPiece.classList.remove("is-dragging");
      tryDrop();
    }
    liftedPiece.addEventListener("pointerup", endDrag);
    liftedPiece.addEventListener("pointercancel", endDrag);
  }

  window.addEventListener("keydown", function (event) {
    if (!state || (startScreen && !startScreen.hidden)) return;
    unlockAudio();
    var key = event.key;
    if (pickerOpen) {
      var cards = visibleCards();
      var index = cards.indexOf(document.activeElement);
      if (key === "ArrowRight" || key === "ArrowDown") {
        event.preventDefault();
        if (cards.length) cards[(Math.max(index, 0) + 1) % cards.length].focus();
      } else if (key === "ArrowLeft" || key === "ArrowUp") {
        event.preventDefault();
        if (cards.length) cards[(Math.max(index, 0) - 1 + cards.length) % cards.length].focus();
      } else if (key === "Enter" || key === " ") {
        if (document.activeElement && document.activeElement.classList.contains("picker-card")) {
          event.preventDefault();
          chooseCard(document.activeElement);
        }
      } else if (key === "Escape") {
        pickerOpen = false;
        syncPlayChrome();
        if (pickBtn) pickBtn.focus();
      }
      return;
    }
    if (lifted) {
      if (key === "ArrowLeft") { event.preventDefault(); moveLifted(-KEY_STEP, 0); }
      else if (key === "ArrowRight") { event.preventDefault(); moveLifted(KEY_STEP, 0); }
      else if (key === "ArrowUp") { event.preventDefault(); moveLifted(0, -KEY_STEP); }
      else if (key === "ArrowDown") { event.preventDefault(); moveLifted(0, KEY_STEP); }
      else if (key === "Enter" || key === " ") { event.preventDefault(); tryDrop(); }
      return;
    }
    if ((key === "Enter" || key === " ") && document.activeElement === pickBtn) {
      event.preventDefault();
      openPicker();
    }
  });

  window.addEventListener("pointerdown", unlockAudio, { once: false });

  if (captionBar) {
    captionBar.addEventListener("click", function () {
      clearHootCue();
    });
  }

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
      await enterPlay(started.data);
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
    lifted = null;
    hideLevel1Art();
    hidePlayChrome();
    beginBtn.hidden = true;
    placeBtn.hidden = true;
    ownBtn.hidden = true;
    againBtn.hidden = true;
    homeTitle.textContent = "Moon Nest";
    if (stepLabel) stepLabel.textContent = "Let's begin";
    if (pieceLabel) pieceLabel.textContent = "";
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
      await enterPlay(data);
    } catch (err) {
      caption.textContent = "The owl blinked. Tap Build with Owl again.";
    } finally {
      busy = false;
    }
  });

  readManifest();
  preloadLevel1Art();
  setMuted(muted());
  window.addEventListener("resize", resize);
  try {
    setupScene();
  } catch (err) {
    fallback.hidden = false;
  }
  syncOverlay();
  openStart();
})();
