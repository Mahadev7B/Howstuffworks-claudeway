/* Hoot's Way Home, Level 1 (The Fall).
   Narration plays the five pre-generated clips in static/play/way-home/audio.
   Captions are set before any clip starts, and they stay on screen when
   muted or when a clip cannot play. Pip and the paths are buttons, so
   Enter and Space activate a tap. */
(function () {
  var STORAGE_KEY = "hoots-way-home";
  var ART = {
    feather: '<svg viewBox="0 0 64 96" aria-hidden="true"><path d="M32 6 C46 28 50 50 32 90 C14 50 18 28 32 6 Z" fill="#f6c445" stroke="#8a5a10" stroke-width="3"/><path d="M32 16 L32 86" stroke="#fff6d2" stroke-width="3" stroke-linecap="round"/><path d="M32 30 L20 40 M32 46 L18 58 M32 62 L20 72 M32 30 L44 40 M32 46 L46 58 M32 62 L44 72" fill="none" stroke="#8a5a10" stroke-width="2" stroke-linecap="round"/></svg>',
    leaf: '<svg viewBox="0 0 64 80" aria-hidden="true"><path d="M32 8 C50 24 54 44 32 72 C10 44 14 24 32 8 Z" fill="#3d9a4a" stroke="#1d4d28" stroke-width="3"/><path d="M32 18 L32 64" stroke="#1d4d28" stroke-width="2"/></svg>',
    pinecone: '<svg viewBox="0 0 64 80" aria-hidden="true"><ellipse cx="32" cy="44" rx="16" ry="24" fill="#8a5a32" stroke="#4a2e18" stroke-width="3"/><path d="M20 36 H44 M18 46 H46 M20 56 H44" stroke="#4a2e18" stroke-width="3" stroke-linecap="round"/></svg>'
  };
  var BADGE_ART = '<svg viewBox="0 0 40 64" aria-hidden="true"><path d="M20 4 C30 18 32 34 20 60 C8 34 10 18 20 4 Z" fill="#fff6d2" stroke="#8a5a10" stroke-width="2"/></svg>';

  var dataEl = document.getElementById("way-home-data");
  var stage = document.getElementById("stage");
  var veil = document.getElementById("veil");
  var levelName = document.getElementById("level-name");
  var pip = document.getElementById("pip");
  var pathsEl = document.getElementById("paths");
  var rewardEl = document.getElementById("reward");
  var medalName = document.getElementById("medal-name");
  var captionBar = document.getElementById("caption-bar");
  var captionEl = document.getElementById("caption");
  var factEl = document.getElementById("fact");
  var muteBtn = document.getElementById("mute");
  var stopBtn = document.getElementById("stop-voice");
  var badgeSlot = document.getElementById("badge-slot");

  var CLIPS = {
    start: "/static/play/way-home/audio/level-1-start.mp3",
    choose: "/static/play/way-home/audio/level-1-choose.mp3",
    wrong: "/static/play/way-home/audio/level-1-wrong.mp3",
    reward: "/static/play/way-home/audio/level-1-reward.mp3",
    fact: "/static/play/way-home/audio/level-1-fact.mp3"
  };

  var level = null;
  var factText = "";
  var muted = false;
  var progress = { level: 1, eyesOpen: false, complete: false, badges: [] };
  var playToken = 0;
  var pathsReady = false;
  var player = null;
  try {
    player = new Audio();
  } catch (err) {
    player = null;
  }

  function reducedMotion() {
    return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  function loadProgress() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      var saved = JSON.parse(raw);
      muted = saved.mute === true;
      progress.eyesOpen = saved.eyesOpen === true;
      progress.complete = saved.complete === true;
      progress.badges = [];
      if (Array.isArray(saved.badges)) {
        saved.badges.forEach(function (id) {
          if (id === "golden-feather") progress.badges.push(id);
        });
      }
      if (progress.complete && progress.badges.indexOf("golden-feather") === -1) {
        progress.badges.push("golden-feather");
      }
    } catch (err) {
      muted = false;
      progress = { level: 1, eyesOpen: false, complete: false, badges: [] };
    }
  }

  function saveProgress() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
        mute: muted,
        level: 1,
        eyesOpen: progress.eyesOpen,
        complete: progress.complete,
        badges: progress.badges
      }));
    } catch (err) {
      /* The game still plays if storage is blocked. */
    }
  }

  function applyMute() {
    muteBtn.setAttribute("aria-pressed", muted ? "true" : "false");
    muteBtn.querySelector(".btn-label").textContent = muted ? "Unmute" : "Mute";
    var waves = muteBtn.querySelector(".sound-waves");
    if (waves) waves.style.display = muted ? "none" : "";
  }

  function markBadgeEarned() {
    badgeSlot.classList.add("is-earned");
    badgeSlot.innerHTML = BADGE_ART;
    badgeSlot.setAttribute("aria-label", level.reward.name);
  }

  function clipFor(line) {
    if (line === level.captions.start) return CLIPS.start;
    if (line === level.captions.choose) return CLIPS.choose;
    if (line === level.wrongLine) return CLIPS.wrong;
    if (line === level.captions.reward) return CLIPS.reward;
    if (line === factText) return CLIPS.fact;
    return "";
  }

  function haltPlayback() {
    if (!player) return;
    player.onended = null;
    player.onerror = null;
    try {
      player.pause();
    } catch (err) {
      /* The caption already shows the words. */
    }
  }

  function say(text) {
    captionEl.textContent = text;
    speakSequence([text]);
  }

  function speakSequence(lines) {
    if (muted) {
      return;
    }
    if (!player) {
      return;
    }
    var token = ++playToken;
    var queue = [];
    lines.forEach(function (line) {
      var src = clipFor(line);
      if (src) queue.push(src);
    });
    haltPlayback();
    function step() {
      if (token !== playToken || muted) return;
      var src = queue.shift();
      if (!src) return;
      player.onended = function () {
        if (token !== playToken) return;
        step();
      };
      player.onerror = function () {};
      try {
        player.src = src;
        var started = player.play();
        if (started && typeof started.catch === "function") {
          started.catch(function () {});
        }
      } catch (err) {
        /* The caption already shows the words. */
      }
    }
    step();
  }

  function stopVoice() {
    playToken += 1;
    haltPlayback();
  }

  function renderPaths() {
    pathsEl.replaceChildren();
    level.paths.forEach(function (path) {
      var button = document.createElement("button");
      button.type = "button";
      button.className = "path";
      button.dataset.pathId = path.id;
      var art = document.createElement("span");
      art.className = "path-art";
      art.setAttribute("aria-hidden", "true");
      art.innerHTML = ART[path.marker] || ART.leaf;
      var label = document.createElement("span");
      label.className = "path-label";
      label.textContent = path.label;
      button.append(art, label);
      button.addEventListener("click", function () {
        choose(path);
      });
      pathsEl.appendChild(button);
    });
  }

  function showPaths(speakChoose) {
    if (pathsReady) return;
    pathsReady = true;
    pathsEl.hidden = false;
    captionBar.dataset.tone = "choose";
    if (speakChoose) say(level.captions.choose);
    else captionEl.textContent = level.captions.choose;
  }

  function openEyes() {
    if (progress.complete || progress.eyesOpen) return;
    progress.eyesOpen = true;
    saveProgress();
    pip.classList.add("is-awake");
    pip.disabled = true;
    pip.setAttribute("aria-label", "Pip, eyes open");
    stage.dataset.scene = "bright";
    say(level.captions.choose);
    if (reducedMotion()) {
      showPaths(false);
      return;
    }
    var revealed = false;
    function reveal() {
      if (revealed) return;
      revealed = true;
      veil.removeEventListener("transitionend", onEnd);
      showPaths(false);
    }
    function onEnd(event) {
      if (event.target !== veil || event.propertyName !== "opacity") return;
      reveal();
    }
    veil.addEventListener("transitionend", onEnd);
    window.setTimeout(reveal, 900);
  }

  function showRetry() {
    captionBar.dataset.tone = "retry";
    factEl.hidden = true;
    say(level.wrongLine);
  }

  function showReward() {
    progress.complete = true;
    progress.eyesOpen = true;
    if (progress.badges.indexOf(level.reward.id) === -1) {
      progress.badges.push(level.reward.id);
    }
    saveProgress();
    stage.dataset.scene = "reward";
    pip.classList.add("is-awake");
    pip.disabled = true;
    pathsEl.hidden = true;
    rewardEl.hidden = false;
    medalName.textContent = level.reward.name;
    rewardEl.setAttribute("aria-label", level.reward.name);
    captionBar.dataset.tone = "reward";
    captionEl.textContent = level.captions.reward;
    factEl.hidden = false;
    factEl.textContent = factText;
    markBadgeEarned();
    speakSequence([level.captions.reward, factText]);
  }

  function choose(path) {
    if (progress.complete) return;
    if (path.correct === true) {
      showReward();
      return;
    }
    showRetry();
  }

  function boot() {
    var data;
    try {
      data = JSON.parse(dataEl.textContent);
    } catch (err) {
      captionEl.textContent = "Pip's story couldn't load. Please refresh.";
      return;
    }
    var levels = Array.isArray(data.levels) ? data.levels : [];
    for (var i = 0; i < levels.length; i++) {
      if (levels[i] && levels[i].id === 1) {
        level = levels[i];
        break;
      }
    }
    if (!level || level.interaction !== "tap") {
      captionEl.textContent = "Pip's story couldn't load. Please refresh.";
      return;
    }
    var facts = Array.isArray(data.facts) ? data.facts : [];
    for (var f = 0; f < facts.length; f++) {
      if (facts[f] && facts[f].level === 1 && typeof facts[f].text === "string") {
        factText = facts[f].text;
        break;
      }
    }
    levelName.textContent = level.name;
    loadProgress();
    applyMute();
    renderPaths();
    if (progress.complete) {
      showReward();
      document.body.dataset.ready = "true";
      return;
    }
    if (progress.eyesOpen) {
      pip.classList.add("is-awake");
      pip.disabled = true;
      pip.setAttribute("aria-label", "Pip, eyes open");
      stage.dataset.scene = "bright";
      showPaths(true);
      document.body.dataset.ready = "true";
      return;
    }
    stage.dataset.scene = "dark";
    captionBar.dataset.tone = "start";
    say(level.captions.start);
    document.body.dataset.ready = "true";
  }

  muteBtn.addEventListener("click", function () {
    muted = !muted;
    if (muted) stopVoice();
    applyMute();
    saveProgress();
  });

  stopBtn.addEventListener("click", function () {
    stopVoice();
  });

  pip.addEventListener("click", function () {
    openEyes();
  });

  document.addEventListener("visibilitychange", function () {
    if (document.hidden) stopVoice();
  });

  boot();
})();
