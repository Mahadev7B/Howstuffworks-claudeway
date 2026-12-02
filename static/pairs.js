(function () {
  "use strict";

  var data = JSON.parse(document.getElementById("pairs-data").textContent);
  var lessons = data.lessons || [];
  var bySlug = new Map();
  lessons.forEach(function (lesson) { bySlug.set(lesson.slug, lesson); });

  var MUTE_KEY = "hoot-pairs-muted";
  var NEST_KEY = "hoot-pairs-nest";
  var SETTINGS_KEY = "hoot-pairs-settings";

  var muteButton = document.getElementById("mute-toggle");
  var caption = document.getElementById("fact-caption");
  var speechNote = document.getElementById("speech-note");
  var form = document.getElementById("game-setup");
  var boardSection = document.getElementById("board-section");
  var grid = document.getElementById("leaf-grid");
  var flipCount = document.getElementById("flip-count");
  var roundNote = document.getElementById("round-note");
  var roundStatus = document.getElementById("round-status");
  var playAgain = document.getElementById("play-again");
  var nestList = document.getElementById("fact-nest");
  var nestEmpty = document.getElementById("nest-empty");

  var muted = false;
  var flips = 0;
  var lock = false;
  var openCards = [];
  var matchedPairs = 0;
  var pairCount = 0;
  var roundId = 0;
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var canSpeak = !!(window.speechSynthesis && typeof window.SpeechSynthesisUtterance === "function");

  function storageGet(key) {
    try { return window.localStorage.getItem(key); } catch (err) { return null; }
  }
  function storageSet(key, value) {
    try { window.localStorage.setItem(key, value); } catch (err) { /* private mode */ }
  }

  function stopSpeaking() {
    if (!window.speechSynthesis) return;
    try { window.speechSynthesis.cancel(); } catch (err) { /* already quiet */ }
  }

  function setMuted(next) {
    muted = !!next;
    muteButton.setAttribute("aria-pressed", muted ? "true" : "false");
    muteButton.querySelector(".btn-label").textContent = muted ? "Unmute" : "Mute";
    muteButton.setAttribute("aria-label", muted ? "Unmute" : "Mute");
    if (muted) stopSpeaking();
  }

  function speak(text) {
    caption.textContent = text;
    if (muted || !canSpeak) return;
    try {
      stopSpeaking();
      var utterance = new window.SpeechSynthesisUtterance(text);
      utterance.lang = "en-US";
      utterance.rate = 0.92;
      window.speechSynthesis.speak(utterance);
    } catch (err) {
      canSpeak = false;
      speechNote.hidden = false;
    }
  }

  function shuffle(items) {
    var copy = items.slice();
    for (var i = copy.length - 1; i > 0; i -= 1) {
      var j = Math.floor(Math.random() * (i + 1));
      var hold = copy[i];
      copy[i] = copy[j];
      copy[j] = hold;
    }
    return copy;
  }

  function selectedSize() {
    var chosen = form.querySelector('input[name="size"]:checked');
    var size = chosen ? Number(chosen.value) : 6;
    return size === 12 || size === 16 ? size : 6;
  }
  function selectedTheme() {
    var chosen = form.querySelector('input[name="theme"]:checked');
    return chosen ? chosen.value : "";
  }
  function trickyOn() {
    return document.getElementById("tricky-mode").checked;
  }

  function saveSettings() {
    storageSet(SETTINGS_KEY, JSON.stringify({
      size: String(selectedSize()),
      theme: selectedTheme(),
      tricky: trickyOn()
    }));
  }
  function restoreSettings() {
    var raw = storageGet(SETTINGS_KEY);
    if (!raw) return;
    var saved;
    try { saved = JSON.parse(raw); } catch (err) { return; }
    if (!saved || typeof saved !== "object") return;
    Array.prototype.forEach.call(form.querySelectorAll('input[name="size"]'), function (input) {
      if (input.value === String(saved.size)) input.checked = true;
    });
    var foundTheme = false;
    Array.prototype.forEach.call(form.querySelectorAll('input[name="theme"]'), function (input) {
      if (input.value === saved.theme) {
        input.checked = true;
        foundTheme = true;
      }
    });
    if (!foundTheme) {
      var allFacts = form.querySelector('input[name="theme"][value=""]');
      if (allFacts) allFacts.checked = true;
    }
    document.getElementById("tricky-mode").checked = saved.tricky === true;
  }

  function nestSlugs() {
    var raw = storageGet(NEST_KEY);
    if (!raw) return [];
    var parsed;
    try { parsed = JSON.parse(raw); } catch (err) { return []; }
    if (!Array.isArray(parsed)) return [];
    var seen = new Set();
    return parsed.filter(function (slug) {
      if (typeof slug !== "string" || !bySlug.has(slug) || seen.has(slug)) return false;
      seen.add(slug);
      return true;
    });
  }
  function saveNest(slugs) {
    storageSet(NEST_KEY, JSON.stringify(slugs));
  }

  function cloneTemplate(id) {
    return document.getElementById(id).content.cloneNode(true).firstElementChild;
  }

  function updateCounts() {
    flipCount.textContent = String(flips);
    document.getElementById("pair-count").textContent = matchedPairs + " of " + pairCount;
    var nestCount = document.getElementById("nest-count");
    if (nestCount) nestCount.textContent = String(nestSlugs().length);
  }

  function renderNest() {
    var slugs = nestSlugs();
    nestList.replaceChildren();
    updateCounts();
    var latest = slugs.length ? slugs[slugs.length - 1] : "";
    slugs.forEach(function (slug) {
      var lesson = bySlug.get(slug);
      var card = document.createElement("article");
      card.className = "nest-card" + (slug === latest ? " is-latest" : "");
      var head = document.createElement("div");
      head.className = "nest-head";
      var thumb = document.createElement("img");
      thumb.className = "nest-thumb";
      thumb.alt = lesson.image_alt;
      thumb.src = lesson.thumbnail_url;
      thumb.addEventListener("error", function () {
        if (thumb.getAttribute("src") !== data.fallback_image) thumb.src = data.fallback_image;
      });
      var title = document.createElement("p");
      title.className = "nest-title";
      title.textContent = lesson.title;
      head.append(thumb, title);
      var actions = document.createElement("div");
      actions.className = "nest-actions";
      var hear = document.createElement("button");
      hear.type = "button";
      hear.className = "nest-hear";
      hear.append(cloneTemplate("icon-hear"), document.createTextNode("Hear"));
      hear.setAttribute("aria-label", "Hear the fact about " + lesson.title);
      hear.addEventListener("click", function () { speak(lesson.fact); });
      var link = document.createElement("a");
      link.className = "nest-lesson";
      link.href = lesson.lesson_url;
      link.append(cloneTemplate("icon-lesson"), document.createTextNode("Lesson"));
      link.setAttribute("aria-label", "Lesson: " + lesson.title);
      actions.append(hear, link);
      card.append(head, actions);
      nestList.appendChild(card);
    });
  }

  function pin(lesson) {
    var slugs = nestSlugs();
    if (slugs.indexOf(lesson.slug) === -1) slugs.push(lesson.slug);
    saveNest(slugs);
    renderNest();
  }

  function labelFor(button, lesson) {
    if (!button.classList.contains("is-up")) return "Face-down leaf card";
    if (button.classList.contains("is-matched")) return "Matched. " + lesson.title;
    if (button.dataset.kind === "fact") return "Fact card. " + lesson.title;
    return "Picture card. " + lesson.title;
  }

  function showFace(button, up) {
    var lesson = bySlug.get(button.dataset.slug);
    var face = button.querySelector(".leaf-face");
    if (up) {
      button.classList.add("is-up");
      button.setAttribute("aria-pressed", "true");
      face.removeAttribute("aria-hidden");
    } else if (!button.classList.contains("is-matched")) {
      button.classList.remove("is-up");
      button.setAttribute("aria-pressed", "false");
      face.setAttribute("aria-hidden", "true");
    }
    var matched = button.classList.contains("is-matched");
    button.querySelector(".ring-solid").hidden = !matched;
    button.querySelector(".ring-dashed").hidden = !button.classList.contains("is-up") || matched;
    button.setAttribute("aria-label", labelFor(button, lesson));
  }

  function makeCard(lesson, kind) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "leaf-card";
    button.dataset.slug = lesson.slug;
    button.dataset.kind = kind;
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-label", "Face-down leaf card");

    var shape = document.createElement("span");
    shape.className = "leaf-shape";
    var back = document.createElement("span");
    back.className = "leaf-back";
    back.setAttribute("aria-hidden", "true");
    back.appendChild(cloneTemplate("leaf-back-svg"));

    var face = document.createElement("span");
    face.className = "leaf-face";
    face.setAttribute("aria-hidden", "true");
    if (kind === "fact") {
      var text = document.createElement("span");
      text.className = "fact-card-text";
      text.textContent = lesson.title;
      face.appendChild(text);
    } else {
      var img = document.createElement("img");
      img.alt = lesson.image_alt;
      img.src = lesson.thumbnail_url;
      img.addEventListener("error", function () {
        if (img.getAttribute("src") !== data.fallback_image) img.src = data.fallback_image;
      });
      face.appendChild(img);
    }
    shape.append(back, face);
    var solid = cloneTemplate("leaf-ring-solid");
    solid.classList.add("ring-solid");
    solid.hidden = true;
    var dashed = cloneTemplate("leaf-ring-dashed");
    dashed.classList.add("ring-dashed");
    dashed.hidden = true;
    var badge = document.createElement("span");
    badge.className = "match-badge";
    badge.setAttribute("aria-hidden", "true");
    badge.appendChild(cloneTemplate("icon-check"));
    button.append(shape, solid, dashed, badge);
    button.addEventListener("click", function () { flipCard(button); });
    return button;
  }

  function flipCard(button) {
    if (lock || button.classList.contains("is-matched")) return;
    if (button.classList.contains("is-up")) {
      if (openCards.length === 1 && openCards[0] === button) {
        showFace(button, false);
        openCards = [];
      }
      return;
    }
    showFace(button, true);
    flips += 1;
    updateCounts();
    openCards.push(button);
    if (openCards.length < 2) return;

    var first = openCards[0];
    var second = openCards[1];
    if (first.dataset.slug === second.dataset.slug) {
      first.classList.add("is-matched");
      second.classList.add("is-matched");
      showFace(first, true);
      showFace(second, true);
      var lesson = bySlug.get(first.dataset.slug);
      matchedPairs += 1;
      pin(lesson);
      speak(lesson.fact);
      openCards = [];
      updateCounts();
      if (matchedPairs === pairCount) {
        roundStatus.textContent = "You found every pair. Hoot's nest is full. Tap a fact to hear it again.";
        playAgain.hidden = false;
      } else {
        roundStatus.textContent = "A match. Hoot pinned that fact.";
      }
      return;
    }

    lock = true;
    roundStatus.textContent = "Not a pair yet. Those cards turn back over.";
    var thisRound = roundId;
    window.setTimeout(function () {
      if (thisRound !== roundId) return;
      showFace(first, false);
      showFace(second, false);
      openCards = [];
      lock = false;
    }, reducedMotion ? 0 : 900);
  }

  function columnCount() {
    var columns = window.getComputedStyle(grid).gridTemplateColumns.split(" ").filter(Boolean);
    return Math.max(columns.length, 1);
  }

  function deal() {
    roundId += 1;
    var size = selectedSize();
    var theme = selectedTheme();
    var pool = lessons.filter(function (lesson) { return !theme || lesson.category === theme; });
    pool = shuffle(pool);
    var wanted = size / 2;
    var chosen = pool.slice(0, Math.min(wanted, pool.length));
    pairCount = chosen.length;
    matchedPairs = 0;
    flips = 0;
    lock = false;
    openCards = [];
    playAgain.hidden = true;
    document.getElementById("game-setup").hidden = true;
    document.getElementById("play-layout").hidden = false;
    grid.dataset.board = String(selectedSize());
    updateCounts();
    grid.replaceChildren();

    if (!chosen.length) {
      roundNote.hidden = false;
      roundNote.textContent = "This theme has no facts yet.";
      roundStatus.textContent = "";
      boardSection.hidden = false;
      return;
    }
    if (chosen.length < wanted) {
      roundNote.hidden = false;
      roundNote.textContent = "This theme has " + chosen.length + (chosen.length === 1 ? " fact" : " facts") +
        ", so this round has " + (chosen.length * 2) + " cards.";
    } else {
      roundNote.hidden = true;
      roundNote.textContent = "";
    }
    roundStatus.textContent = "Flip two leaves.";

    var cards = [];
    chosen.forEach(function (lesson) {
      cards.push(makeCard(lesson, "picture"));
      cards.push(makeCard(lesson, trickyOn() ? "fact" : "picture"));
    });
    shuffle(cards).forEach(function (card) { grid.appendChild(card); });
    boardSection.hidden = false;
    var first = grid.querySelector(".leaf-card");
    if (first) first.focus({ preventScroll: true });
    boardSection.scrollIntoView({ block: "nearest", behavior: reducedMotion ? "auto" : "smooth" });
  }

  muteButton.addEventListener("click", function () {
    setMuted(!muted);
    storageSet(MUTE_KEY, muted ? "1" : "0");
  });
  document.getElementById("stop-speech").addEventListener("click", stopSpeaking);
  window.addEventListener("pagehide", stopSpeaking);
  window.addEventListener("beforeunload", stopSpeaking);
  document.getElementById("start-game").addEventListener("click", function () {
    saveSettings();
    deal();
  });
  form.addEventListener("keydown", function (event) {
    if (event.key !== "Enter") return;
    event.preventDefault();
    saveSettings();
    deal();
  });
  playAgain.addEventListener("click", function () {
    stopSpeaking();
    saveSettings();
    deal();
  });
  document.getElementById("nest-toggle").addEventListener("click", function () {
    var open = document.getElementById("fact-nest-panel").classList.toggle("is-open");
    this.setAttribute("aria-expanded", open ? "true" : "false");
  });
  grid.addEventListener("keydown", function (event) {
    var cards = Array.prototype.slice.call(grid.querySelectorAll(".leaf-card"));
    var index = cards.indexOf(document.activeElement);
    if (index < 0) return;
    var columns = columnCount();
    var next = index;
    if (event.key === "ArrowLeft") next = index - 1;
    else if (event.key === "ArrowRight") next = index + 1;
    else if (event.key === "ArrowUp") next = index - columns;
    else if (event.key === "ArrowDown") next = index + columns;
    else return;
    if (next < 0 || next >= cards.length) return;
    event.preventDefault();
    cards[next].focus();
  });

  if (!canSpeak) speechNote.hidden = false;
  setMuted(storageGet(MUTE_KEY) === "1");
  restoreSettings();
  renderNest();
})();
