(function () {
  "use strict";

  var data = JSON.parse(document.getElementById("pairs-data").textContent);
  var lessons = data.lessons || [];
  var bySlug = new Map();
  lessons.forEach(function (lesson) { bySlug.set(lesson.slug, lesson); });

  var MUTE_KEY = "hoot-pairs-muted";
  var NEST_KEY = "hoot-pairs-nest";
  var SETTINGS_KEY = "hoot-pairs-settings";
  var INTRO_KEY = "hoot-pairs-intro";

  var muteButton = document.getElementById("mute-toggle");
  var caption = document.getElementById("fact-caption");
  var speechNote = document.getElementById("speech-note");
  var intro = document.getElementById("how-to-play");
  var introCaption = document.getElementById("intro-caption");
  var introNote = document.getElementById("intro-speech-note");
  var form = document.getElementById("game-setup");
  var boardSection = document.getElementById("board-section");
  var grid = document.getElementById("leaf-grid");
  var flipCount = document.getElementById("flip-count");
  var roundCount = document.getElementById("round-count");
  var roundNote = document.getElementById("round-note");
  var roundStatus = document.getElementById("round-status");
  var nextRound = document.getElementById("next-round");
  var nestList = document.getElementById("fact-nest");

  var muted = false;
  var flips = 0;
  var lock = false;
  var openCards = [];
  var matchedPairs = 0;
  var pairCount = 0;
  var roundId = 0;
  var roundNumber = 0;
  var lessonDeck = [];
  var lastSlug = "";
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
      introNote.hidden = false;
    }
  }

  function speakIntro() {
    var text = introCaption.textContent.trim();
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
      introNote.hidden = false;
    }
  }

  function showIntro() {
    stopSpeaking();
    form.hidden = true;
    document.getElementById("play-layout").hidden = true;
    intro.hidden = false;
    speakIntro();
  }

  function leaveIntro() {
    stopSpeaking();
    storageSet(INTRO_KEY, "1");
    intro.hidden = true;
    if (window.HootRounds.leavingIntro(roundNumber) === "resume") {
      form.hidden = true;
      document.getElementById("play-layout").hidden = false;
      return;
    }
    beginSeries();
  }

  function selectedSize() {
    var chosen = form.querySelector('input[name="size"]:checked');
    return window.HootRounds.rememberedSize(chosen ? chosen.value : 2);
  }

  function saveSettings() {
    storageSet(SETTINGS_KEY, JSON.stringify({
      size: String(selectedSize())
    }));
  }
  function restoreSettings() {
    var raw = storageGet(SETTINGS_KEY);
    if (!raw) return;
    var saved;
    try { saved = JSON.parse(raw); } catch (err) { return; }
    if (!saved || typeof saved !== "object") return;
    var size = String(window.HootRounds.rememberedSize(saved.size));
    Array.prototype.forEach.call(form.querySelectorAll('input[name="size"]'), function (input) {
      input.checked = input.value === size;
    });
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
    var roundLabel = roundNumber || 1;
    var pairsLabel = roundNumber ? pairCount : selectedSize() / 2;
    var matchedLabel = roundNumber ? matchedPairs : 0;
    roundCount.textContent = String(roundLabel);
    document.getElementById("pair-count").textContent = matchedLabel + " of " + pairsLabel;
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
    if (!button.classList.contains("is-up")) return "Face-down card";
    if (button.classList.contains("is-matched")) return "Matched. " + lesson.title;
    return "Picture card. " + lesson.title;
  }

  function showFace(button, up) {
    var lesson = bySlug.get(button.dataset.slug);
    var face = button.querySelector(".card-front");
    if (up) {
      button.classList.add("is-up");
      button.setAttribute("aria-pressed", "true");
      face.removeAttribute("aria-hidden");
    } else if (!button.classList.contains("is-matched")) {
      button.classList.remove("is-up");
      button.setAttribute("aria-pressed", "false");
      face.setAttribute("aria-hidden", "true");
    }
    button.setAttribute("aria-label", labelFor(button, lesson));
  }

  function makeCard(lesson) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "leaf-card";
    button.dataset.slug = lesson.slug;
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-label", "Face-down card");

    var back = cloneTemplate("card-back");
    back.setAttribute("aria-hidden", "true");
    var face = document.createElement("span");
    face.className = "card-front";
    face.setAttribute("aria-hidden", "true");
    var art = document.createElement("span");
    art.className = "art";
    var img = document.createElement("img");
    img.alt = lesson.image_alt;
    img.src = lesson.thumbnail_url;
    img.addEventListener("error", function () {
      if (img.getAttribute("src") !== data.fallback_image) img.src = data.fallback_image;
    });
    art.appendChild(img);
    face.appendChild(art);
    var badge = document.createElement("span");
    badge.className = "match-badge";
    badge.setAttribute("aria-hidden", "true");
    badge.appendChild(cloneTemplate("icon-check"));
    button.append(back, face, badge);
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
      roundStatus.textContent = "A match. Hoot pinned that fact.";
      if (matchedPairs === pairCount) nextRound.hidden = false;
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
    roundNumber += 1;
    var size = selectedSize();
    var draw = window.HootRounds.drawLessons(lessonDeck, lessons, size / 2, Math.random, lastSlug);
    lessonDeck = draw.deck;
    var chosen = draw.lessons;
    if (chosen.length) lastSlug = chosen[chosen.length - 1].slug;
    pairCount = chosen.length;
    matchedPairs = 0;
    flips = 0;
    lock = false;
    openCards = [];
    nextRound.hidden = true;
    form.hidden = true;
    intro.hidden = true;
    document.getElementById("play-layout").hidden = false;
    grid.dataset.board = String(size);
    updateCounts();
    grid.replaceChildren();

    if (!chosen.length) {
      roundNote.hidden = false;
      roundNote.textContent = "Hoot has no cards for this round yet.";
      roundStatus.textContent = "";
      boardSection.hidden = false;
      return;
    }
    roundNote.hidden = true;
    roundNote.textContent = "";
    roundStatus.textContent = "Flip two cards.";

    var cards = [];
    chosen.forEach(function (lesson) {
      cards.push(makeCard(lesson));
      cards.push(makeCard(lesson));
    });
    var colors = window.HootBacks.assignBacks(cards.map(function (card) {
      return { slug: card.dataset.slug, card: card };
    }));
    for (var i = cards.length - 1; i > 0; i -= 1) {
      var j = Math.floor(Math.random() * (i + 1));
      var hold = cards[i];
      cards[i] = cards[j];
      cards[j] = hold;
      var colorHold = colors[i];
      colors[i] = colors[j];
      colors[j] = colorHold;
    }
    cards.forEach(function (card, index) {
      card.querySelector(".card-back").classList.add("back-" + colors[index]);
      grid.appendChild(card);
    });
    boardSection.hidden = false;
    var first = grid.querySelector(".leaf-card");
    if (first) first.focus({ preventScroll: true });
  }

  function beginSeries() {
    lessonDeck = [];
    lastSlug = "";
    roundNumber = 0;
    saveSettings();
    deal();
  }

  muteButton.addEventListener("click", function () {
    setMuted(!muted);
    storageSet(MUTE_KEY, muted ? "1" : "0");
  });
  document.getElementById("stop-speech").addEventListener("click", stopSpeaking);
  window.addEventListener("pagehide", stopSpeaking);
  window.addEventListener("beforeunload", stopSpeaking);
  document.getElementById("start-game").addEventListener("click", function () {
    beginSeries();
  });
  form.addEventListener("keydown", function (event) {
    if (event.key !== "Enter") return;
    event.preventDefault();
    beginSeries();
  });
  nextRound.addEventListener("click", function () {
    stopSpeaking();
    deal();
  });
  document.getElementById("show-setup").addEventListener("click", function () {
    stopSpeaking();
    intro.hidden = true;
    form.hidden = false;
    document.getElementById("play-layout").hidden = true;
  });
  document.getElementById("intro-start").addEventListener("click", leaveIntro);
  document.getElementById("intro-skip").addEventListener("click", leaveIntro);
  document.getElementById("intro-replay").addEventListener("click", speakIntro);
  document.getElementById("show-intro").addEventListener("click", showIntro);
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

  if (!canSpeak) {
    speechNote.hidden = false;
    introNote.hidden = false;
  }
  setMuted(storageGet(MUTE_KEY) === "1");
  restoreSettings();
  renderNest();
  if (storageGet(INTRO_KEY) === "1") {
    intro.hidden = true;
    beginSeries();
  } else {
    showIntro();
  }
})();
