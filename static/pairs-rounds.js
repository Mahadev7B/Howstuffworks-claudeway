/* Round order for Owl Pairs. Short rounds only: 2 cards, or 4 when chosen. */
(function (root) {
  function shuffle(list, random) {
    var copy = list.slice();
    var i, j, hold;
    for (i = copy.length - 1; i > 0; i -= 1) {
      j = Math.floor(random() * (i + 1));
      hold = copy[i];
      copy[i] = copy[j];
      copy[j] = hold;
    }
    return copy;
  }

  function rememberedSize(value) {
    return String(value) === "4" ? 4 : 2;
  }

  function leavingIntro(roundNumber) {
    return roundNumber > 0 ? "resume" : "begin";
  }

  function drawLessons(deck, pool, count, random, avoidSlug) {
    var roll = random || Math.random;
    var queue = deck.slice();
    var picked = [];
    var guard = 0;
    var limit = (Math.max(pool.length, 1) * (count + 2)) + 4;
    while (picked.length < count && guard < limit) {
      guard += 1;
      if (!queue.length) {
        if (!pool.length) break;
        queue = shuffle(pool, roll);
        if (
          avoidSlug &&
          !picked.length &&
          queue.length > 1 &&
          queue[queue.length - 1].slug === avoidSlug
        ) {
          queue.unshift(queue.pop());
        }
      }
      var next = queue[queue.length - 1];
      var already = picked.some(function (have) { return have.slug === next.slug; });
      if (already) {
        queue.unshift(queue.pop());
        var allTaken = queue.every(function (lesson) {
          return picked.some(function (have) { return have.slug === lesson.slug; });
        });
        if (allTaken) break;
        continue;
      }
      queue.pop();
      picked.push(next);
    }
    return { lessons: picked, deck: queue };
  }

  var api = { rememberedSize: rememberedSize, drawLessons: drawLessons, leavingIntro: leavingIntro };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.HootRounds = api;
})(typeof window !== "undefined" ? window : global);
