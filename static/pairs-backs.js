/* Back colours for Owl Pairs. A true pair never shares a colour. */
(function (root) {
  var COLORS = ["coral", "sunflower", "teal", "sky", "grape", "lime", "rose"];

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

  function assignBacks(cards, random) {
    var roll = random || Math.random;
    var groups = {};
    var order = [];
    cards.forEach(function (card) {
      if (!groups[card.slug]) {
        groups[card.slug] = [];
        order.push(card.slug);
      }
      groups[card.slug].push(card);
    });
    var palette = shuffle(COLORS, roll);
    var colors = [];
    order.forEach(function (slug, pairIndex) {
      var first = pairIndex % palette.length;
      var second = (pairIndex + 1 + (pairIndex % 3)) % palette.length;
      if (second === first) second = (second + 1) % palette.length;
      var choice = shuffle([palette[first], palette[second]], roll);
      groups[slug].forEach(function (card, index) {
        colors.push({ card: card, color: choice[index % choice.length] });
      });
    });
    var byCard = new Map();
    colors.forEach(function (item) { byCard.set(item.card, item.color); });
    return cards.map(function (card) { return byCard.get(card); });
  }

  var api = { COLORS: COLORS, assignBacks: assignBacks };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.HootBacks = api;
})(typeof window !== "undefined" ? window : global);
