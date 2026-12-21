/* Owl Builders scenes for levels 1–4. Procedural only. No remote assets. */
(function (global) {
  "use strict";

  var FROST_VERT = [
    "varying vec3 vNormalView;",
    "void main() {",
    "  vec4 mv = modelViewMatrix * vec4(position, 1.0);",
    "  vNormalView = normalize(normalMatrix * normal);",
    "  gl_Position = projectionMatrix * mv;",
    "}"
  ].join("\n");

  var FROST_FRAG = [
    "precision highp float;",
    "varying vec3 vNormalView;",
    "uniform vec3 uColor;",
    "uniform vec3 uEdge;",
    "uniform float uOpacity;",
    "void main() {",
    "  float fres = pow(1.0 - abs(dot(normalize(vNormalView), vec3(0.0, 0.0, 1.0))), 2.35);",
    "  vec3 col = mix(uColor, uEdge, fres * 0.7);",
    "  float alpha = mix(uOpacity, min(0.82, uOpacity + 0.28), fres);",
    "  gl_FragColor = vec4(col, alpha);",
    "}"
  ].join("\n");

  var LEVEL1_FROST_VERT = [
    "varying vec3 vNormalView;",
    "varying vec3 vWorldPos;",
    "void main() {",
    "  vec4 world = modelMatrix * vec4(position, 1.0);",
    "  vWorldPos = world.xyz;",
    "  vNormalView = normalize(normalMatrix * normal);",
    "  gl_Position = projectionMatrix * viewMatrix * world;",
    "}"
  ].join("\n");

  var LEVEL1_FROST_FRAG = [
    "precision highp float;",
    "varying vec3 vNormalView;",
    "varying vec3 vWorldPos;",
    "uniform vec3 uColor;",
    "uniform vec3 uEdge;",
    "uniform float uOpacity;",
    "uniform float uRoof;",
    "uniform float uWarm;",
    "void main() {",
    "  vec3 n = normalize(vNormalView);",
    "  float fres = pow(1.0 - abs(dot(n, vec3(0.0, 0.0, 1.0))), 1.35);",
    "  float rim = smoothstep(0.05, 0.88, fres);",
    "  float spec = pow(max(dot(n, normalize(vec3(-0.28, 0.78, 0.55))), 0.0), 22.0);",
    "  float sheen = pow(max(dot(n, normalize(vec3(0.42, 0.28, 0.86))), 0.0), 5.0);",
    "  float gloss = pow(max(dot(n, normalize(vec3(-0.55, 0.22, 0.8))), 0.0), 10.0);",
    "  vec3 col = mix(uColor, uEdge, rim * 0.9);",
    "  col += vec3(0.86, 0.96, 1.0) * spec * 0.62;",
    "  col += vec3(0.42, 0.7, 0.86) * sheen * 0.28;",
    "  col += vec3(0.7, 0.88, 0.96) * gloss * 0.16;",
    "  if (uRoof > 0.5) {",
    "    vec3 roofBody = mix(vec3(0.18, 0.4, 0.54), vec3(0.34, 0.58, 0.7), clamp(n.y * 0.35 + 0.45, 0.0, 1.0));",
    "    col = mix(vec3(0.22, 0.46, 0.6), vec3(0.4, 0.66, 0.78), rim * 0.45);",
    "    col += vec3(0.65, 0.84, 0.94) * spec * 0.22;",
    "  }",
    "  if (uRoof > 1.5) {",
    "    col = mix(vec3(0.02, 0.07, 0.13), vec3(0.1, 0.28, 0.4), rim * 0.35);",
    "    col += vec3(0.4, 0.7, 0.82) * spec * 0.12;",
    "  }",
    "  col = mix(col, vec3(1.0, 0.7, 0.38), uWarm * rim * 0.35);",
    "  float alpha = mix(uOpacity, min(0.86, uOpacity + 0.38), rim);",
    "  gl_FragColor = vec4(col, alpha);",
    "}"
  ].join("\n");

  var LEVEL1_DOOR_VERT = [
    "varying vec2 vUv;",
    "varying vec3 vNormalView;",
    "void main() {",
    "  vUv = uv;",
    "  vNormalView = normalize(normalMatrix * normal);",
    "  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);",
    "}"
  ].join("\n");

  var LEVEL1_DOOR_FRAG = [
    "precision highp float;",
    "varying vec2 vUv;",
    "varying vec3 vNormalView;",
    "void main() {",
    "  vec3 n = normalize(vNormalView);",
    "  float fres = pow(1.0 - abs(dot(n, vec3(0.0, 0.0, 1.0))), 1.55);",
    "  float spec = pow(max(dot(n, normalize(vec3(-0.3, 0.7, 0.62))), 0.0), 20.0);",
    "  float edge = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));",
    "  float rim = 1.0 - smoothstep(0.0, 0.08, edge);",
    "  vec3 glass = mix(vec3(0.48, 0.74, 0.86), vec3(0.78, 0.92, 0.98), fres * 0.7);",
    "  glass += vec3(0.92, 0.98, 1.0) * spec * 0.4;",
    "  float alpha = mix(0.16, 0.4, max(rim * 0.8, fres * 0.4));",
    "  gl_FragColor = vec4(glass, alpha);",
    "}"
  ].join("\n");

  var LEVEL1_BASE_FRAG = [
    "precision highp float;",
    "varying vec3 vNormalView;",
    "varying vec3 vWorldPos;",
    "uniform vec3 uNavy;",
    "uniform vec3 uIce;",
    "uniform float uOpacity;",
    "void main() {",
    "  vec3 n = normalize(vNormalView);",
    "  float fres = pow(1.0 - abs(dot(n, vec3(0.0, 0.0, 1.0))), 1.25);",
    "  float rim = smoothstep(0.04, 0.82, fres);",
    "  float top = smoothstep(0.2, 0.95, n.y);",
    "  float depth = clamp((vWorldPos.y) * 0.18, 0.0, 1.0);",
    "  vec3 body = mix(uNavy, uIce, 0.06 + top * 0.16 + depth * 0.06);",
    "  vec3 col = mix(body, uIce, rim * 0.78);",
    "  float spec = pow(max(dot(n, normalize(vec3(-0.25, 0.8, 0.5))), 0.0), 18.0);",
    "  col += vec3(0.72, 0.9, 0.98) * spec * 0.22;",
    "  float alpha = mix(uOpacity, min(0.78, uOpacity + 0.34), rim);",
    "  gl_FragColor = vec4(col, alpha);",
    "}"
  ].join("\n");

  var LEVEL1_ROOF_FRAG = [
    "precision highp float;",
    "varying vec3 vNormalView;",
    "varying vec3 vWorldPos;",
    "uniform vec3 uDeep;",
    "uniform vec3 uIce;",
    "uniform float uOpacity;",
    "void main() {",
    "  vec3 n = normalize(vNormalView);",
    "  float fres = pow(1.0 - abs(dot(n, vec3(0.0, 0.0, 1.0))), 1.3);",
    "  float rim = smoothstep(0.06, 0.86, fres);",
    "  float top = smoothstep(0.25, 0.92, n.y);",
    "  float grad = clamp((vWorldPos.z - 1.5) / 18.0, 0.0, 1.0);",
    "  vec3 body = mix(uDeep, uIce, 0.18 + top * 0.28 + (1.0 - grad) * 0.12);",
    "  vec3 col = mix(body, vec3(0.62, 0.84, 0.92), rim * 0.42);",
    "  float spec = pow(max(dot(n, normalize(vec3(-0.28, 0.78, 0.55))), 0.0), 22.0);",
    "  col += vec3(0.7, 0.88, 0.96) * spec * 0.2;",
    "  float alpha = mix(uOpacity, min(0.88, uOpacity + 0.2), rim);",
    "  gl_FragColor = vec4(col, alpha);",
    "}"
  ].join("\n");

  var WATER_VERT = [
    "varying vec2 vUv;",
    "void main() {",
    "  vUv = uv;",
    "  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);",
    "}"
  ].join("\n");

  var WATER_FRAG = [
    "precision highp float;",
    "varying vec2 vUv;",
    "uniform float uTime;",
    "void main() {",
    "  float a = sin(vUv.x * 22.0 + uTime * 1.3) * 0.5 + 0.5;",
    "  float b = sin(vUv.y * 14.0 - uTime * 0.9) * 0.5 + 0.5;",
    "  float wave = a * b;",
    "  vec3 deep = vec3(0.02, 0.38, 0.55);",
    "  vec3 glow = vec3(0.55, 0.98, 1.0);",
    "  vec3 col = mix(deep, glow, 0.22 + wave * 0.7);",
    "  gl_FragColor = vec4(col, 0.86);",
    "}"
  ].join("\n");

  var cache = {};

  function seedRand(seed) {
    var s = seed || 1;
    return function () {
      s = (s * 16807) % 2147483647;
      return (s & 2147483647) / 2147483647;
    };
  }

  function paintBrick(ctx, w, h) {
    ctx.fillStyle = "#6e625a";
    ctx.fillRect(0, 0, w, h);
    var rows = 16;
    var cols = 8;
    var bh = h / rows;
    var bw = w / cols;
    var gap = Math.max(2, w / 128);
    var row, col, rnd = seedRand(11);
    for (row = 0; row < rows; row += 1) {
      var offset = (row % 2) ? bw / 2 : 0;
      for (col = -1; col < cols + 1; col += 1) {
        var r = 132 + Math.floor(rnd() * 58);
        var g = 58 + Math.floor(rnd() * 32);
        var b = 40 + Math.floor(rnd() * 18);
        ctx.fillStyle = "rgb(" + r + "," + g + "," + b + ")";
        ctx.fillRect(col * bw + offset + gap, row * bh + gap, bw - gap * 2, bh - gap * 2);
      }
    }
  }

  function paintSiding(ctx, w, h) {
    ctx.fillStyle = "#f3f0ea";
    ctx.fillRect(0, 0, w, h);
    var band = h / 16;
    var i;
    for (i = 0; i < 16; i += 1) {
      ctx.fillStyle = i % 2 ? "#ebe6de" : "#f7f4ef";
      ctx.fillRect(0, i * band, w, band - 2);
      ctx.fillStyle = "rgba(70, 62, 54, 0.62)";
      ctx.fillRect(0, i * band + band - 4, w, 4);
      ctx.fillStyle = "rgba(255, 255, 255, 0.7)";
      ctx.fillRect(0, i * band, w, 2);
    }
  }

  function paintStone(ctx, w, h) {
    var rnd = seedRand(23);
    ctx.fillStyle = "#b7aea2";
    ctx.fillRect(0, 0, w, h);
    var y = 0;
    var row = 0;
    while (y < h) {
      var bh = h / 10;
      var x = (row % 2) ? -w / 16 : 0;
      while (x < w) {
        var bw = w / 7 + (rnd() - 0.5) * (w / 28);
        var tone = 148 + Math.floor(rnd() * 62);
        ctx.fillStyle = "rgb(" + tone + "," + (tone - 12) + "," + (tone - 26) + ")";
        ctx.fillRect(x + 2, y + 2, bw - 4, bh - 4);
        x += bw;
      }
      y += bh;
      row += 1;
    }
  }

  function paintWood(ctx, w, h) {
    var rnd = seedRand(41);
    ctx.fillStyle = "#8d5a32";
    ctx.fillRect(0, 0, w, h);
    var i;
    for (i = 0; i < 48; i += 1) {
      ctx.strokeStyle = "rgba(62, 34, 16, " + (0.18 + rnd() * 0.32) + ")";
      ctx.lineWidth = 1 + rnd() * 2.4;
      ctx.beginPath();
      var y = (i / 48) * h;
      ctx.moveTo(0, y);
      ctx.bezierCurveTo(w * 0.3, y + 5, w * 0.65, y - 4, w, y + 1);
      ctx.stroke();
    }
  }

  function paintHeight(name, ctx, w, h) {
    ctx.fillStyle = "#808080";
    ctx.fillRect(0, 0, w, h);
    if (name === "brick") {
      ctx.fillStyle = "#3a3a3a";
      ctx.fillRect(0, 0, w, h);
      paintBrick(ctx, w, h);
      // Mortar stays darker in the height field by redrawing gaps from the albedo pass.
      var rows = 16;
      var cols = 8;
      var bh = h / rows;
      var bw = w / cols;
      var gap = Math.max(2, w / 128);
      var row, col;
      ctx.fillStyle = "#2c2c2c";
      ctx.fillRect(0, 0, w, h);
      for (row = 0; row < rows; row += 1) {
        var offset = (row % 2) ? bw / 2 : 0;
        for (col = -1; col < cols + 1; col += 1) {
          ctx.fillStyle = "#d0d0d0";
          ctx.fillRect(col * bw + offset + gap, row * bh + gap, bw - gap * 2, bh - gap * 2);
        }
      }
    } else if (name === "siding") {
      var band = h / 16;
      var i;
      for (i = 0; i < 16; i += 1) {
        ctx.fillStyle = "#c8c8c8";
        ctx.fillRect(0, i * band, w, band - 3);
        ctx.fillStyle = "#4a4a4a";
        ctx.fillRect(0, i * band + band - 3, w, 3);
      }
    } else if (name === "stone") {
      paintStone(ctx, w, h);
    } else if (name === "wood") {
      paintWood(ctx, w, h);
    }
  }

  function paintGrass(ctx, w, h) {
    var rnd = seedRand(7);
    ctx.fillStyle = "#1a4a30";
    ctx.fillRect(0, 0, w, h);
    var i;
    for (i = 0; i < 1400; i += 1) {
      var g = 50 + Math.floor(rnd() * 70);
      ctx.fillStyle = "rgb(" + Math.floor(g * 0.35) + "," + g + "," + Math.floor(g * 0.5) + ")";
      ctx.fillRect(rnd() * w, rnd() * h, 2 + rnd() * 3, 2);
    }
  }

  var PAINT = {
    brick: paintBrick,
    siding: paintSiding,
    stone: paintStone,
    wood: paintWood,
    grass: paintGrass
  };

  function canvasBoard(painter, size) {
    var board = document.createElement("canvas");
    board.width = size || 512;
    board.height = size || 512;
    painter(board.getContext("2d"), board.width, board.height);
    return board;
  }

  function wrapTex(board, srgb) {
    var tex = new THREE.CanvasTexture(board);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    if (srgb) tex.colorSpace = THREE.SRGBColorSpace || tex.colorSpace;
    if (tex.anisotropy !== undefined) tex.anisotropy = 4;
    return tex;
  }

  function normalFromHeight(board) {
    var w = board.width;
    var h = board.height;
    var src = board.getContext("2d").getImageData(0, 0, w, h).data;
    var out = document.createElement("canvas");
    out.width = w;
    out.height = h;
    var ctx = out.getContext("2d");
    var img = ctx.createImageData(w, h);
    function sample(x, y) {
      x = (x + w) % w;
      y = (y + h) % h;
      return src[(y * w + x) * 4] / 255;
    }
    var x, y;
    for (y = 0; y < h; y += 1) {
      for (x = 0; x < w; x += 1) {
        var dx = sample(x + 1, y) - sample(x - 1, y);
        var dy = sample(x, y + 1) - sample(x, y - 1);
        var nx = -dx * 2.4;
        var ny = -dy * 2.4;
        var nz = 1;
        var len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        var i = (y * w + x) * 4;
        img.data[i] = Math.round((nx / len * 0.5 + 0.5) * 255);
        img.data[i + 1] = Math.round((ny / len * 0.5 + 0.5) * 255);
        img.data[i + 2] = Math.round((nz / len * 0.5 + 0.5) * 255);
        img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    return wrapTex(out, false);
  }

  function textureSet(name) {
    if (cache["set-" + name]) return cache["set-" + name];
    var albedo = canvasBoard(PAINT[name], 512);
    var height = canvasBoard(function (ctx, w, h) { paintHeight(name, ctx, w, h); }, 512);
    var rough = canvasBoard(function (ctx, w, h) {
      paintHeight(name, ctx, w, h);
      var img = ctx.getImageData(0, 0, w, h);
      var i;
      for (i = 0; i < img.data.length; i += 4) {
        var v = 255 - img.data[i];
        img.data[i] = img.data[i + 1] = img.data[i + 2] = Math.max(70, v);
      }
      ctx.putImageData(img, 0, 0);
    }, 512);
    var set = {
      map: wrapTex(albedo, true),
      normalMap: normalFromHeight(height),
      roughnessMap: wrapTex(rough, false)
    };
    cache["set-" + name] = set;
    cache["tex-" + name] = set.map;
    return set;
  }

  function texture(name) {
    return textureSet(name).map;
  }

  function keep(material) {
    material.userData.keep = true;
    return material;
  }

  function frost(color, edge, opacity) {
    var key = "frost-" + color + "-" + edge + "-" + opacity;
    if (cache[key]) return cache[key];
    var mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uColor: { value: new THREE.Color(color) },
        uEdge: { value: new THREE.Color(edge) },
        uOpacity: { value: opacity }
      },
      vertexShader: FROST_VERT,
      fragmentShader: FROST_FRAG
    });
    return keep(mat);
  }

  function basic(color, opacity) {
    var key = "basic-" + color + "-" + (opacity == null ? 1 : opacity);
    if (cache[key]) return cache[key];
    var mat = new THREE.MeshBasicMaterial({
      color: color,
      transparent: opacity != null && opacity < 1,
      opacity: opacity == null ? 1 : opacity,
      depthWrite: opacity == null || opacity >= 1
    });
    return keep(mat);
  }

  function lambert(color, emissive, intensity) {
    var key = "std-" + color + "-" + (emissive || 0) + "-" + (intensity || 0);
    if (cache[key]) return cache[key];
    var mat = new THREE.MeshStandardMaterial({
      color: color,
      roughness: 0.72,
      metalness: 0.04,
      emissive: emissive || 0x000000,
      emissiveIntensity: intensity || 0
    });
    mat.userData.keep = true;
    return mat;
  }

  function mapped(name, tint) {
    var key = "map-" + name + "-" + (tint || 0);
    if (cache[key]) return cache[key];
    var set = textureSet(name);
    var mat = new THREE.MeshStandardMaterial({
      map: set.map,
      normalMap: set.normalMap,
      roughnessMap: set.roughnessMap,
      color: tint || 0xffffff,
      roughness: 1,
      metalness: name === "wood" ? 0.04 : 0.02,
      normalScale: new THREE.Vector2(name === "siding" ? 1.15 : 1.7, name === "siding" ? 1.15 : 1.7)
    });
    mat.userData.keep = true;
    return mat;
  }

  function lineMat(color, opacity) {
    var key = "line-" + color + "-" + opacity;
    if (cache[key]) return cache[key];
    var mat = new THREE.LineBasicMaterial({
      color: color,
      transparent: true,
      opacity: opacity
    });
    mat.toneMapped = false;
    return keep(mat);
  }

  function panelMaterial(style, slot) {
    var look = style || "mixed";
    if (slot === "base") return mapped("stone");
    if (slot === "soffit") return mapped("wood");
    if (slot === "roof") return lambert(0xf3f0e8, 0x000000, 0);
    if (slot === "trim") return lambert(0x1a1c1f, 0x000000, 0);
    if (slot === "pier") {
      if (look === "siding") return mapped("siding");
      if (look === "stone") return mapped("stone");
      return mapped("brick");
    }
    if (look === "brick") return mapped("brick");
    if (look === "stone") return mapped("stone");
    if (look === "siding") return mapped("siding");
    return mapped("siding");
  }

  function tileUVs(geo) {
    geo.computeVertexNormals();
    var pos = geo.attributes.position;
    var uv = geo.attributes.uv;
    var n = geo.attributes.normal;
    if (!uv || !n) return;
    var i;
    for (i = 0; i < pos.count; i += 1) {
      var nx = Math.abs(n.getX(i));
      var ny = Math.abs(n.getY(i));
      var nz = Math.abs(n.getZ(i));
      var u;
      var v;
      if (nx >= ny && nx >= nz) {
        u = pos.getZ(i);
        v = pos.getY(i);
      } else if (ny >= nz) {
        u = pos.getX(i);
        v = pos.getZ(i);
      } else {
        u = pos.getX(i);
        v = pos.getY(i);
      }
      uv.setXY(i, u / 2.4, v / 1.35);
    }
    uv.needsUpdate = true;
  }

  function addBox(parent, w, h, d, x, y, z, material, slot) {
    var geo = new THREE.BoxGeometry(Math.max(0.02, w), Math.max(0.02, h), Math.max(0.02, d));
    if (material && material.map) tileUVs(geo);
    var mesh = new THREE.Mesh(geo, material);
    mesh.position.set(x, y, z);
    if (slot) mesh.userData.slot = slot;
    parent.add(mesh);
    return mesh;
  }

  function addEdges(parent, mesh, color, opacity) {
    var lines = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry), lineMat(color, opacity));
    lines.position.copy(mesh.position);
    lines.rotation.copy(mesh.rotation);
    lines.scale.copy(mesh.scale).multiplyScalar(1.012);
    parent.add(lines);
  }

  function glowPost(parent, x, y, z, h, clad) {
    var mat = clad ? panelMaterial("mixed", "trim") : basic(0xf4fbff, 1);
    addBox(parent, 0.14, h, 0.14, x, y, z, mat, clad ? "trim" : null);
  }

  function mullions(parent, length, height, baseY, thick, doorW, clad) {
    var mat = clad ? panelMaterial("mixed", "trim") : basic(0xe7f8ff, 0.95);
    var step = clad ? 3.4 : 2.8;
    var x;
    for (x = -length / 2 + step; x < length / 2 - 0.2; x += step) {
      if (doorW && Math.abs(x) < doorW / 2 - 0.05) continue;
      addBox(parent, 0.07, height * 0.88, thick + 0.05, x, baseY + height * 0.44, 0, mat, clad ? "trim" : null);
    }
    addBox(parent, length, 0.07, thick + 0.06, 0, baseY + height * 0.62, 0, mat, clad ? "trim" : null);
  }

  function glassPane(parent, w, h, t, x, y, z) {
    var mesh = addBox(parent, w, h, t, x, y, z, frost(0xb9e7ff, 0xf7fdff, 0.26));
    addEdges(parent, mesh, 0xf3fbff, 0.9);
    var halo = addBox(parent, Math.max(0.05, w - 0.18), Math.max(0.05, h - 0.18), 0.02, x, y, z, basic(0x8ae7ff, 0.14));
    halo.material = basic(0x8ae7ff, 0.14);
    return mesh;
  }

  function doorUnit(parent, w, h, t, clad) {
    var frame = clad ? panelMaterial("mixed", "trim") : basic(0xf7fdff, 1);
    addBox(parent, 0.12, h, t + 0.12, -w / 2, h / 2, 0, frame, clad ? "trim" : null);
    addBox(parent, 0.12, h, t + 0.12, w / 2, h / 2, 0, frame, clad ? "trim" : null);
    addBox(parent, w, 0.12, t + 0.12, 0, h, 0, frame, clad ? "trim" : null);
    var pane = addBox(parent, w - 0.28, h - 0.28, 0.06, 0, h / 2 - 0.02, 0.04, frost(0xd7f4ff, 0xffffff, clad ? 0.22 : 0.28));
    addEdges(parent, pane, clad ? 0xd7dde3 : 0xf7fdff, 0.85);
    addBox(parent, 0.06, 0.7, 0.1, w * 0.28, h * 0.48, 0.12, clad ? lambert(0xc6a15a, 0x6a4a16, 0.4) : basic(0xfff6d2, 1));
  }

  function wall(parent, o) {
    var g = new THREE.Group();
    g.position.set(o.x, o.base || 0, o.z);
    g.rotation.y = o.rot || 0;
    var L = o.length;
    var H = o.height;
    var T = o.thick || 0.14;
    var clad = !!o.clad;
    var style = o.style || "mixed";
    var doorW = o.door ? (o.doorW || 2.55) : 0;
    var doorH = o.door ? (o.doorH || 5.05) : 0;
    if (!clad) {
      if (o.door) {
        var side = (L - doorW) / 2;
        glassPane(g, side - 0.08, H, T, -L / 2 + side / 2, H / 2, 0);
        glassPane(g, side - 0.08, H, T, L / 2 - side / 2, H / 2, 0);
        glassPane(g, doorW, H - doorH, T, 0, doorH + (H - doorH) / 2, 0);
        doorUnit(g, doorW, doorH, T, false);
      } else {
        glassPane(g, L, H, T, 0, H / 2, 0);
      }
      mullions(g, L, H, 0, T, doorW, false);
      glowPost(g, -L / 2, H / 2, 0, H, false);
      glowPost(g, L / 2, H / 2, 0, H, false);
    } else {
      var baseH = Math.min(1.2, H * 0.18);
      if (o.door) {
        var sideW = (L - doorW) / 2;
        addBox(g, sideW, baseH, T + 0.08, -L / 2 + sideW / 2, baseH / 2, 0, panelMaterial(style, "base"), "base");
        addBox(g, sideW, baseH, T + 0.08, L / 2 - sideW / 2, baseH / 2, 0, panelMaterial(style, "base"), "base");
      } else {
        addBox(g, L, baseH, T + 0.1, 0, baseH / 2, 0, panelMaterial(style, "base"), "base");
      }
      var top = H - baseH;
      var bays = Math.max(1, Math.round(L / 3.2));
      var bayW = L / bays;
      var frame = lambert(0x1a1c1f, 0x000000, 0);
      var i;
      for (i = 0; i < bays; i += 1) {
        var cx = -L / 2 + bayW * (i + 0.5);
        if (o.door && Math.abs(cx) < doorW / 2 + bayW * 0.15) continue;
        var pier = i % 3 === 0;
        if (pier) {
          addBox(g, bayW * 0.72, top, T + 0.06, cx, baseH + top / 2, 0, panelMaterial(style, "pier"), "pier");
        } else {
          var winH = top * 0.92;
          var winW = bayW * 0.86;
          var wy = baseH + top * 0.5;
          addBox(g, 0.08, winH, T + 0.14, cx - winW / 2, wy, 0.02, frame, "trim");
          addBox(g, 0.08, winH, T + 0.14, cx + winW / 2, wy, 0.02, frame, "trim");
          addBox(g, winW, 0.08, T + 0.14, cx, wy + winH / 2, 0.02, frame, "trim");
          addBox(g, winW, 0.08, T + 0.14, cx, wy - winH / 2, 0.02, frame, "trim");
          var win = addBox(g, winW - 0.12, winH - 0.12, 0.05, cx, wy, 0.04, frost(0xd7f4ff, 0xf7fdff, 0.26));
          addEdges(g, win, 0xb7f6ff, 0.85);
        }
      }
      if (o.door) doorUnit(g, doorW, doorH, T, true);
      mullions(g, L, H, baseH, T, doorW, true);
    }
    parent.add(g);
    return g;
  }

  function plinth(parent, w, d, y, clad, style) {
    var mat = clad ? panelMaterial(style, "base") : frost(0x9fdfff, 0xf4fbff, 0.42);
    var lower = addBox(parent, w + 3.4, 0.28, d + 3.2, 0, y, 0, mat, clad ? "base" : null);
    var upper = addBox(parent, w + 1.4, 0.32, d + 1.3, 0, y + 0.32, 0, mat, clad ? "base" : null);
    if (!clad) {
      addEdges(parent, lower, 0xf7fdff, 0.95);
      addEdges(parent, upper, 0xf7fdff, 0.95);
    }
  }

  function steps(parent, x, z, count, width, clad) {
    var i;
    var mat = clad ? lambert(0xc5c1b8, 0x000000, 0) : frost(0xc6ecff, 0xffffff, 0.48);
    for (i = 0; i < count; i += 1) {
      var depth = 1.15;
      var box = addBox(
        parent,
        width + i * 0.15,
        0.28,
        depth,
        x,
        0.16 + i * 0.22,
        z - i * 0.95,
        mat,
        null
      );
      if (!clad) addEdges(parent, box, 0xf7fdff, 0.9);
    }
  }

  function roof(parent, w, d, y, overhang, clad, style, cx, cz) {
    var g = new THREE.Group();
    g.position.set(cx || 0, 0, cz || 0);
    var rw = w + overhang * 2;
    var rd = d + overhang * 2;
    if (!clad) {
      var slab = addBox(g, rw, 0.42, rd, 0, y, 0, frost(0xd5f3ff, 0xffffff, 0.4));
      addEdges(g, slab, 0xf7fdff, 1);
      addBox(g, rw * 0.92, 0.06, rd * 0.92, 0, y - 0.2, 0, basic(0x9ae8ff, 0.16));
      parent.add(g);
      return;
    }
    addBox(g, rw, 0.34, rd, 0, y, 0, panelMaterial(style, "roof"), "roof");
    addBox(g, rw - 0.2, 0.12, rd - 0.2, 0, y - 0.22, 0, panelMaterial(style, "soffit"), "soffit");
    addBox(g, rw, 0.16, 0.16, 0, y - 0.02, rd / 2, panelMaterial(style, "trim"), "trim");
    addBox(g, rw, 0.16, 0.16, 0, y - 0.02, -rd / 2, panelMaterial(style, "trim"), "trim");
    addBox(g, 0.16, 0.16, rd, rw / 2, y - 0.02, 0, panelMaterial(style, "trim"), "trim");
    addBox(g, 0.16, 0.16, rd, -rw / 2, y - 0.02, 0, panelMaterial(style, "trim"), "trim");
    var lamp;
    for (lamp = -2; lamp <= 2; lamp += 1) {
      var lx = rw * 0.16 * lamp;
      addBox(g, 0.18, 0.04, 0.18, lx, y - 0.34, -rd * 0.36, basic(0xffe4b8, 1));
      var down = new THREE.PointLight(0xffc48a, 0.42, 5, 2);
      down.position.set(lx, y - 0.5, -rd * 0.36);
      g.add(down);
    }
    parent.add(g);
  }

  function balcony(parent, w, d, y, clad, cx, cz) {
    var g = new THREE.Group();
    g.position.set(cx || 0, 0, cz || 0);
    var slabMat = clad ? lambert(0xe7e2d8, 0x000000, 0) : frost(0xd4f2ff, 0xffffff, 0.38);
    var slab = addBox(g, w, 0.16, d, 0, y, 0, slabMat);
    if (!clad) addEdges(g, slab, 0xf7fdff, 0.9);
    var railH = 1.15;
    var railMat = frost(0xe7f7ff, 0xffffff, clad ? 0.2 : 0.32);
    var front = addBox(g, w, railH, 0.06, 0, y + 0.2 + railH / 2, -d / 2, railMat);
    addEdges(g, front, clad ? 0xd7fbff : 0xf7fdff, 0.9);
    var sideL = addBox(g, 0.06, railH, d, -w / 2, y + 0.2 + railH / 2, 0, railMat);
    var sideR = addBox(g, 0.06, railH, d, w / 2, y + 0.2 + railH / 2, 0, railMat);
    addEdges(g, sideL, clad ? 0xd7fbff : 0xf7fdff, 0.8);
    addEdges(g, sideR, clad ? 0xd7fbff : 0xf7fdff, 0.8);
    var cap = clad ? panelMaterial("mixed", "trim") : basic(0xf7fdff, 1);
    addBox(g, w, 0.06, 0.08, 0, y + 0.2 + railH, -d / 2, cap, clad ? "trim" : null);
    parent.add(g);
  }

  function contact(parent, w, d) {
    var mesh = new THREE.Mesh(
      new THREE.CircleGeometry(1, 28),
      basic(0x02060e, 0.38)
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.y = 0.02;
    mesh.scale.set(w, d, 1);
    parent.add(mesh);
  }

  function shrub(parent, x, z, s, clad) {
    var mat = clad ? lambert(0x2f6b3e, 0x12331c, 0.25) : frost(0xb7eadf, 0xf4fffb, 0.4);
    var a = new THREE.Mesh(new THREE.IcosahedronGeometry(0.62, 0), mat);
    a.position.set(x, 0.5 * s, z);
    a.scale.set(s, s * 0.8, s);
    parent.add(a);
    var b = new THREE.Mesh(new THREE.IcosahedronGeometry(0.42, 0), mat);
    b.position.set(x + 0.4 * s, 0.36 * s, z + 0.18 * s);
    b.scale.setScalar(s * 0.85);
    parent.add(b);
  }

  function tree(parent, x, z, h, warm) {
    addBox(parent, 0.32, h * 0.55, 0.32, x, h * 0.28, z, mapped("wood"), "soffit");
    var leaf = lambert(warm ? 0x3e7d49 : 0x2f6a40, warm ? 0x1a3a22 : 0x102818, 0.28);
    var top = new THREE.Mesh(new THREE.IcosahedronGeometry(0.7, 0), leaf);
    top.position.set(x, h * 0.72, z);
    top.scale.set(h * 0.42, h * 0.32, h * 0.42);
    parent.add(top);
    var side = new THREE.Mesh(new THREE.IcosahedronGeometry(0.5, 0), leaf);
    side.position.set(x + h * 0.12, h * 0.58, z + 0.1);
    side.scale.set(h * 0.28, h * 0.22, h * 0.28);
    parent.add(side);
    if (warm) {
      var light = new THREE.PointLight(0xffc48a, 0.7, 7, 2);
      light.position.set(x, 0.45, z + 0.4);
      parent.add(light);
    }
  }

  function interiorMat(color) {
    var key = "int-" + color;
    if (cache[key]) return cache[key];
    var mat = new THREE.MeshBasicMaterial({ color: color });
    mat.toneMapped = false;
    mat.userData.keep = true;
    cache[key] = mat;
    return mat;
  }

  function sofa(parent, x, y, z, rot, color) {
    var g = new THREE.Group();
    g.position.set(x, y, z);
    g.rotation.y = rot || 0;
    var mat = interiorMat(color);
    addBox(g, 4.2, 0.7, 1.45, 0, 0.5, 0, mat);
    addBox(g, 4.2, 1.05, 0.38, 0, 1.05, 0.52, mat);
    addBox(g, 0.28, 0.7, 1.15, -1.55, 0.7, 0, mat);
    addBox(g, 0.28, 0.7, 1.15, 1.55, 0.7, 0, mat);
    parent.add(g);
  }

  function island(parent, x, y, z) {
    addBox(parent, 2.4, 0.85, 1.05, x, y + 0.5, z, lambert(0xd9d3c8, 0x8a6a42, 0.25));
    addBox(parent, 2.1, 0.08, 0.7, x, y + 0.98, z, basic(0xfff1d2, 0.85));
  }

  function bed(parent, x, y, z) {
    addBox(parent, 2.8, 0.45, 1.9, x, y + 0.48, z, interiorMat(0xf4efe6));
    addBox(parent, 2.6, 0.32, 0.46, x, y + 0.82, z + 0.65, interiorMat(0xfff6e8));
    addBox(parent, 2.9, 0.75, 0.18, x, y + 0.9, z - 0.85, interiorMat(0xc4a574));
  }

  function stairRun(parent, x, z, stepsN, rise, run, clad) {
    var mat = clad ? mapped("wood") : frost(0xd7f3ff, 0xffffff, 0.42);
    var i;
    for (i = 0; i < stepsN; i += 1) {
      addBox(parent, 1.5, rise * 0.92, run * 0.92, x, rise * (i + 0.5), z + i * run, mat, clad ? "soffit" : null);
    }
  }

  function roomLight(parent, x, y, z, color, intensity, dist) {
    var light = new THREE.PointLight(color, intensity, dist || 14, 2);
    light.position.set(x, y, z);
    parent.add(light);
  }

  function owlEye(parent, x, y, z) {
    var eye = new THREE.Group();
    eye.position.set(x, y, z);
    var iris = new THREE.Mesh(new THREE.SphereGeometry(0.16, 18, 14), basic(0xffd970, 1));
    eye.add(iris);
    var ring = new THREE.Mesh(new THREE.RingGeometry(0.12, 0.2, 28), basic(0xfff1b0, 1));
    ring.position.z = 0.04;
    eye.add(ring);
    var pupil = new THREE.Mesh(new THREE.SphereGeometry(0.055, 14, 12), basic(0x120c08, 1));
    pupil.position.z = 0.11;
    eye.add(pupil);
    var catchlight = new THREE.Mesh(new THREE.SphereGeometry(0.022, 8, 6), basic(0xffffff, 1));
    catchlight.position.set(-0.04, 0.045, 0.14);
    eye.add(catchlight);
    parent.add(eye);
  }

  var owlTemplate = null;
  var owlWaiters = [];
  var owlRequested = false;

  function goldGlass() {
    if (cache.goldGlass) return cache.goldGlass;
    var mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uColor: { value: new THREE.Color(0xe8942a) },
        uEdge: { value: new THREE.Color(0xffe7a0) },
        uOpacity: { value: 0.82 }
      },
      vertexShader: FROST_VERT,
      fragmentShader: FROST_FRAG
    });
    cache.goldGlass = keep(mat);
    return mat;
  }

  function dressOwl(root) {
    root.traverse(function (child) {
      if (!child.isMesh || !child.material) return;
      var name = child.material.name || "";
      if (name === "gold-glass" || name === "beak") {
        child.material = goldGlass();
        var edges = new THREE.LineSegments(
          new THREE.EdgesGeometry(child.geometry, 14),
          lineMat(0xffe6a3, 1)
        );
        child.add(edges);
      } else if (name === "eye" || name === "ring") {
        child.material = basic(name === "ring" ? 0xfff1b0 : 0xffd970, 1);
      } else if (name === "pupil") {
        child.material = basic(0x140c08, 1);
      } else if (name === "catch") {
        child.material = basic(0xffffff, 1);
      }
    });
  }

  function loadOwl() {
    if (owlRequested || typeof THREE.GLTFLoader !== "function") return;
    owlRequested = true;
    new THREE.GLTFLoader().load("/static/owl_builders/assets/golden-owl.glb", function (gltf) {
      owlTemplate = gltf.scene;
      dressOwl(owlTemplate);
      var waiting = owlWaiters.slice();
      owlWaiters = [];
      waiting.forEach(function (fn) { fn(); });
    });
  }

  function whenOwlReady(fn) {
    loadOwl();
    if (owlTemplate) fn();
    else owlWaiters.push(fn);
  }

  function makeOwl(scale) {
    loadOwl();
    var owl = new THREE.Group();
    owl.name = "glass-owl";
    if (owlTemplate) owl.add(owlTemplate.clone(true));
    var light = new THREE.PointLight(0xffd970, 1.7, 12, 2);
    light.position.set(0, 1.35, 0.55);
    owl.add(light);
    owl.scale.setScalar(scale || 1);
    owl.rotation.y = Math.PI;
    return owl;
  }

  function perch(parent, x, y, z, scale) {
    var owl = makeOwl(scale);
    owl.position.set(x, y, z);
    owl.userData.baseY = y;
    parent.add(owl);
    return owl;
  }

  function shrubsAround(parent, w, d, clad) {
    var spots = [
      [-w / 2 - 1.1, -d / 2 + 0.4, 1.05],
      [-w / 2 - 0.2, -d / 2 - 1.3, 0.85],
      [w / 2 + 0.8, -d / 2 + 0.2, 1.15],
      [w / 2 + 1.2, d / 2 - 1, 0.9],
      [-w / 2 - 1.3, d / 2 - 0.4, 1],
      [w / 2 - 0.4, d / 2 + 1.2, 0.75],
      [-2.2, -d / 2 - 1.5, 0.7],
      [2.4, -d / 2 - 1.6, 0.8]
    ];
    spots.forEach(function (spot) {
      shrub(parent, spot[0], spot[1], spot[2], clad);
    });
  }

  function glowLine(parent, mesh) {
    addEdges(parent, mesh, 0xf4fdff, 1);
  }

  function glassSlab(parent, w, h, d, x, y, z, opacity) {
    var mesh = addBox(parent, w, h, d, x, y, z, frost(0x3ea8d8, 0xc8f2ff, opacity == null ? 0.16 : opacity));
    glowLine(parent, mesh);
    return mesh;
  }

  function pavilionWall(parent, o) {
    var g = new THREE.Group();
    g.position.set(o.x, o.base || 0, o.z);
    g.rotation.y = o.rot || 0;
    var L = o.length;
    var H = o.height;
    var doorW = o.door ? 2.7 : 0;
    var doorH = o.door ? 3.55 : 0;
    if (o.door) {
      var side = (L - doorW) / 2;
      glassSlab(g, side - 0.06, H, 0.08, -L / 2 + side / 2, H / 2, 0, 0.24);
      glassSlab(g, side - 0.06, H, 0.08, L / 2 - side / 2, H / 2, 0, 0.24);
      glassSlab(g, doorW, H - doorH - 0.55, 0.08, 0, doorH + 0.55 + (H - doorH - 0.55) / 2, 0, 0.22);
      var frame = basic(0xf7fdff, 1);
      addBox(g, 0.08, doorH, 0.12, -doorW / 2, doorH / 2, 0.02, frame);
      addBox(g, 0.08, doorH, 0.12, doorW / 2, doorH / 2, 0.02, frame);
      addBox(g, doorW, 0.08, 0.12, 0, doorH, 0.02, frame);
      addBox(g, doorW, 0.07, 0.12, 0, doorH + 0.48, 0.02, frame);
      glassSlab(g, doorW - 0.22, doorH - 0.16, 0.05, 0, doorH / 2, 0.04, 0.2);
      addBox(g, 0.05, 0.62, 0.08, doorW * 0.28, doorH * 0.48, 0.12, basic(0xfff4cc, 1));
    } else {
      glassSlab(g, L, H, 0.08, 0, H / 2, 0, 0.24);
    }
    var bays = Math.max(3, Math.round(L / 2.35));
    var i;
    for (i = 1; i < bays; i += 1) {
      var x = -L / 2 + (L / bays) * i;
      if (doorW && Math.abs(x) < doorW / 2 + 0.05) continue;
      addBox(g, 0.045, H - 0.08, 0.12, x, H / 2, 0.01, basic(0xf4fdff, 1));
    }
    addBox(g, L - 0.06, 0.045, 0.12, 0, H * 0.5, 0.01, basic(0xf4fdff, 1));
    addBox(g, 0.08, H, 0.12, -L / 2, H / 2, 0, basic(0xf7fdff, 1));
    addBox(g, 0.08, H, 0.12, L / 2, H / 2, 0, basic(0xf7fdff, 1));
    parent.add(g);
  }

  function glassSteps(parent, x, z, width) {
    var i;
    for (i = 0; i < 3; i += 1) {
      glassSlab(parent, width - i * 0.35, 0.16, 0.85, x, 0.1 + i * 0.16, z - i * 0.72, 0.34);
    }
  }

  function floorSnap(parent, w, d) {
    var mat = basic(0x5ef2ff, 1);
    mat.toneMapped = false;
    var corners = [
      [-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]
    ];
    var i;
    for (i = 0; i < 4; i += 1) {
      var a = corners[i];
      var b = corners[(i + 1) % 4];
      var steps = 16;
      var s;
      for (s = 0; s < steps; s += 1) {
        var t = s / steps;
        var dot = new THREE.Mesh(new THREE.SphereGeometry(0.11, 8, 6), mat);
        dot.position.set(a[0] + (b[0] - a[0]) * t, 0.52, a[1] + (b[1] - a[1]) * t);
        parent.add(dot);
      }
    }
    var spark = new THREE.Group();
    spark.position.set(w / 2, 0.58, -d / 2);
    var arm = basic(0xfff4cc, 1);
    arm.toneMapped = false;
    spark.add(new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.06, 0.06), arm));
    spark.add(new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.06, 1.1), arm));
    spark.add(new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.9, 0.06), arm));
    var glow = new THREE.PointLight(0xfff1c4, 1.6, 8, 2);
    spark.add(glow);
    parent.add(spark);
  }

  function buildStarter(spec) {
    var root = new THREE.Group();
    var phase = spec.phase;
    var W = 14.8;
    var D = 10.6;
    var H = 5.15;
    var sides = phase === "walls" ? Math.max(1, Math.min(4, spec.walls || 1)) : (phase === "plinth" ? 0 : 4);
    var showDoor = phase === "door" || phase === "starter";
    var showRoof = phase === "starter";
    contact(root, W * 0.78, D * 0.7);
    glassSlab(root, W + 3.6, 0.22, D + 3.4, 0, 0.12, 0, 0.12);
    glassSlab(root, W + 1.5, 0.2, D + 1.4, 0, 0.34, 0, 0.14);
    if (phase === "walls" || phase === "plinth") floorSnap(root, W, D);
    // First snapped wall stands on the left, matching the mid-stage reference.
    if (sides >= 1) pavilionWall(root, { x: -W / 2, z: 0, length: D, height: H, base: 0.46, rot: -Math.PI / 2 });
    if (sides >= 2) pavilionWall(root, { x: 0, z: -D / 2, length: W, height: H, base: 0.46, door: showDoor, rot: 0 });
    if (sides >= 3) pavilionWall(root, { x: W / 2, z: 0, length: D, height: H, base: 0.46, rot: Math.PI / 2 });
    if (sides >= 4) pavilionWall(root, { x: 0, z: D / 2, length: W, height: H, base: 0.46, rot: Math.PI });
    if (phase === "enclosed" || showDoor || showRoof) {
      glassSlab(root, W - 0.3, 0.08, D - 0.3, 0, 0.5, 0, 0.22);
    }
    if (showDoor) glassSteps(root, 0, -D / 2 - 1.15, 4.6);
    if (showRoof) {
      glassSlab(root, W + 1.7, 0.22, D + 1.6, 0, H + 0.62, 0, 0.12);
      perch(root, 1.6, H + 0.78, -D / 2 + 0.4, 1.35);
    }
    return root;
  }

  function glassSofa(parent, x, y, z) {
    var mat = frost(0xe7f7ff, 0xffffff, 0.42);
    addBox(parent, 4.4, 0.42, 1.5, x, y + 0.28, z, mat);
    addBox(parent, 4.4, 0.7, 0.28, x, y + 0.7, z + 0.62, mat);
    addBox(parent, 0.28, 0.55, 1.5, x - 2.05, y + 0.55, z, mat);
    addBox(parent, 1.5, 0.42, 2.3, x - 1.45, y + 0.28, z - 1.5, mat);
  }

  function glassShrub(parent, x, z, s) {
    var mat = frost(0xd7f4ff, 0xffffff, 0.38);
    var a = new THREE.Mesh(new THREE.IcosahedronGeometry(0.55, 1), mat);
    a.position.set(x, 0.42 * s, z);
    a.scale.setScalar(s);
    parent.add(a);
    var b = new THREE.Mesh(new THREE.IcosahedronGeometry(0.38, 0), mat);
    b.position.set(x + 0.38 * s, 0.3 * s, z + 0.16 * s);
    b.scale.setScalar(s);
    parent.add(b);
  }

  function buildGlassHome(spec) {
    var root = new THREE.Group();
    var phase = spec.phase;
    var W = 16.2;
    var D = 11.8;
    var H = 5.35;
    var upper = phase === "upstairs" || phase === "twostory";
    var done = phase === "twostory";
    contact(root, W * 0.82, D * 0.74);
    glassSlab(root, W + 5.2, 0.18, D + 4.6, 0, 0.1, 0.2, 0.1);
    glassSlab(root, W + 2.2, 0.2, D + 2.0, 0, 0.3, 0, 0.12);
    pavilionWall(root, { x: 0, z: -D / 2, length: W, height: H, base: 0.42, door: true });
    pavilionWall(root, { x: W / 2, z: 0, length: D, height: H, base: 0.42, rot: Math.PI / 2 });
    pavilionWall(root, { x: 0, z: D / 2, length: W, height: H, base: 0.42, rot: Math.PI });
    pavilionWall(root, { x: -W / 2, z: 0, length: D, height: H, base: 0.42, rot: -Math.PI / 2 });
    glassSlab(root, W - 0.4, 0.08, D - 0.4, 0, 0.48, 0, 0.2);
    glassSteps(root, 0.2, -D / 2 - 1.2, 4.8);
    glassSofa(root, -3.3, 0.5, -1.6);
    glassSlab(root, 1.7, 0.28, 1.05, -3.1, 0.72, -3.5, 0.4);
    glassSlab(root, 2.6, 0.72, 1.15, 3.6, 0.9, 1.3, 0.4);
    addBox(root, 0.42, 0.7, 0.42, 2.7, 0.9, 0.35, frost(0xe7f7ff, 0xffffff, 0.4));
    addBox(root, 0.42, 0.7, 0.42, 4.4, 0.9, 0.35, frost(0xe7f7ff, 0xffffff, 0.4));
    glassSlab(root, 4.2, 0.7, 0.7, 4.4, 0.9, 3.6, 0.36);
    addBox(root, 0.08, 2.4, 3.4, 0.6, 1.7, 1.2, frost(0xd7f4ff, 0xffffff, 0.18));
    roomLight(root, -2.4, 2.6, -1.2, 0xb9f0ff, 1.1, 14);
    roomLight(root, 3.4, 2.4, 1.6, 0xd7f7ff, 0.8, 12);
    if (upper) {
      var i;
      for (i = 0; i < 11; i += 1) {
        glassSlab(root, 1.55, 0.14, 0.5, -W / 2 - 1.35, 0.62 + i * 0.4, -4.2 + i * 0.46, 0.42);
      }
      glassSlab(root, 0.06, 1.05, 5.2, -W / 2 - 1.85, 3.1, -1.4, 0.28);
      var slabY = H + 0.55;
      glassSlab(root, W + 2.4, 0.22, D + 2.2, 0, slabY, 0, 0.16);
      glassSlab(root, W + 2.4, 1.05, 0.06, 0, slabY + 0.64, -(D + 2.2) / 2, 0.26);
      glassSlab(root, 0.06, 1.05, D + 2.2, -(W + 2.4) / 2, slabY + 0.64, 0, 0.26);
      glassSlab(root, 0.06, 1.05, D + 2.2, (W + 2.4) / 2, slabY + 0.64, 0, 0.26);
      glassSlab(root, W + 2.4, 0.05, 0.08, 0, slabY + 1.16, -(D + 2.2) / 2, 0.5);
    }
    if (done) {
      var slabY2 = H + 0.55;
      pavilionWall(root, { x: 0, z: -D / 2, length: W, height: H, base: slabY2 + 0.12 });
      pavilionWall(root, { x: W / 2, z: 0, length: D, height: H, base: slabY2 + 0.12, rot: Math.PI / 2 });
      pavilionWall(root, { x: 0, z: D / 2, length: W, height: H, base: slabY2 + 0.12, rot: Math.PI });
      pavilionWall(root, { x: -W / 2, z: 0, length: D, height: H, base: slabY2 + 0.12, rot: -Math.PI / 2 });
      glassSlab(root, W + 3.1, 0.22, D + 2.8, 0, slabY2 + H + 0.28, 0, 0.12);
      glassSlab(root, 2.4, 0.4, 1.7, 3.2, slabY2 + 0.4, -1.2, 0.4);
      glassSlab(root, 2.2, 0.4, 1.6, -3.4, slabY2 + 0.4, 0.8, 0.4);
      [[-7.4, -5.6, 1.15], [-5.6, -6.4, 0.9], [6.8, -5.8, 1.05], [8.1, -3.4, 0.85],
       [-8.2, 2.2, 1], [7.6, 3.4, 0.95], [-4.2, 6.4, 0.8], [3.6, 6.6, 0.9],
       [-6.6, 5.2, 0.7], [5.8, 5.8, 0.75]].forEach(function (spot) {
        glassShrub(root, spot[0], spot[1], spot[2]);
      });
      perch(root, 0.3, slabY2 + H + 0.44, -D / 2 + 0.2, 1.25);
    }
    return root;
  }

  function buildShell(spec) {
    var root = new THREE.Group();
    var phase = spec.phase;
    var clad = phase === "wrapped";
    var style = spec.style || "mixed";
    var upper = phase === "upstairs" || phase === "twostory" || phase === "wrapped";
    var upperWalls = phase === "twostory" || phase === "wrapped";
    var W = 18.2;
    var D = 13.4;
    var H = 6.35;
    contact(root, W * 0.78, D * 0.7);
    if (clad) {
      var lawn = addBox(root, W + 16, 0.08, D + 14, 0, 0.04, 0.4, mapped("grass"));
      lawn.receiveShadow = false;
    }
    plinth(root, W, D, 0.18, clad, style);
    wall(root, { x: 0, z: -D / 2, length: W, height: H, base: 0.62, door: true, clad: clad, style: style });
    wall(root, { x: W / 2, z: 0, length: D, height: H, base: 0.62, rot: Math.PI / 2, clad: clad, style: style });
    wall(root, { x: 0, z: D / 2, length: W, height: H, base: 0.62, rot: Math.PI, clad: clad, style: style });
    wall(root, { x: -W / 2, z: 0, length: D, height: H, base: 0.62, rot: -Math.PI / 2, clad: clad, style: style });
    steps(root, 0, -D / 2 - 1.15, 3, 6.6, clad);
    var floorMat = clad ? mapped("wood") : frost(0x9ad7ff, 0xf4fbff, 0.3);
    addBox(root, W - 0.8, 0.14, D - 0.8, 0, 0.7, 0, floorMat, clad ? "soffit" : null);
    if (clad) {
      addBox(root, W - 1.4, H - 0.8, 0.1, 0, 0.9 + H * 0.42, D / 2 - 0.45, lambert(0xf6ead8, 0xffc48a, 0.45));
      addBox(root, 0.1, H - 0.9, D - 1.6, -W / 2 + 0.5, 0.9 + H * 0.4, 0, lambert(0xf3e2cc, 0xffb36b, 0.28));
    }
    sofa(root, -3.6, 0.7, -3.4, 0.15, clad ? 0xd7c4a4 : 0xd5ecf6);
    addBox(root, 1.6, 0.12, 0.9, -3.5, 1.05, -4.6, clad ? lambert(0xe7d3b4, 0xc49a62, 0.4) : frost(0xdff6ff, 0xffffff, 0.4));
    island(root, 4.8, 0.7, 1.4);
    addBox(root, 2.4, 0.12, 1.3, 1.2, 1.15, 0.2, clad ? lambert(0xe7d7c4, 0xb08960, 0.35) : frost(0xdff6ff, 0xffffff, 0.4));
    stairRun(root, -6.2, -3.6, 8, 0.72, 0.72, clad);
    addBox(root, 0.08, H - 1.2, D - 3, -1.2, 0.7 + (H - 1.2) / 2, 0.4, frost(0xd7f4ff, 0xffffff, clad ? 0.12 : 0.22));
    if (clad) {
      roomLight(root, -3.5, 3.4, -2.4, 0xffb36b, 2.2, 18);
      roomLight(root, 3.2, 3.2, 0.4, 0xffc48a, 1.5, 16);
      addBox(root, 0.22, 0.06, 0.22, -3.4, H - 0.15, -2.6, basic(0xffe4b8, 1));
      addBox(root, 0.22, 0.06, 0.22, 2.4, H - 0.15, 0.2, basic(0xffe4b8, 1));
    } else {
      addBox(root, W - 2, 1.4, D - 2, 0, 2.2, 0, basic(0x8adfff, 0.07));
    }
    if (!upper) {
      roof(root, W, D, H + 0.95, 1.7, clad, style);
      shrubsAround(root, W, D, clad);
      perch(root, 0.4, H + 1.15, -D / 2 + 0.2, 1.7);
      return root;
    }
    var slabY = H + 0.85;
    balcony(root, W + 1.6, D + 1.5, slabY, clad);
    addBox(root, W - 0.4, 0.12, D - 0.4, 0, slabY + 0.12, 0, floorMat, clad ? "soffit" : null);
    if (upperWalls) {
      wall(root, { x: 0, z: -D / 2, length: W, height: H, base: slabY + 0.2, clad: clad, style: style });
      wall(root, { x: W / 2, z: 0, length: D, height: H, base: slabY + 0.2, rot: Math.PI / 2, clad: clad, style: style });
      wall(root, { x: 0, z: D / 2, length: W, height: H, base: slabY + 0.2, rot: Math.PI, clad: clad, style: style });
      wall(root, { x: -W / 2, z: 0, length: D, height: H, base: slabY + 0.2, rot: -Math.PI / 2, clad: clad, style: style });
      roof(root, W, D, slabY + H + 0.45, 1.9, clad, style);
      bed(root, 3.6, slabY + 0.2, -1.4);
      bed(root, -3.2, slabY + 0.2, 0.6);
      if (clad) {
        addBox(root, W - 1.6, H - 0.7, 0.1, 0, slabY + 0.5 + H * 0.4, D / 2 - 0.45, lambert(0xf6ead8, 0xffc48a, 0.4));
        addBox(root, 1.5, 1.6, 0.28, -5.4, slabY + 1.5, 2.2, lambert(0xc4a574, 0xffb36b, 0.35));
        addBox(root, 1.35, 0.08, 0.22, -5.35, slabY + 1.9, 2.34, lambert(0xf4efe6, 0xffe1b8, 0.5));
        addBox(root, 1.35, 0.08, 0.22, -5.35, slabY + 1.35, 2.34, lambert(0xf4efe6, 0xffe1b8, 0.5));
        roomLight(root, 0.4, slabY + 3.4, -1, 0xffc48a, 1.6, 16);
        addBox(root, 0.2, 0.05, 0.2, 1.2, slabY + H - 0.2, -1.2, basic(0xffe4b8, 1));
      }
      perch(root, -2.4, slabY + H + 0.85, -D / 2 - 0.55, clad ? 2.05 : 1.85);
      if (clad) {
        addBox(root, W - 2.4, H * 0.42, D - 2.4, 0, 1.5, 0, basic(0xffb066, 0.22));
        addBox(root, W - 2.6, H * 0.36, D - 2.6, 0, slabY + 1.7, 0, basic(0xffc48a, 0.2));
      }
    } else {
      perch(root, -5.5, slabY + 1.3, -1, 1.15);
    }
    shrubsAround(root, W, D, clad);
    return root;
  }

  function wingBox(parent, o) {
    wall(parent, {
      x: o.x, z: o.z - o.d / 2, length: o.w, height: o.h, base: o.base || 0.5,
      door: !!o.door, clad: true, style: o.style || "mixed", rot: 0
    });
    wall(parent, {
      x: o.x + o.w / 2, z: o.z, length: o.d, height: o.h, base: o.base || 0.5,
      clad: true, style: o.style || "mixed", rot: Math.PI / 2
    });
    wall(parent, {
      x: o.x, z: o.z + o.d / 2, length: o.w, height: o.h, base: o.base || 0.5,
      clad: true, style: o.style || "mixed", rot: Math.PI
    });
    wall(parent, {
      x: o.x - o.w / 2, z: o.z, length: o.d, height: o.h, base: o.base || 0.5,
      clad: true, style: o.style || "mixed", rot: -Math.PI / 2
    });
  }

  function buildDream(full) {
    var root = new THREE.Group();
    var style = "mixed";
    addBox(root, 62, 0.08, 48, 2, 0.03, -1, mapped("grass"));
    contact(root, 16, 12);
    var main = { x: -3.2, z: 0.4, w: 22, d: 14.5, h: 6.5 };
    plinth(root, 40, 28, 0.12, true, style);
    wingBox(root, main);
    steps(root, main.x, main.z - main.d / 2 - 0.7, 4, 8.5, true);
    addBox(root, main.w - 1, 0.12, main.d - 1, main.x, 0.78, main.z, mapped("wood"), "soffit");
    addBox(root, main.w - 1.8, main.h - 1.1, 0.12, main.x, 1.3 + main.h * 0.35, main.z + main.d / 2 - 0.55, lambert(0xf6ead8, 0xffc48a, 0.5));
    sofa(root, main.x - 4.2, 0.75, main.z - 4.2, 0.1, 0xd8c4a2);
    addBox(root, 1.7, 0.12, 0.95, main.x - 4.1, 1.12, main.z - 5.5, lambert(0xe8d3b4, 0xc49a62, 0.45));
    addBox(root, 2.6, 0.12, 1.35, main.x + 0.4, 1.18, main.z - 1.2, lambert(0xe7d7c4, 0xb08960, 0.4));
    island(root, main.x + 6.2, 0.75, main.z + 2.2);
    stairRun(root, main.x - 7.4, main.z - 4.4, 9, 0.7, 0.68, true);
    addBox(root, 0.22, 0.05, 0.22, main.x - 3.5, main.h - 0.15, main.z - 3.2, basic(0xffe4b8, 1));
    addBox(root, 0.22, 0.05, 0.22, main.x + 1.5, main.h - 0.15, main.z - 0.4, basic(0xffe4b8, 1));
    roomLight(root, main.x - 4, 3.3, main.z - 1, 0xffb15f, 2.1, 18);
    roomLight(root, main.x + 2, 3.2, main.z + 1.2, 0xffc48a, 1.5, 16);
    roomLight(root, main.x + 6, 3.0, main.z + 2, 0xffd2a0, 1.1, 12);
    var deckY = main.h + 0.7;
    balcony(root, main.w + 2.2, main.d + 1.8, deckY, true, main.x, main.z);
    addBox(root, main.w - 0.6, 0.12, main.d - 0.6, main.x, deckY + 0.15, main.z, mapped("wood"), "soffit");
    wingBox(root, { x: main.x, z: main.z, w: main.w, d: main.d, h: 6.2, base: deckY + 0.25, style: style });
    roof(root, main.w, main.d, deckY + 6.7, 2.05, true, style, main.x, main.z);
    bed(root, main.x + 4.2, deckY + 0.2, main.z - 2.2);
    bed(root, main.x - 3.6, deckY + 0.2, main.z - 1.4);
    addBox(root, 1.6, 1.8, 0.28, main.x - 7.2, deckY + 1.6, main.z + 2.4, lambert(0xc4a574, 0xffb36b, 0.35));
    addBox(root, 1.4, 0.08, 0.22, main.x - 7.15, deckY + 2.05, main.z + 2.55, lambert(0xf4efe6, 0xffe1b8, 0.55));
    addBox(root, 1.4, 0.08, 0.22, main.x - 7.15, deckY + 1.4, main.z + 2.55, lambert(0xf4efe6, 0xffe1b8, 0.55));
    addBox(root, 0.2, 0.05, 0.2, main.x, deckY + 5.6, main.z - 2, basic(0xffe4b8, 1));
    roomLight(root, main.x, deckY + 3.4, main.z, 0xffc48a, 1.45, 18);
    var tower = { x: 12.4, z: 3.6, w: 9.2, d: 9.2 };
    wingBox(root, { x: tower.x, z: tower.z, w: tower.w, d: tower.d, h: 6.4, base: 0.55, style: "stone" });
    var tDeck = 7.15;
    balcony(root, tower.w + 0.8, tower.d + 0.8, tDeck, true, tower.x, tower.z);
    wingBox(root, { x: tower.x, z: tower.z, w: tower.w, d: tower.d, h: 5.6, base: tDeck + 0.2, style: "stone" });
    var lookY = tDeck + 5.9;
    wall(root, { x: tower.x, z: tower.z - tower.d / 2, length: tower.w, height: 4.4, base: lookY, clad: false });
    wall(root, { x: tower.x + tower.w / 2, z: tower.z, length: tower.d, height: 4.4, base: lookY, rot: Math.PI / 2, clad: false });
    wall(root, { x: tower.x, z: tower.z + tower.d / 2, length: tower.w, height: 4.4, base: lookY, rot: Math.PI, clad: false });
    wall(root, { x: tower.x - tower.w / 2, z: tower.z, length: tower.d, height: 4.4, base: lookY, rot: -Math.PI / 2, clad: false });
    roof(root, tower.w, tower.d, lookY + 4.7, 1.15, true, style, tower.x, tower.z);
    roomLight(root, tower.x, 3.4, tower.z, 0xffc48a, 1.2, 12);
    roomLight(root, tower.x, lookY + 2.2, tower.z, 0xffe1b8, 1.4, 12);
    addBox(root, 1.6, 0.9, 1.1, tower.x, lookY + 0.7, tower.z, lambert(0xf4efe6, 0xffd7a8, 0.45));
    var pav = { x: 11.2, z: -7.4, w: 13.5, d: 7.6 };
    wingBox(root, { x: pav.x, z: pav.z, w: pav.w, d: pav.d, h: 5.8, base: 0.55, style: style, door: true });
    roof(root, pav.w, pav.d, 6.7, 1.35, true, style, pav.x, pav.z);
    sofa(root, pav.x - 2, 0.7, pav.z, 0, 0xd9c2a4);
    roomLight(root, pav.x, 2.8, pav.z, 0xffc48a, 1.3, 14);
    shrubsAround(root, 30, 20, true);
    if (!full) {
      perch(root, main.x, deckY + 7.15, main.z - main.d / 2 + 0.4, 1.7);
      return root;
    }
    var pool = addBox(root, 18.5, 0.45, 7.2, -1.5, 0.32, -16.4, waterMaterial());
    pool.name = "reflection-pool";
    addBox(root, 19.4, 0.22, 8.1, -1.5, 0.12, -16.4, lambert(0xd5cfc3, 0x000000, 0));
    addBox(root, 17.2, 0.08, 6.2, -1.5, 0.52, -16.4, basic(0x9af6ff, 0.4));
    var strip;
    for (strip = 0; strip < 4; strip += 1) {
      addBox(root, 15.5, 0.05, 0.14, -1.5, 0.2, -18.6 + strip * 1.5, basic(0x7af6ff, 0.95));
    }
    addBox(root, 3.6, 0.36, 3.6, 9.2, 0.3, -16.4, waterMaterial());
    roomLight(root, -1.5, 0.45, -16.4, 0x7af6ff, 2.8, 24);
    roomLight(root, 2.5, 0.4, -17.2, 0xb7fbff, 1.4, 12);
    tree(root, -16, -6, 5.4, true);
    tree(root, -14.5, 6.5, 4.2, true);
    tree(root, 18.5, -2, 4.8, true);
    tree(root, 16.5, 8.2, 3.6, true);
    tree(root, -8, -12.5, 3.1, true);
    shrub(root, -6.5, -10.5, 1.1, true);
    shrub(root, 4.5, -10.2, 0.9, true);
    shrub(root, 14, -11, 1, true);
    var i;
    for (i = 0; i < 5; i += 1) {
      var lx = -8 + i * 3.2;
      addBox(root, 0.08, 0.7, 0.08, lx, 0.4, -11.2, lambert(0x222222, 0x000000, 0));
      var lamp = new THREE.PointLight(0xffc48a, 0.45, 5, 2);
      lamp.position.set(lx, 0.8, -11.2);
      root.add(lamp);
      addBox(root, 0.18, 0.18, 0.18, lx, 0.85, -11.2, basic(0xffe1b0, 1));
    }
    perch(root, main.x - 0.4, deckY + 7.25, main.z - main.d / 2 + 0.35, 2.55);
    return root;
  }

  function waterMaterial() {
    if (cache.water) return cache.water;
    var mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { uTime: { value: 0 } },
      vertexShader: WATER_VERT,
      fragmentShader: WATER_FRAG
    });
    mat.userData.keep = true;
    mat.userData.water = true;
    mat.toneMapped = false;
    cache.water = mat;
    return mat;
  }

  function cladMat(style, zone) {
    var look = style || "mixed";
    if (look === "brick" || look === "siding" || look === "stone") return mapped(look);
    if (zone === "base" || zone === "stone") return mapped("stone");
    if (zone === "brick") return mapped("brick");
    if (zone === "wood") return mapped("wood");
    return mapped("siding");
  }

  function frameMat() {
    if (cache.frame) return cache.frame;
    var mat = new THREE.MeshStandardMaterial({
      color: 0x1a1d22,
      roughness: 0.38,
      metalness: 0.62
    });
    mat.userData.keep = true;
    cache.frame = mat;
    return mat;
  }

  function windowGlass() {
    if (cache.windowGlass) return cache.windowGlass;
    var mat = new THREE.MeshPhysicalMaterial({
      color: 0xfff6ea,
      metalness: 0.04,
      roughness: 0.08,
      transparent: true,
      opacity: 0.08,
      envMapIntensity: 1.45,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    mat.userData.keep = true;
    cache.windowGlass = mat;
    return mat;
  }

  function warmPane(parent, w, h, x, y, z, rot) {
    var g = new THREE.Group();
    g.position.set(x, y, z);
    g.rotation.y = rot || 0;
    var frame = frameMat();
    addBox(g, w, 0.08, 0.12, 0, h / 2, 0, frame);
    addBox(g, w, 0.08, 0.12, 0, -h / 2, 0, frame);
    addBox(g, 0.08, h, 0.12, -w / 2, 0, 0, frame);
    addBox(g, 0.08, h, 0.12, w / 2, 0, 0, frame);
    addBox(g, 0.05, h, 0.1, 0, 0, 0, frame);
    addBox(g, w, 0.05, 0.1, 0, 0, 0, frame);
    addBox(g, w - 0.12, h - 0.12, 0.04, 0, 0, 0.02, windowGlass());
    parent.add(g);
  }

  function sconce(parent, x, y, z) {
    addBox(parent, 0.12, 0.28, 0.16, x, y, z, frameMat());
    addBox(parent, 0.08, 0.1, 0.08, x, y, z + 0.08, basic(0xffe1b0, 1));
    var light = new THREE.PointLight(0xffc48a, 0.55, 5, 2);
    light.position.set(x, y, z + 0.3);
    parent.add(light);
  }

  function foliageCluster(parent, x, z, s) {
    var mat = new THREE.MeshStandardMaterial({ color: 0x1a4630, roughness: 0.9, metalness: 0 });
    var grass = new THREE.MeshStandardMaterial({ color: 0x2f6a3c, roughness: 0.95, metalness: 0 });
    mat.userData.keep = true;
    grass.userData.keep = true;
    addBox(parent, 1.6 * s, 0.16, 1.1 * s, x, 0.1, z, mapped("stone"));
    var spots = [[0, 0.15, 1], [0.38, 0.55, 0.7], [-0.34, 0.42, 0.66], [0.12, 0.85, 0.52], [-0.08, 0.2, 0.8]];
    spots.forEach(function (spot) {
      var leaf = new THREE.Mesh(new THREE.SphereGeometry(0.48 * s * spot[2], 8, 6), mat);
      leaf.scale.set(1.2, 0.72, 1.05);
      leaf.position.set(x + spot[0] * s, 0.22 + spot[1] * s, z + spot[0] * 0.2 * s);
      parent.add(leaf);
    });
    var blade;
    for (blade = 0; blade < 5; blade += 1) {
      var tuft = new THREE.Mesh(new THREE.BoxGeometry(0.06 * s, 0.7 * s, 0.04 * s), grass);
      tuft.position.set(x - 0.4 * s + blade * 0.18 * s, 0.42 * s, z + 0.35 * s);
      tuft.rotation.z = (blade - 2) * 0.12;
      parent.add(tuft);
    }
    var lamp = new THREE.PointLight(0xffc48a, 0.7, 5.5, 2);
    lamp.position.set(x, 0.45, z + 0.25);
    parent.add(lamp);
    addBox(parent, 0.1, 0.08, 0.1, x, 0.1, z + 0.2, basic(0xffe1b0, 1));
  }

  function ornamentalTree(parent, x, z, s) {
    var bark = mapped("wood");
    addBox(parent, 0.18 * s, 1.5 * s, 0.18 * s, x, 0.75 * s, z, bark);
    addBox(parent, 0.7 * s, 0.1 * s, 0.1 * s, x + 0.28 * s, 1.15 * s, z, bark);
    addBox(parent, 0.1 * s, 0.1 * s, 0.65 * s, x - 0.1 * s, 1.35 * s, z + 0.22 * s, bark);
    var canopy = new THREE.MeshStandardMaterial({ color: 0x1d4d32, roughness: 0.88 });
    canopy.userData.keep = true;
    [[0, 1.7, 0, 0.7], [0.45, 1.45, 0.1, 0.48], [-0.4, 1.5, -0.15, 0.46], [0.1, 1.95, 0.2, 0.4]].forEach(function (c) {
      var leaf = new THREE.Mesh(new THREE.SphereGeometry(c[3] * s, 8, 6), canopy);
      leaf.scale.set(1.15, 0.8, 1);
      leaf.position.set(x + c[0] * s, c[1] * s, z + c[2] * s);
      parent.add(leaf);
    });
    var lamp = new THREE.PointLight(0xffc48a, 0.65, 6, 2);
    lamp.position.set(x, 0.4, z + 0.3);
    parent.add(lamp);
  }

  function gardenBed(parent, spots) {
    spots.forEach(function (spot) { foliageCluster(parent, spot[0], spot[1], spot[2]); });
  }

  function slateMat() {
    if (cache.slate) return cache.slate;
    var mat = new THREE.MeshStandardMaterial({ color: 0x2a3344, roughness: 0.48, metalness: 0.28 });
    mat.userData.keep = true;
    cache.slate = mat;
    return mat;
  }

  function cladRoof(parent, w, d, y, overhang, cx, cz, cyan) {
    var g = new THREE.Group();
    g.position.set(cx || 0, 0, cz || 0);
    var rw = w + overhang * 2;
    var rd = d + overhang * 2;
    addBox(g, rw, 0.16, rd, 0, y, 0, slateMat());
    var seam;
    for (seam = -4; seam <= 4; seam += 1) {
      addBox(g, 0.045, 0.05, rd - 0.2, seam * (rw / 9), y + 0.1, 0, lambert(0x303a4b, 0x000000, 0));
    }
    addBox(g, rw - 0.2, 0.08, rd - 0.2, 0, y - 0.14, 0, mapped("wood"));
    var coping = lambert(0x242c3a, 0x000000, 0);
    addBox(g, rw, 0.2, 0.16, 0, y + 0.08, rd / 2, coping);
    addBox(g, rw, 0.2, 0.16, 0, y + 0.08, -rd / 2, coping);
    addBox(g, 0.16, 0.2, rd, rw / 2, y + 0.08, 0, coping);
    addBox(g, 0.16, 0.2, rd, -rw / 2, y + 0.08, 0, coping);
    if (cyan) {
      addBox(g, rw + 0.05, 0.04, 0.05, 0, y + 0.2, -rd / 2, basic(0x7af6ff, 1));
      addBox(g, rw + 0.05, 0.04, 0.05, 0, y + 0.2, rd / 2, basic(0x7af6ff, 1));
    }
    var i;
    for (i = -3; i <= 3; i += 1) {
      addBox(g, 0.14, 0.04, 0.14, i * rw * 0.12, y - 0.2, -rd * 0.32, basic(0xffe4b8, 1));
      var down = new THREE.PointLight(0xffc48a, 0.55, 6, 2);
      down.position.set(i * rw * 0.12, y - 0.45, -rd * 0.34);
      g.add(down);
    }
    parent.add(g);
  }

  function recessedWindow(parent, w, h, x, y, z, rot) {
    var g = new THREE.Group();
    g.position.set(x, y, z);
    g.rotation.y = rot || 0;
    var frame = frameMat();
    addBox(g, w, 0.07, 0.1, 0, h / 2, 0, frame);
    addBox(g, w, 0.07, 0.1, 0, -h / 2, 0, frame);
    addBox(g, 0.07, h, 0.1, -w / 2, 0, 0, frame);
    addBox(g, 0.07, h, 0.1, w / 2, 0, 0, frame);
    addBox(g, 0.045, h, 0.08, 0, 0, 0, frame);
    addBox(g, w, 0.045, 0.08, 0, 0, 0, frame);
    addBox(g, w - 0.12, h - 0.12, 0.03, 0, 0, -0.18, windowGlass());
    parent.add(g);
  }

  function furnishRoom(parent, y, warm) {
    addBox(parent, 14.6, 0.08, 10.2, 0, y + 0.06, 0, mapped("wood"));
    sofa(parent, -3.2, y, -2.2, 0.04, 0xd8c4a2);
    addBox(parent, 1.5, 0.28, 0.85, -3.1, y + 0.28, -3.5, lambert(0xc4a574, 0x6a4520, 0.15));
    addBox(parent, 2.2, 0.78, 1.0, 3.4, y + 0.45, 1.1, lambert(0xe7d3b0, 0x8a6230, 0.12));
    addBox(parent, 0.38, 0.62, 0.38, 2.6, y + 0.38, 0.2, lambert(0xd9c4a0, 0x000000, 0));
    addBox(parent, 0.38, 0.62, 0.38, 4.2, y + 0.38, 0.2, lambert(0xd9c4a0, 0x000000, 0));
    addBox(parent, 1.8, 0.08, 1.1, 0.4, y + 0.72, -0.4, lambert(0xe8d7bc, 0x000000, 0));
    addBox(parent, 0.08, 0.7, 0.08, 0.4, y + 1.15, -0.4, lambert(0x3a2a1c, 0x000000, 0));
    addBox(parent, 0.28, 0.08, 0.28, 0.4, y + 1.5, -0.4, basic(0xffcf86, 1));
    var i;
    for (i = 0; i < 7; i += 1) {
      addBox(parent, 1.15, 0.1, 0.38, -6.2, y + 0.2 + i * 0.38, -3.4 + i * 0.38, mapped("wood"));
    }
    roomLight(parent, -2.2, y + 2.4, -2.6, warm || 0xffcf86, 3.4, 18);
    roomLight(parent, 2.8, y + 2.2, -2.2, 0xffcf86, 2.8, 16);
  }

  function buildCladHome(spec) {
    var root = new THREE.Group();
    var style = (spec && spec.style) || "mixed";
    var finished = spec && spec.step === "celebrate";
    var W = 16.4;
    var D = 11.6;
    var H = 5.2;
    contact(root, 12, 9);
    addBox(root, W + 3.2, 0.28, D + 2.8, 0, 0.16, 0, mapped("stone"));
    addBox(root, W + 1.2, 0.22, D + 1.1, 0, 0.4, 0, mapped("stone"));
    // Front wall is piers and glass openings so the warm rooms read through.
    addBox(root, 3.3, H, 0.22, -6.4, 0.52 + H / 2, -D / 2, cladMat(style, "siding"));
    addBox(root, 2.5, H, 0.28, -0.15, 0.52 + H / 2, -D / 2, cladMat(style, "brick"));
    addBox(root, 2.6, H, 0.22, 6.7, 0.52 + H / 2, -D / 2, cladMat(style, "siding"));
    addBox(root, 3.6, 0.7, 0.22, -3.7, 0.52 + H - 0.35, -D / 2, cladMat(style, "siding"));
    addBox(root, 3.8, 0.7, 0.22, 3.5, 0.52 + H - 0.35, -D / 2, cladMat(style, "siding"));
    addBox(root, 0.28, H, 2.2, -W / 2, 0.52 + H / 2, -3.6, cladMat(style, "brick"));
    addBox(root, 0.28, H, 2.2, -W / 2, 0.52 + H / 2, 3.6, cladMat(style, "siding"));
    addBox(root, 0.22, 0.7, D, -W / 2, 0.52 + H - 0.35, 0, cladMat(style, "siding"));
    addBox(root, 0.28, H, 2.2, W / 2, 0.52 + H / 2, -3.6, cladMat(style, "stone"));
    addBox(root, 0.28, H, 2.2, W / 2, 0.52 + H / 2, 3.6, cladMat(style, "siding"));
    addBox(root, 0.22, 0.7, D, W / 2, 0.52 + H - 0.35, 0, cladMat(style, "siding"));
    addBox(root, W, 1.15, 0.28, 0, 1.1, D / 2, mapped("stone"));
    addBox(root, W, H - 1.15, 0.22, 0, 1.7 + (H - 1.15) / 2, D / 2, cladMat(style, "siding"));
    addBox(root, W + 0.1, 0.1, 0.16, 0, 0.52 + H, -D / 2 - 0.02, lambert(0xe7e1d6, 0x000000, 0));
    furnishRoom(root, 0.52, 0xffcf86);
    recessedWindow(root, 3.5, 3.7, 3.5, 2.4, -D / 2, 0);
    recessedWindow(root, 3.3, 3.7, -3.7, 2.4, -D / 2, 0);
    recessedWindow(root, 2.6, 3.2, -W / 2, 2.3, 0, -Math.PI / 2);
    recessedWindow(root, 2.6, 3.2, W / 2, 2.3, 0, Math.PI / 2);
    addBox(root, 1.5, 3.3, 0.1, -1.5, 2.2, -D / 2 - 0.18, frameMat());
    addBox(root, 1.15, 3.0, 0.06, -1.5, 2.1, -D / 2 - 0.12, windowGlass());
    sconce(root, -3.3, 2.5, -D / 2 - 0.2);
    sconce(root, 6.2, 2.5, -D / 2 - 0.2);
    var i;
    for (i = 0; i < 3; i += 1) {
      addBox(root, 4.4 - i * 0.25, 0.16, 0.7, 0.1, 0.12 + i * 0.16, -D / 2 - 0.7 - i * 0.55, mapped("stone"));
    }
    var slabY = H + 0.7;
    addBox(root, W + 1.8, 0.18, D + 1.6, 0, slabY, 0, lambert(0xf7f4ee, 0x000000, 0));
    addBox(root, W + 1.8, 0.08, D + 1.6, 0, slabY - 0.14, 0, mapped("wood"));
    addBox(root, W + 1.6, 1.05, 0.05, 0, slabY + 0.62, -(D + 1.6) / 2, windowGlass());
    addBox(root, 0.05, 1.05, D + 1.4, -(W + 1.6) / 2, slabY + 0.62, 0, windowGlass());
    addBox(root, 0.05, 1.05, D + 1.4, (W + 1.6) / 2, slabY + 0.62, 0, windowGlass());
    if (spec && spec.cyan) {
      addBox(root, W + 1.7, 0.04, 0.05, 0, slabY + 1.18, -(D + 1.6) / 2, basic(0x7af6ff, 1));
    }
    addBox(root, 3.2, H, 0.22, -6.4, slabY + 0.2 + H / 2, -D / 2, cladMat(style, "siding"));
    addBox(root, 2.6, H, 0.28, -0.4, slabY + 0.2 + H / 2, -D / 2, cladMat(style, "brick"));
    addBox(root, 2.4, H, 0.22, 6.8, slabY + 0.2 + H / 2, -D / 2, cladMat(style, "siding"));
    addBox(root, 3.4, 0.65, 0.22, -3.8, slabY + 0.2 + H - 0.32, -D / 2, cladMat(style, "siding"));
    addBox(root, 4.2, 0.65, 0.22, 3.6, slabY + 0.2 + H - 0.32, -D / 2, cladMat(style, "siding"));
    addBox(root, 0.28, H, 2.2, -W / 2, slabY + 0.2 + H / 2, -3.6, cladMat(style, "brick"));
    addBox(root, 0.28, H, 2.2, -W / 2, slabY + 0.2 + H / 2, 3.6, cladMat(style, "siding"));
    addBox(root, 0.22, 0.65, D, -W / 2, slabY + 0.2 + H - 0.32, 0, cladMat(style, "siding"));
    addBox(root, 0.28, H, 2.2, W / 2, slabY + 0.2 + H / 2, -3.6, cladMat(style, "stone"));
    addBox(root, 0.28, H, 2.2, W / 2, slabY + 0.2 + H / 2, 3.6, cladMat(style, "siding"));
    addBox(root, 0.22, 0.65, D, W / 2, slabY + 0.2 + H - 0.32, 0, cladMat(style, "siding"));
    addBox(root, W, H, 0.22, 0, slabY + 0.2 + H / 2, D / 2, cladMat(style, "siding"));
    recessedWindow(root, 4.0, 3.6, 3.6, slabY + 2.55, -D / 2, 0);
    recessedWindow(root, 3.1, 3.5, -3.8, slabY + 2.5, -D / 2, 0);
    recessedWindow(root, 2.5, 3.1, -W / 2, slabY + 2.4, 0, -Math.PI / 2);
    recessedWindow(root, 2.5, 3.1, W / 2, slabY + 2.4, 0, Math.PI / 2);
    furnishRoom(root, slabY + 0.2, 0xffcf86);
    bed(root, 3.4, slabY + 0.25, 1.6);
    cladRoof(root, W, D, slabY + H + 0.42, 1.35, 0, 0, !!(spec && spec.cyan));
    gardenBed(root, [
      [-7.4, -6.2, 1.15], [-5.4, -7.1, 0.9], [6.6, -6.6, 1.05], [8.2, -4.6, 0.85],
      [-8.4, 1.4, 1.25], [8.0, 2.2, 1.2], [-7.2, -4.8, 1.05], [7.4, -3.6, 1.0]
    ]);
    ornamentalTree(root, -9.2, -5.4, 1.15);
    ornamentalTree(root, 9.4, -4.8, 1.05);
    if (finished) {
      gardenBed(root, [[-6.6, 5.6, 0.9], [4.8, 6.0, 0.95], [-2.2, -7.6, 0.8], [2.6, -7.7, 0.85]]);
    }
    perch(root, 1.4, slabY + H + 0.58, -D / 2 + 0.3, 1.35);
    return root;
  }

  function glassConservatory(parent, x, z) {
    var w = 7.2;
    var d = 5.4;
    var h = 3.6;
    glassSlab(parent, w, 0.12, d, x, 0.2, z, 0.2);
    pavilionWall(parent, { x: x, z: z - d / 2, length: w, height: h, base: 0.26 });
    pavilionWall(parent, { x: x + w / 2, z: z, length: d, height: h, base: 0.26, rot: Math.PI / 2 });
    pavilionWall(parent, { x: x, z: z + d / 2, length: w, height: h, base: 0.26, rot: Math.PI });
    pavilionWall(parent, { x: x - w / 2, z: z, length: d, height: h, base: 0.26, rot: -Math.PI / 2 });
    glassSlab(parent, w + 0.5, 0.12, d + 0.4, x, h + 0.34, z, 0.18);
    sofa(parent, x - 0.4, 0.28, z, 0, 0xe7d3b0);
    addBox(parent, 1.3, 0.22, 0.7, x + 0.6, 0.42, z - 1.1, lambert(0xc4a574, 0x6a4520, 0.2));
    roomLight(parent, x, 1.6, z, 0xffcf86, 1.6, 10);
    addBox(parent, 0.2, 0.06, 0.2, x, 0.12, z, basic(0xffe1b0, 1));
  }

  function lookoutTower(parent, x, z) {
    var w = 6.4;
    var d = 6.2;
    addBox(parent, w, 11.2, d, x, 5.8, z, mapped("stone"));
    addBox(parent, 1.15, 15.6, 1.15, x, 8.0, z, frost(0x8aeeff, 0xe8ffff, 0.42));
    roomLight(parent, x, 5.2, z, 0x7af6ff, 2.0, 12);
    var lookY = 11.6;
    pavilionWall(parent, { x: x, z: z - d / 2, length: w, height: 5.0, base: lookY });
    pavilionWall(parent, { x: x + w / 2, z: z, length: d, height: 5.0, base: lookY, rot: Math.PI / 2 });
    pavilionWall(parent, { x: x, z: z + d / 2, length: w, height: 5.0, base: lookY, rot: Math.PI });
    pavilionWall(parent, { x: x - w / 2, z: z, length: d, height: 5.0, base: lookY, rot: -Math.PI / 2 });
    addBox(parent, w + 0.9, 0.16, d + 0.9, x, lookY + 5.15, z, slateMat());
    addBox(parent, w + 1.0, 0.06, 0.07, x, lookY + 5.28, z - (d + 0.9) / 2, basic(0x7af6ff, 1));
    addBox(parent, w + 1.0, 0.06, 0.07, x, lookY + 5.28, z + (d + 0.9) / 2, basic(0x7af6ff, 1));
    roomLight(parent, x, lookY + 2.2, z, 0xffcf86, 1.6, 10);
  }

  function buildDreamHome(full) {
    var root = new THREE.Group();
    var main = buildCladHome({ style: "mixed", step: "celebrate", cyan: true });
    // The clad home already includes its owl; the finale owl is placed after the wings.
    var perched = main.getObjectByName("glass-owl");
    if (perched) main.remove(perched);
    root.add(main);
    lookoutTower(root, 10.8, 4.4);
    // Screen-right glass conservatory, screen-left architectural pavilion.
    glassConservatory(root, -12.6, -1.6);
    addBox(root, 7.6, 1.2, 6.0, 12.0, 0.8, -5.2, mapped("stone"));
    addBox(root, 7.2, 3.4, 5.6, 12.0, 3.1, -5.2, mapped("brick"));
    addBox(root, 7.6, 0.12, 6.0, 12.0, 4.9, -5.2, mapped("wood"));
    recessedWindow(root, 5.2, 2.8, 12.0, 2.8, -8.05, 0);
    addBox(root, 7.4, 0.9, 0.05, 12.0, 5.5, -8.1, windowGlass());
    sofa(root, 11.6, 0.55, -5.0, 0, 0xe0c8a4);
    roomLight(root, 12.0, 2.6, -5.2, 0xffcf86, 1.8, 12);
    gardenBed(root, [
      [-8.8, -7.4, 1.15], [-5.2, -7.8, 0.95], [6.2, -7.6, 1.05], [9.6, -6.4, 0.95],
      [-14.6, 1.6, 1.1], [15.4, -0.6, 1.05]
    ]);
    ornamentalTree(root, -15.2, -4.2, 1.25);
    ornamentalTree(root, 16.0, -3.4, 1.15);
    if (!full) {
      perch(root, 0.6, 12.1, -4.6, 1.55);
      return root;
    }
    var pool = addBox(root, 13.6, 0.22, 4.6, -0.6, 0.2, -11.4, waterMaterial());
    pool.name = "reflection-pool";
    addBox(root, 14.6, 0.14, 5.5, -0.6, 0.08, -11.4, mapped("stone"));
    addBox(root, 13.8, 0.08, 0.18, -0.6, 0.3, -9.15, mapped("stone"));
    addBox(root, 13.8, 0.08, 0.18, -0.6, 0.3, -13.65, mapped("stone"));
    var strip;
    for (strip = 0; strip < 3; strip += 1) {
      addBox(root, 11.8, 0.04, 0.08, -0.6, 0.26, -12.6 + strip * 1.2, basic(0x7af6ff, 0.95));
    }
    roomLight(root, -0.6, 0.35, -11.4, 0x5ee7ff, 2.4, 16);
    var paver;
    for (paver = 0; paver < 4; paver += 1) {
      addBox(root, 1.5, 0.08, 0.7, 0.2, 0.08, -7.6 - paver * 0.85, mapped("stone"));
    }
    gardenBed(root, [[-8.6, -11.2, 0.95], [7.4, -11.0, 1.0], [-8.2, -14.6, 0.85], [6.8, -14.8, 0.9]]);
    ornamentalTree(root, -10.4, -13.6, 1.05);
    ornamentalTree(root, 9.2, -13.8, 1.0);
    perch(root, 0.4, 12.15, -4.4, 2.05);
    return root;
  }

  function level1Glass(opacity, roof, warm) {
    var kind = roof === 2 ? "base" : (roof ? "roof" : "wall");
    var key = "level1-frost-" + opacity + "-" + kind + "-" + (warm || 0);
    if (cache[key]) return cache[key];
    var mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uColor: { value: new THREE.Color(roof === 2 ? 0x071624 : (roof ? 0x2a6480 : 0x3a86a6)) },
        uEdge: { value: new THREE.Color(warm ? 0xffd7a4 : 0xc8f4fc) },
        uOpacity: { value: opacity },
        uRoof: { value: roof === 2 ? 2 : (roof ? 1 : 0) },
        uWarm: { value: warm || 0 }
      },
      vertexShader: LEVEL1_FROST_VERT,
      fragmentShader: LEVEL1_FROST_FRAG
    });
    cache[key] = mat;
    return keep(mat);
  }

  function level1DoorGlass() {
    if (cache.level1DoorGlass) return cache.level1DoorGlass;
    var mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      vertexShader: LEVEL1_DOOR_VERT,
      fragmentShader: LEVEL1_DOOR_FRAG
    });
    cache.level1DoorGlass = mat;
    return keep(mat);
  }

  function level1RoofMat() {
    if (cache.level1RoofMat) return cache.level1RoofMat;
    var mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uDeep: { value: new THREE.Color(0x0e3348) },
        uIce: { value: new THREE.Color(0x356f88) },
        uOpacity: { value: 0.7 }
      },
      vertexShader: LEVEL1_FROST_VERT,
      fragmentShader: LEVEL1_ROOF_FRAG
    });
    cache.level1RoofMat = mat;
    return keep(mat);
  }

  function level1BaseMat(opacity) {
    var key = "level1-base-" + opacity;
    if (cache[key]) return cache[key];
    var mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uNavy: { value: new THREE.Color(0x04101c) },
        uIce: { value: new THREE.Color(0x3d7f98) },
        uOpacity: { value: opacity }
      },
      vertexShader: LEVEL1_FROST_VERT,
      fragmentShader: LEVEL1_BASE_FRAG
    });
    cache[key] = mat;
    return keep(mat);
  }

  function level1Slab(parent, w, h, d, x, y, z, opacity, roof) {
    var mesh = addBox(parent, w, h, d, x, y, z, roof ? level1RoofMat() : level1Glass(opacity, false, 0));
    addEdges(parent, mesh, 0xf2fdff, roof ? 0.92 : 0.7);
    return mesh;
  }

  function level1Base(parent, w, h, d, x, y, z, opacity) {
    var mesh = addBox(parent, w, h, d, x, y, z, level1BaseMat(opacity == null ? 0.18 : opacity));
    addEdges(parent, mesh, 0xf4feff, 0.92);
    return mesh;
  }

  function softPane(parent, w, h, x, y, z) {
    level1Slab(parent, w, h, 0.18, x, y, z, 0.4);
  }

  function softWall(parent, o) {
    var g = new THREE.Group();
    g.position.set(o.x, o.base || 0, o.z);
    g.rotation.y = o.rot || 0;
    var L = o.length;
    var H = o.height;
    var doorW = o.door ? 3.05 : 0;
    var doorH = o.door ? 7.35 : 0;
    var doorX = o.door ? 2.55 : 0;
    if (o.door) {
      var left = doorX - doorW / 2 + L / 2;
      var right = L / 2 - (doorX + doorW / 2);
      softPane(g, left, H, -L / 2 + left / 2, H / 2, 0);
      softPane(g, right, H, L / 2 - right / 2, H / 2, 0);
      softPane(g, doorW, H - doorH, doorX, doorH + (H - doorH) / 2, 0);
      var frame = new THREE.MeshBasicMaterial({
        color: 0xf4fbff,
        transparent: true,
        opacity: 0.96
      });
      frame.toneMapped = false;
      frame.userData.keep = true;
      addBox(g, 0.09, doorH + 0.1, 0.12, doorX - doorW / 2, doorH / 2, 0.06, frame);
      addBox(g, 0.09, doorH + 0.1, 0.12, doorX + doorW / 2, doorH / 2, 0.06, frame);
      addBox(g, doorW + 0.09, 0.09, 0.12, doorX, doorH, 0.06, frame);
      addBox(g, doorW + 0.09, 0.07, 0.12, doorX, 0.03, 0.06, frame);
      addBox(g, doorW / 2 - 0.14, doorH - 0.16, 0.035, doorX - doorW / 4, doorH / 2, 0.03, level1DoorGlass());
      addBox(g, doorW / 2 - 0.14, doorH - 0.16, 0.035, doorX + doorW / 4, doorH / 2, 0.03, level1DoorGlass());
      addBox(g, 0.04, doorH - 0.18, 0.06, doorX, doorH / 2, 0.08, frame);
      var recess = new THREE.Mesh(
        new THREE.PlaneGeometry(doorW - 0.35, doorH - 0.4),
        new THREE.MeshBasicMaterial({
          color: 0xffb15a,
          transparent: true,
          opacity: 0.22,
          depthWrite: false,
          side: THREE.DoubleSide
        })
      );
      recess.material.toneMapped = false;
      recess.position.set(doorX, doorH / 2, -1.15);
      g.add(recess);
      var doorLight = new THREE.PointLight(0xffb15a, 6.2, 12, 2);
      doorLight.position.set(doorX, doorH * 0.42, -1.05);
      g.add(doorLight);
    } else {
      softPane(g, L, H, 0, H / 2, 0);
    }
    level1Slab(g, 0.14, H, 0.16, -L / 2, H / 2, 0.02, 0.28);
    level1Slab(g, 0.14, H, 0.16, L / 2, H / 2, 0.02, 0.28);
    parent.add(g);
  }

  function glowSpill(parent, w, d, x, y, z) {
    var canvas = document.createElement("canvas");
    canvas.width = 128;
    canvas.height = 128;
    var ctx = canvas.getContext("2d");
    var grad = ctx.createRadialGradient(64, 36, 6, 64, 64, 62);
    grad.addColorStop(0, "rgba(255, 186, 92, 1)");
    grad.addColorStop(0.4, "rgba(255, 146, 52, 0.48)");
    grad.addColorStop(1, "rgba(255, 140, 48, 0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    var tex = new THREE.CanvasTexture(canvas);
    var mat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    mat.toneMapped = false;
    var mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, d), mat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(x, y, z);
    parent.add(mesh);
  }

  function level1Sofa(parent, x, y, z) {
    var g = new THREE.Group();
    g.position.set(x, y, z);
    g.rotation.y = -0.38;
    var cloth = lambert(0xd5dee4, 0x9aa6ad, 0.1);
    var cushion = lambert(0xf2f6f8, 0xc5d0d6, 0.16);
    addBox(g, 5.4, 0.28, 2.05, 0, 0.3, 0, cloth);
    addBox(g, 5.15, 1.15, 0.26, 0, 1.12, 0.92, cloth);
    addBox(g, 0.28, 0.78, 2.05, -2.62, 0.7, 0, cloth);
    addBox(g, 0.28, 0.78, 2.05, 2.62, 0.7, 0, cloth);
    addBox(g, 1.5, 0.26, 1.48, -1.62, 0.62, -0.14, cushion);
    addBox(g, 1.5, 0.26, 1.48, 0, 0.62, -0.14, cushion);
    addBox(g, 1.5, 0.26, 1.48, 1.62, 0.62, -0.14, cushion);
    addBox(g, 1.42, 0.72, 0.18, -1.62, 1.18, 0.68, cushion);
    addBox(g, 1.42, 0.72, 0.18, 0, 1.18, 0.68, cushion);
    addBox(g, 1.42, 0.72, 0.18, 1.62, 1.18, 0.68, cushion);
    parent.add(g);
  }

  function level1Chair(parent, x, y, z) {
    var g = new THREE.Group();
    g.position.set(x, y, z);
    g.rotation.y = -0.7;
    var cloth = lambert(0xd5dee4, 0x9aa6ad, 0.1);
    var cushion = lambert(0xf2f6f8, 0xc5d0d6, 0.16);
    addBox(g, 2.05, 0.28, 1.8, 0, 0.3, 0, cloth);
    addBox(g, 1.85, 1.05, 0.24, 0, 1.05, 0.78, cloth);
    addBox(g, 0.24, 0.7, 1.75, -0.92, 0.68, 0, cloth);
    addBox(g, 0.24, 0.7, 1.75, 0.92, 0.68, 0, cloth);
    addBox(g, 1.5, 0.24, 1.32, 0, 0.58, -0.08, cushion);
    addBox(g, 1.42, 0.64, 0.16, 0, 1.12, 0.58, cushion);
    parent.add(g);
  }

  function level1Table(parent, x, y, z) {
    var top = lambert(0xe8eef1, 0xb7c2c8, 0.12);
    var side = lambert(0x9aadb6, 0x5c6a72, 0.06);
    addBox(parent, 3.5, 0.14, 1.7, x, y + 0.62, z, top);
    addBox(parent, 3.5, 0.28, 1.7, x, y + 0.42, z, side);
    addBox(parent, 0.16, 0.28, 0.16, x - 1.4, y + 0.14, z - 0.62, side);
    addBox(parent, 0.16, 0.28, 0.16, x + 1.4, y + 0.14, z - 0.62, side);
    addBox(parent, 0.16, 0.28, 0.16, x - 1.4, y + 0.14, z + 0.62, side);
    addBox(parent, 0.16, 0.28, 0.16, x + 1.4, y + 0.14, z + 0.62, side);
  }

  function buildLevel1Home(spec) {
    var root = new THREE.Group();
    var phase = spec.phase || "plinth";
    var walls = spec.walls || 0;
    var W = 16.6;
    var D = 15.2;
    var H = 10.05;
    var base = 1.72;
    var sides = phase === "walls" ? Math.max(1, Math.min(4, walls || 1)) : (phase === "plinth" ? 0 : 4);
    var furnished = phase === "enclosed" || phase === "door" || phase === "starter";
    var entry = phase === "enclosed" || phase === "door" || phase === "starter";
    var roofed = phase === "starter";
    var doorX = 2.55;
    level1Base(root, 26.4, 0.62, 24.6, 0, 0.31, 0.35);
    level1Base(root, 20.2, 1.05, 19.4, 0, 1.16, 0);
    level1Slab(root, 26.4, 0.05, 0.12, 0, 0.64, -11.9, 0.9);
    level1Slab(root, 20.2, 0.05, 0.12, 0, 1.7, -9.64, 0.92);
    if (sides >= 1) softWall(root, { x: 0, z: -D / 2, length: W, height: H, base: base, door: entry, rot: 0 });
    if (sides >= 2) softWall(root, { x: W / 2, z: 0, length: D, height: H, base: base, rot: Math.PI / 2 });
    if (sides >= 3) softWall(root, { x: 0, z: D / 2, length: W, height: H, base: base, rot: Math.PI });
    if (sides >= 4) softWall(root, { x: -W / 2, z: 0, length: D, height: H, base: base, rot: -Math.PI / 2 });
    if (furnished) {
      var floor = new THREE.Mesh(
        new THREE.BoxGeometry(W - 0.4, 0.12, D - 0.4),
        lambert(0x6d7c86, 0x243038, 0.06)
      );
      floor.position.set(0, base + 0.08, 0);
      root.add(floor);
      level1Sofa(root, -1.7, base + 0.14, -2.15);
      level1Table(root, -1.55, base + 0.14, -4.55);
      level1Chair(root, -5.15, base + 0.14, -3.35);
      roomLight(root, -3.2, base + 3.6, -4.4, 0xfff4e4, 2.2, 14);
      roomLight(root, doorX, base + 3.2, -4.2, 0xff9a3c, 1.8, 10);
      roomLight(root, 4.2, base + 5.4, 3.2, 0xbfefff, 1.4, 16);
    }
    if (entry) {
      var landingZ = -D / 2 - 1.35;
      level1Base(root, 6.6, 0.38, 2.5, doorX, base + 0.06, landingZ, 0.48);
      level1Slab(root, 6.6, 0.05, 0.12, doorX, base + 0.28, landingZ - 1.2, 0.94);
      var stepLip = new THREE.MeshBasicMaterial({
        color: 0xe7fbff,
        transparent: true,
        opacity: 1,
        depthWrite: false
      });
      stepLip.toneMapped = false;
      stepLip.userData.keep = true;
      var step;
      var steps = 6;
      var rise = (base - 0.12) / steps;
      for (step = 0; step < steps; step += 1) {
        var top = 0.12 + (step + 1) * rise;
        var prev = top - rise;
        var treadZ = landingZ - 1.45 - (steps - 1 - step) * 0.78;
        level1Base(root, 5.5, 0.16, 0.78, doorX, top - 0.08, treadZ, 0.42);
        level1Base(root, 5.5, rise, 0.12, doorX, (top + prev) / 2, treadZ - 0.34, 0.5);
        addBox(root, 5.5, 0.04, 0.07, doorX, top + 0.03, treadZ - 0.36, stepLip);
      }
      glowSpill(root, 7.2, 4.2, doorX, base + 0.3, landingZ + 0.15);
      glowSpill(root, 5.6, 2.4, doorX, base + 0.08, landingZ - 1.5);
      roomLight(root, doorX, base + 1.4, landingZ, 0xffb15a, 5.2, 11);
    }
    if (roofed) {
      level1Slab(root, W + 1.35, 1.15, D + 1.25, 0, base + H + 0.62, 0, 0.62, true);
      level1Slab(root, W + 1.35, 0.08, 0.16, 0, base + H + 0.08, -(D + 1.25) / 2, 0.9, true);
      var roofLip = new THREE.MeshBasicMaterial({
        color: 0xd8f7ff,
        transparent: true,
        opacity: 0.82,
        depthWrite: false
      });
      roofLip.toneMapped = false;
      roofLip.userData.keep = true;
      addBox(root, W + 1.35, 0.045, 0.07, 0, base + H + 0.06, -(D + 1.25) / 2 - 0.02, roofLip);
      var owl = perch(root, -3.6, base + H + 1.22, -D / 2 + 1.45, 1.42);
      owl.rotation.y = Math.PI + 0.42;
    } else {
      var standing = perch(root, -11.2, 0.5, -0.4, 1.42);
      standing.rotation.y = Math.PI + 0.42;
    }
    return root;
  }

  function makeLevel1RoofPreview() {
    var group = new THREE.Group();
    var slab = new THREE.Mesh(
      new THREE.BoxGeometry(17.95, 1.15, 16.45),
      level1RoofMat()
    );
    group.add(slab);
    var lines = new THREE.LineSegments(
      new THREE.EdgesGeometry(slab.geometry),
      lineMat(0xf2fdff, 0.9)
    );
    group.add(lines);
    return group;
  }

  function createHouse(spec) {
    var phase = (spec && spec.phase) || "plinth";
    var house;
    if ((spec && spec.level === 1) && (phase === "plinth" || phase === "walls" || phase === "enclosed" || phase === "door" || phase === "starter")) {
      house = buildLevel1Home(spec);
    } else if (phase === "dream") house = buildDreamHome(true);
    else if (phase === "wings") house = buildDreamHome(false);
    else if (phase === "wrapped") {
      house = buildCladHome(spec || { phase: phase });
    } else if (phase === "expand" || phase === "upstairs" || phase === "twostory") {
      house = buildGlassHome(spec || { phase: phase });
    } else {
      house = buildStarter(spec || { phase: phase, walls: 0 });
    }
    house.name = "owl-house";
    return house;
  }

  function fillSwatch(canvas, style) {
    var painter = PAINT[style];
    if (!canvas || !painter) return;
    var ctx = canvas.getContext("2d");
    painter(ctx, canvas.width, canvas.height);
  }

  function tick(root, now, reduced) {
    if (!root) return;
    var owl = root.getObjectByName("glass-owl");
    if (owl && !reduced) {
      var base = owl.userData.baseY || owl.position.y;
      owl.position.y = base + Math.sin(now / 700) * 0.07;
    }
    var pool = root.getObjectByName("reflection-pool");
    if (pool && pool.material && pool.material.uniforms && pool.material.uniforms.uTime) {
      pool.material.uniforms.uTime.value = reduced ? 0 : now / 1000;
    }
  }

  global.OwlArchitect = {
    createHouse: createHouse,
    makeLevel1RoofPreview: makeLevel1RoofPreview,
    makeOwl: makeOwl,
    whenOwlReady: whenOwlReady,
    fillSwatch: fillSwatch,
    tick: tick
  };
})(window);
