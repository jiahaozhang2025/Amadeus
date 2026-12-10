// Local patch: in-app puppet built from the desktop SpriteForge art.
//
// One sharp idle frame is warped on the GPU by three weight maps (head follow,
// hair swing, torso breath) and composited with eye/mouth patches cut from the
// other clips (tools/local/build_puppet.py). Every display frame is computed, so
// motion is continuous instead of a fixed set of drawn frames.
(function (root) {
  "use strict";

  const VERTEX = `
    precision highp float;
    attribute vec2 aVertexPosition;
    attribute vec2 aUvs;
    uniform mat3 translationMatrix;
    uniform mat3 projectionMatrix;
    varying vec2 vUv;
    void main() {
      vUv = aUvs;
      gl_Position = vec4((projectionMatrix * translationMatrix * vec3(aVertexPosition, 1.0)).xy, 0.0, 1.0);
    }`;

  const FRAGMENT = `
    precision highp float;
    varying vec2 vUv;
    uniform sampler2D uBase;
    uniform sampler2D uParts;
    uniform sampler2D uWeights;
    uniform vec2 uCanvas;
    uniform vec2 uAtlas;
    uniform vec4 uEyesRect;
    uniform vec4 uMouthRect;
    uniform vec4 uFaceRect;
    uniform vec4 uFaceLayers;   // atlasY A, weight A, atlasY B, weight B (expressions)
    uniform vec4 uEyeLayers;    // atlasY A, weight A, atlasY B, weight B
    uniform vec4 uMouthLayers;  // atlasY A, weight A, atlasY B, weight B
    uniform vec2 uPivot;
    uniform float uHeadAngle;   // radians
    uniform vec2 uHeadShift;    // px
    uniform vec2 uSwingL;       // px
    uniform vec2 uSwingR;       // px
    uniform float uBreath;      // px
    uniform float uShowWeights;
    // Scanline reveal (gesture switches): while uRevealing, this layer shows the
    // bands the reveal has reached (uReveal 0..1); uRevealInvert shows the
    // complement, so two layers swap pixel for pixel.
    uniform float uReveal;
    uniform float uRevealInvert;
    uniform float uRevealing;
    uniform vec3 uGlow;

    float hash(vec2 q) { return fract(sin(dot(q, vec2(127.1, 311.7))) * 43758.5453); }

    // How far the incoming picture has arrived at canvas point p (0..1): 7 px
    // bands, roughly top to bottom, each with its own random delay.
    float reveal(vec2 p) {
      float n = 0.6 * p.y / uCanvas.y + 0.4 * hash(vec2(floor(p.y / 7.0), 3.0)), w = 0.02;
      return smoothstep(n - w, n + w, uReveal * (1.0 + 2.0 * w) - w);
    }

    vec4 layer(vec4 c, vec2 src, vec4 rect, float atlasY, float w) {
      if (w <= 0.0) return c;
      vec2 local = src - rect.xy;
      vec2 size = rect.zw - rect.xy;
      if (local.x < 0.0 || local.y < 0.0 || local.x >= size.x || local.y >= size.y) return c;
      vec4 p = texture2D(uParts, (local + vec2(0.0, atlasY)) / uAtlas);
      return p * w + c * (1.0 - p.a * w);   // premultiplied over
    }

    void main() {
      vec2 p = vUv * uCanvas;
      vec4 w = texture2D(uWeights, vUv);
      float s = sin(uHeadAngle), c = cos(uHeadAngle);
      vec2 rel = p - uPivot;
      vec2 head = vec2(c * rel.x - s * rel.y, s * rel.x + c * rel.y) + uPivot - p + uHeadShift;
      float side = smoothstep(uPivot.x - 30.0, uPivot.x + 30.0, p.x);
      vec2 swing = mix(uSwingL, uSwingR, side);
      vec2 d = w.r * head + w.g * swing + vec2(0.0, -uBreath * w.b);
      vec2 src = p - d;
      vec4 col = texture2D(uBase, src / uCanvas);
      if (src.x < 0.0 || src.y < 0.0 || src.x > uCanvas.x || src.y > uCanvas.y) col = vec4(0.0);
      col = layer(col, src, uFaceRect, uFaceLayers.x, uFaceLayers.y);
      col = layer(col, src, uFaceRect, uFaceLayers.z, uFaceLayers.w);
      col = layer(col, src, uEyesRect, uEyeLayers.x, uEyeLayers.y);
      col = layer(col, src, uEyesRect, uEyeLayers.z, uEyeLayers.w);
      col = layer(col, src, uMouthRect, uMouthLayers.x, uMouthLayers.y);
      col = layer(col, src, uMouthRect, uMouthLayers.z, uMouthLayers.w);
      if (uShowWeights > 0.5) col = vec4(mix(col.rgb, vec3(w.r * 0.5, w.g, 0.0), 0.55 * col.a), col.a);
      if (uRevealing > 0.5) {
        float m = reveal(p);
        float shown = uRevealInvert > 0.5 ? 1.0 - m : m;
        float edge = 4.0 * m * (1.0 - m);
        vec4 drawn = col;
        col = drawn * shown;
        if (uRevealInvert < 0.5) col.rgb += uGlow * edge * drawn.a * 0.35;  // thin light on the arriving edge
      }
      gl_FragColor = col;
    }`;

  // Smooth, non-repeating wobble from a few incommensurate sines (-1..1).
  function wobble(t, seed) {
    return (Math.sin(t * 0.61 + seed) * 0.5 + Math.sin(t * 1.13 + seed * 2.3) * 0.3
      + Math.sin(t * 0.27 + seed * 4.1) * 0.2);
  }

  class Spring {
    constructor(stiffness, damping) { this.k = stiffness; this.c = damping; this.x = 0; this.v = 0; }
    step(target, dt) {
      const a = this.k * (target - this.x) - this.c * this.v;
      this.v += a * dt; this.x += this.v * dt;
      return this.x;
    }
  }

  class KurisuPuppet {
    constructor(PIXI) {
      this.PIXI = PIXI;
      this.view = null;
      this.time = 0;
      // Inputs
      this.mouthTarget = 0;   // 0..1 voice level
      this.speaking = false;
      this.smile = 0;         // 0..1 target
      this.eyesClosed = false; // hold the closed-eye drawing (closed-eye expressions)
      this.face = "";          // expression face: angry, sad, shy, surprise or "" (neutral)
      this.motion = 1;        // overall motion amount
      this.hairAmount = 1;
      this.lipSpeed = 1;
      this.showWeights = false;
      // State
      this._mouth = 0;
      this._smile = 0;
      this._faceWeights = {};
      this._blink = { next: 1.5, phase: -1, second: false };
      this._springL = new Spring(26, 3.2);
      this._springR = new Spring(22, 2.8);
      this._springLY = new Spring(30, 4);
      this._springRY = new Spring(30, 4);
      this._nod = new Spring(60, 9);
      this._energy = 0;
      this._layers = [];
    }

    async load(basePath) {
      const PIXI = this.PIXI;
      const base = basePath.replace(/\/?$/, "/");
      const meta = await (await fetch(base + "puppet.json", { cache: "no-store" })).json();
      const [baseTex, partsTex, weightsTex] = await Promise.all(
        ["base.png", "parts.png", "weights.png"].map(name => PIXI.Assets.load(
          base + name + (meta.version ? "?v=" + meta.version : ""))));
      this.meta = meta;
      const [W, H] = meta.canvas;
      const geometry = new PIXI.Geometry()
        .addAttribute("aVertexPosition", [0, 0, W, 0, W, H, 0, H], 2)
        .addAttribute("aUvs", [0, 0, 1, 0, 1, 1, 0, 1], 2)
        .addIndex([0, 1, 2, 0, 2, 3]);
      this.uniforms = {
        uBase: baseTex, uParts: partsTex, uWeights: weightsTex,
        uCanvas: new Float32Array([W, H]),
        uAtlas: new Float32Array(meta.atlas),
        uEyesRect: new Float32Array(meta.eyesRect),
        uMouthRect: new Float32Array(meta.mouthRect),
        uFaceRect: new Float32Array(meta.faceRect || [0, 0, 0, 0]),
        uFaceLayers: new Float32Array([0, 0, 0, 0]),
        uEyeLayers: new Float32Array([0, 0, 0, 0]),
        uMouthLayers: new Float32Array([0, 0, 0, 0]),
        uPivot: new Float32Array(meta.neckPivot),
        uHeadAngle: 0, uHeadShift: new Float32Array([0, 0]),
        uSwingL: new Float32Array([0, 0]), uSwingR: new Float32Array([0, 0]),
        uBreath: 0, uShowWeights: 0,
        uReveal: 1, uRevealInvert: 0, uRevealing: 0, uGlow: new Float32Array([0.85, 0.66, 0.23]),
      };
      const shader = PIXI.Shader.from(VERTEX, FRAGMENT, this.uniforms);
      for (const texture of [baseTex, partsTex]) {
        // The app usually draws her smaller than the art; mipmaps keep lines clean.
        texture.baseTexture.mipmap = PIXI.MIPMAP_MODES.ON;
        texture.baseTexture.update();
      }
      this.view = new PIXI.Mesh(geometry, shader);
      this.width = W; this.height = H;
      return this;
    }

    /**
     * Another picture (same canvas size) drawn with this puppet's body motion:
     * breath, head drift and hair sway, without the face patches. Used for
     * gesture clips so she keeps breathing while a clip plays.
     */
    makeLayer(texture) {
      const u = { ...this.uniforms, uBase: texture,
        uFaceLayers: new Float32Array(4), uEyeLayers: new Float32Array(4), uMouthLayers: new Float32Array(4) };
      this._layers.push(u);
      return new this.PIXI.Mesh(this.view.geometry, this.PIXI.Shader.from(VERTEX, FRAGMENT, u));
    }

    /** Momentum carried in from a drawn movement: hair keeps swinging (px/s), head settles (px/s). */
    kick(hairVelocity, nodVelocity = 0) {
      this._springL.v += hairVelocity; this._springR.v += hairVelocity * 0.85;
      this._nod.v += nodVelocity;
    }

    /** Map an app expression label (clip label or semantic intent) to the drawn states. */
    setIntent(label) {
      const text = String(label || "").toLowerCase();
      const FACES = [["angry", /angry|mad|furious|annoy/], ["sad", /sad|disappoint|sorrow|depress|gloom/],
        ["shy", /shy|embarrass|blush/], ["surprise", /surpris|shock|astonish/]];
      const face = FACES.find(([, pattern]) => pattern.test(text));
      this.face = face && this.meta?.faces?.[face[0]] ? face[0] : "";
      this.smile = !this.face && /smile|happy|joy|laugh|glad/.test(text) ? 1 : 0;
      this.eyesClosed = /closed_eye/.test(text);
    }

    blink() { if (this._blink.phase < 0) this._blink.phase = 0; }

    // Blink timeline (seconds): open -> half -> closed -> half -> open.
    _blinkLayers(dt) {
      const b = this._blink;
      if (b.phase < 0) {
        b.next -= dt;
        if (b.next > 0 || this._smile >= 0.5) return null;
        b.phase = 0;
      }
      b.phase += dt;
      const t = b.phase, E = this.meta.eyes;
      if (t < 0.045) return [E.half.atlasY, 1, 0, 0];
      if (t < 0.115) return [E.closed.atlasY, 1, 0, 0];
      if (t < 0.17) return [E.half.atlasY, 1, 0, 0];
      b.phase = -1;
      // Sometimes a quick second blink follows; otherwise wait 1.8-6 s.
      if (!b.second && Math.random() < 0.18) { b.second = true; b.next = 0.12; }
      else { b.second = false; b.next = 1.8 + Math.random() * 4.2; }
      return null;
    }
    // Crossfade expression faces: the chosen one eases in while others ease out.
    _faceLayers(dt) {
      const faces = this.meta.faces || {};
      const k = Math.min(1, 7 * dt);
      for (const name of Object.keys(faces)) {
        const w = this._faceWeights[name] || 0;
        this._faceWeights[name] = w + ((name === this.face ? 1 : 0) - w) * k;
      }
      const active = Object.entries(this._faceWeights).filter(([, w]) => w > 0.01)
        .sort((a, b) => a[1] - b[1]).slice(-2);
      const out = [0, 0, 0, 0];
      active.forEach(([name, w], i) => { out[i * 2] = faces[name].atlasY; out[i * 2 + 1] = w; });
      return out;
    }

    _mouthLayers(value) {
      const shapes = this.meta.mouth;
      if (value < 0.03) return [0, 0, 0, 0];
      let i = 0;
      while (i < shapes.length - 2 && shapes[i + 1].openness < value) i++;
      const a = shapes[i], b = shapes[i + 1];
      const t = Math.min(1, Math.max(0, (value - a.openness) / (b.openness - a.openness)));
      const fadeIn = Math.min(1, value / 0.12);
      // Crossfade the two nearest drawn shapes; the lower one is drawn opaque underneath.
      return [a.atlasY, fadeIn, b.atlasY, t * fadeIn];
    }

    update(dtSeconds) {
      if (!this.view) return;
      const dt = Math.min(0.05, Math.max(0, dtSeconds));
      this.time += dt;
      const t = this.time, m = this.motion, u = this.uniforms;

      // Voice: fast attack, slower release; also a slow "energy" for nods.
      const target = this.speaking ? this.mouthTarget : 0;
      // Rates per second, scaled by lipSpeed (1 = default; lower = lazier lips).
      const rate = (target > this._mouth ? 13 : 7) * this.lipSpeed;
      this._mouth += (target - this._mouth) * Math.min(1, rate * dt);
      this._energy += (target - this._energy) * Math.min(1, 3 * dt);
      this._smile += (this.smile - this._smile) * Math.min(1, 6 * dt);

      // Head: idle drift, plus small nods that follow speech emphasis.
      const nod = this._nod.step(this.speaking ? (this._mouth - this._energy) * 6 : 0, dt);
      const angle = (0.9 * wobble(t * 0.55, 1.7) + (this.speaking ? 0.5 * wobble(t * 1.6, 5.2) : 0)) * m;
      const shiftX = 2.2 * wobble(t * 0.45, 3.1) * m;
      const shiftY = (0.8 * wobble(t * 0.5, 8.3) + nod) * m;
      u.uHeadAngle = angle * Math.PI / 180;
      u.uHeadShift[0] = shiftX; u.uHeadShift[1] = shiftY;

      // Breath: slow rise of the upper body.
      u.uBreath = 1.6 * m * (0.5 - 0.5 * Math.cos(t * 2 * Math.PI / 4.3));

      // Hair: springs lag behind where the head carries the hair tips.
      const tipLever = 260; // px from the neck pivot to the hair tips
      const carried = shiftX + Math.sin(u.uHeadAngle) * tipLever;
      const breeze = 1.2 * wobble(t * 0.8, 11.0);
      const h = this.hairAmount * m;
      u.uSwingL[0] = (this._springL.step(carried + breeze, dt) - carried) * h;
      u.uSwingR[0] = (this._springR.step(carried + breeze * 0.8, dt) - carried) * h;
      u.uSwingL[1] = (this._springLY.step(shiftY, dt) - shiftY) * h;
      u.uSwingR[1] = (this._springRY.step(shiftY, dt) - shiftY) * h;

      // Eyes: smile overrides blinking; otherwise blink on a random timer.
      const blink = this._blinkLayers(dt);
      const E = this.meta.eyes;
      if (this.eyesClosed) {
        u.uEyeLayers.set([E.closed.atlasY, 1, 0, 0]);
      } else if (this._smile > 0.02) {
        u.uEyeLayers.set([E.smile.atlasY, this._smile, 0, 0]);
      } else if (blink) {
        u.uEyeLayers.set(blink);
      } else {
        u.uEyeLayers.set([0, 0, 0, 0]);
      }
      u.uMouthLayers.set(this._mouthLayers(this._mouth));
      u.uFaceLayers.set(this._faceLayers(dt));
      u.uShowWeights = this.showWeights ? 1 : 0;
      // Layers share the motion arrays; copy the scalar ones.
      for (const layer of this._layers) { layer.uHeadAngle = u.uHeadAngle; layer.uBreath = u.uBreath; }
    }
  }

  root.KurisuPuppet = KurisuPuppet;
})(typeof window !== "undefined" ? window : globalThis);
