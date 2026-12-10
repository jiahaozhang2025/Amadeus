// Local patch (2026-12-06): gesture clips for the in-app puppet.
//
// The puppet draws one body pose. For poses it cannot draw (hand to chin, arms
// crossed, looking aside in the wind) this plays the SpriteForge clip. Modes
// (2026-12-08, the user keeps all three; continuous is the default):
//   "cut"        - the original design: the entry clip plays forward over the
//                  puppet, the gesture loops, and when it ends the puppet simply
//                  reappears.
//   "instant"    - no movement between poses: a 0.9 s scanline reveal (drawn in
//                  the puppet shader) swaps the puppet and the gesture loop, both ways.
//   "continuous" - in development: puppet -> morph bridge -> entry clip -> loop
//                  -> entry clip reversed -> bridge back -> puppet, with her hair
//                  carrying on after the turn back.
// Both draw the clip with the puppet's breath/head/hair motion (puppet.makeLayer),
// skip the still frames at the ends of entry clips, and hold one shut-mouth frame
// while she is silent.
// Frames: tools/local/build_puppet_gestures.py -> assets/puppet/kurisu/gestures/.
(function (root) {
  "use strict";

  const LOOKAHEAD = 14;        // decoded frames kept ahead of the playhead (~3 MB each)
  const FADE_S = 0.9;          // instant mode: length of the scanline reveal between puppet and pose
  const URGENT_SPEED = 1.5;    // reverse speed when speech interrupts an idle glance
  // Momentum after the reversed entry clip hands back (the drawn return stops dead): hair px/s, head px/s.
  const FOLLOW_THROUGH = { aside: [55, 0], thinking: [0, 10], serious: [10, 8] };
  // Same words kurisu_puppet.js turns into a face; an idle glance waits for a neutral face.
  const FACE_WORDS = /angry|mad|furious|annoy|sad|disappoint|sorrow|depress|gloom|shy|embarrass|blush|surpris|shock|astonish|smile|happy|joy|laugh|glad|closed_eye/i;

  class PuppetGestures {
    constructor(PIXI, puppet, parent, options = {}) {
      this.PIXI = PIXI;
      this.puppet = puppet;
      this.canvas = document.createElement("canvas");
      this.canvas.width = puppet.width; this.canvas.height = puppet.height;
      this.ctx = this.canvas.getContext("2d");
      this.texture = PIXI.Texture.from(this.canvas);
      this.texture.baseTexture.mipmap = PIXI.MIPMAP_MODES.ON;  // drawn smaller than the art, like the puppet
      this.mode = ["cut", "instant"].includes(options.mode) ? options.mode : "continuous";
      this.sprite = puppet.makeLayer(this.texture);
      this.sprite.visible = false;
      parent.addChild(this.sprite);
      this.data = null;
      this.idleGestures = true;
      // puppet | settle | fade (instant only) | bridge | entry | loop | reverse | unbridge (continuous only)
      this.state = "puppet";
      this.gesture = null;
      this.want = null;          // gesture the app asks for (null = none)
      this.intentText = "normal";
      this._appliedIntent = null;
      this._pos = 0; this._clock = 0;
      this._wantBack = false;
      this._asideUntil = 0;
      this._asideAt = this._nextAsideDelay();
      this._time = 0;
      this._blobs = {};
      this._bitmaps = new Map();  // "clip/file" -> { promise, bitmap }
      this._drawn = "";
    }

    async load(basePath) {
      this.base = basePath.replace(/\/?$/, "/") + "gestures/";
      this.data = await (await fetch(this.base + "gestures.json", { cache: "no-store" })).json();
      this.want = this._gestureFor(this.intentText);
      // Compressed frames are small; fetch them in the background so a gesture starts at once.
      setTimeout(() => Object.keys(this.data.clips).forEach(clip => this._fetchClip(clip)), 3000);
      return this;
    }

    /** App intent (resolved clip label + semantic label). Gesture entry labels start a gesture. */
    setIntent(text) {
      this.intentText = String(text || "normal");
      this.want = this._gestureFor(this.intentText);
      this._appliedIntent = null;
    }

    release() { this.setIntent("normal"); }

    get active() { return this.state !== "puppet"; }

    _gestureFor(text) {
      if (!this.data) return null;
      const label = text.trim().split(/\s+/)[0];
      for (const [name, g] of Object.entries(this.data.gestures)) {
        if (name !== "aside" && (label === g.entry || label === g.loop)) return name;
      }
      return null;
    }

    _nextAsideDelay() { return 70 + Math.random() * 110; }  // seconds of idle between glances aside

    update(dtSeconds, speaking, mouth) {
      const dt = Math.min(0.1, Math.max(0, dtSeconds));
      this._time += dt;
      const p = this.puppet;
      const inPuppet = this.state === "puppet";

      // Puppet inputs: the face and mouth rest while a clip draws (the body
      // motion keeps running; the clip layer shares it).
      p.speaking = inPuppet && speaking;
      p.mouthTarget = p.speaking ? mouth : 0;
      const intent = inPuppet ? this.intentText : "normal";
      if (intent !== this._appliedIntent) { p.setIntent(intent); this._appliedIntent = intent; }
      if (!inPuppet) p._blink.next = Math.max(p._blink.next, 1.2);

      // Keep the clip layer exactly over the puppet.
      this.sprite.position.copyFrom(p.view.position);
      this.sprite.scale.copyFrom(p.view.scale);
      this.sprite.pivot.copyFrom(p.view.pivot);

      if (!this.data) return;
      const g = this.gesture && this.data.gestures[this.gesture];

      if (this.state === "puppet") {
        const idle = !speaking && !this.want && !FACE_WORDS.test(this.intentText);
        if (this.want) this._start(this.want);
        else if (this.idleGestures && idle && this._time > this._asideAt) this._start("aside");
        if (!idle) this._asideAt = Math.max(this._asideAt, this._time + 20);
        return;
      }

      // Leave when the app no longer asks for this gesture (an idle glance also
      // ends when she talks, gets an intent, or after its time).
      if (this.gesture === "aside") {
        // Speech or a new intent cuts an idle glance short: turn back quickly.
        if (speaking || this.want || FACE_WORDS.test(this.intentText)) this._wantBack = this._urgent = true;
        else if (this._time > this._asideUntil) this._wantBack = true;
      } else if (this.want !== this.gesture) this._wantBack = true;

      if (this._wantBack && this.mode === "cut") { this._finish(); return; }  // the puppet simply reappears
      if (this.mode === "instant") { this._instant(g, dt, speaking); this._prefetch(g); return; }

      if (this.state === "settle") {
        this._clock += dt;
        const rest = this.mode === "cut" || p._mouth < 0.03 && p._blink.phase < 0 && p._smile < 0.02
          && Object.values(p._faceWeights).every(w => w < 0.02);
        if (this._wantBack) { this._finish(); return; }
        const [first] = this._span(g);
        const bridged = this._bridged(g);
        if ((rest || this._clock > 0.6) && this._ready(g.entry, first) && (!bridged || this._ready(g.bridge, 0))) {
          this._pos = bridged ? 0 : first; this._clock = 0;
          // The bridge starts on the puppet's own drawing and motion: an exact handoff, no blend.
          this.state = bridged ? "bridge" : "entry";
          this._draw(bridged ? g.bridge : g.entry, this._pos); this._show(true);
        }
      } else if (this.state === "bridge" && this._wantBack) {
        this.state = "unbridge";
      } else if (this.state === "bridge") {
        this._advance(g.bridge, dt, 1, [0, this._bridgeEnd(g)], () => { this.state = "entry"; this._pos = this._span(g)[0]; });
        this._draw(this.state === "bridge" ? g.bridge : g.entry, this._pos);
      } else if (this.state === "entry" && this._wantBack) {
        this.state = "reverse";  // turn around where she is
      } else if (this.state === "entry") {
        const c = this.data.clips[g.entry];
        this._advance(g.entry, dt, 1, this._span(g), () => { this.state = "loop"; this._pos = 0; });
        if (this.state === "loop") this._draw(g.loop, 0);
        else this._draw(g.entry, Math.min(this._pos, c.seq.length - 1));
      } else if (this.state === "loop") {
        this._loop(g, dt, speaking);
        if (this._wantBack && g.exitScores[this._pos] <= Math.min(...g.exitScores) + (this._urgent ? 3 : 1)) {
          this.state = "reverse"; this._pos = this._span(g)[1]; this._clock = 0;
          this._draw(g.entry, this._pos);
        }
      } else if (this.state === "reverse") {
        this._advance(g.entry, dt * (this._urgent ? URGENT_SPEED : 1), -1, this._span(g), () => {
          this.state = "unbridge"; this._pos = this._bridgeEnd(g);
        });
        this._draw(this.state === "reverse" ? g.entry : g.bridge, this._pos);
      } else if (this.state === "unbridge") {
        this._advance(g.bridge, dt, -1, [0, this._bridgeEnd(g)], () => {
          // The drawn return stops dead; let her hair and head carry the movement on.
          this.puppet.kick(...(FOLLOW_THROUGH[this.gesture] || [0, 0]));
          this._finish();
        });
        if (this.state === "unbridge") this._draw(g.bridge, this._pos);
      }
      this._prefetch(g);
    }

    // Instant mode: settle -> reveal the pose -> loop -> reveal the puppet -> puppet.
    _instant(g, dt, speaking) {
      if (this.state === "settle") {
        if (this._wantBack) { this._finish(); return; }
        if (!this._ready(g.loop, 0)) return;
        this.state = "fade"; this._fade = { t: 0, dir: 1 }; this._pos = 0; this._clock = 0;
        this._draw(g.loop, 0);
      }
      if (this.state === "loop" && this._wantBack) { this.state = "fade"; this._fade = { t: 1, dir: -1 }; }
      this._loop(g, dt, speaking);
      if (this.state !== "fade") return;
      const f = this._fade;
      if (this._wantBack) f.dir = -1;
      f.t = Math.min(1, Math.max(0, f.t + f.dir * dt / FADE_S));
      this.puppet.view.visible = this.sprite.visible = true;
      this._reveal(f.t);  // linear: the pattern itself spreads the change over the whole fade
      if (f.t >= 1 || f.t <= 0) {
        this._reveal(null);
        if (f.t >= 1) { this.state = "loop"; this._show(true); } else this._finish();
      }
    }

    // Both layers draw the same pattern: the pose where it has arrived, the puppet everywhere else.
    _reveal(progress) {
      for (const [u, invert] of [[this.puppet.uniforms, 1], [this.sprite.shader.uniforms, 0]]) {
        u.uRevealing = progress === null ? 0 : 1; u.uReveal = progress ?? 1; u.uRevealInvert = invert;
      }
    }

    _start(name) {
      this.gesture = name; this.state = "settle"; this._clock = 0; this._wantBack = false; this._urgent = false;
      if (name === "aside") this._asideUntil = this._time + 8 + Math.random() * 6;
      const g = this.data.gestures[name];
      this._fetchClip(g.entry); this._fetchClip(g.loop);
      if (this._bridged(g)) this._fetchClip(g.bridge);
      if (this.mode === "instant") this._request(g.loop, 0);
    }

    // Seq positions of the entry clip that are played (the still ends are skipped).
    _span(g) {
      const last = this.data.clips[g.entry].seq.length - 1;
      return g.span || [0, last];
    }

    _bridged(g) { return this.mode === "continuous" && !!g.bridge; }
    _bridgeEnd(g) { return this.data.clips[g.bridge].seq.length - 1; }

    _finish() {
      this.state = "puppet"; this.gesture = null; this._wantBack = false;
      this._show(false);
      this._asideAt = this._time + this._nextAsideDelay();
      this._evict(new Set());
    }

    // Play forward (dir 1) or backward (dir -1) through a clip; waits for frames that are still decoding.
    _advance(clip, dt, dir, [first, last], onEnd) {
      const c = this.data.clips[clip];
      this._clock += dt * 1000;
      while (this._clock >= c.frameMs) {
        const next = this._pos + dir;
        if (next < first || next > last) { this._clock = 0; onEnd(); return; }
        if (!this._ready(clip, next)) { this._clock = Math.min(this._clock, c.frameMs); return; }
        this._clock -= c.frameMs; this._pos = next;
      }
    }

    // Talking: the loop plays as drawn. Silent: finish the phrase, then hold a
    // frame whose mouth is drawn shut (the shared body motion keeps her alive).
    _loop(g, dt, speaking) {
      const c = this.data.clips[g.loop];
      const [lo, hi] = g.silentRun;
      const silent = !speaking && hi < c.seq.length - 1;
      this._clock += dt * 1000;
      while (this._clock >= c.frameMs) {
        if (silent && this._pos >= lo && this._pos <= hi) { this._clock = 0; break; }
        const next = (this._pos + 1) % c.seq.length;
        if (!this._ready(g.loop, next)) { this._clock = Math.min(this._clock, c.frameMs); break; }
        this._clock -= c.frameMs; this._pos = next;
      }
      this._draw(g.loop, this._pos);
    }

    _show(clip) {
      this.puppet.view.visible = !clip;
      this.sprite.visible = clip;
    }

    // ---- frames ----

    _fetchClip(clip) {
      if (!this._blobs[clip]) {
        const c = this.data.clips[clip];
        this._blobs[clip] = Array.from({ length: c.files }, (_, i) =>
          fetch(this.base + clip + "/" + String(i).padStart(3, "0") + ".webp").then(r => r.blob()));
      }
      return this._blobs[clip];
    }

    _request(clip, position) {
      const file = this.data.clips[clip].seq[position];
      const key = clip + "/" + file;
      let entry = this._bitmaps.get(key);
      if (!entry) {
        entry = { bitmap: null, closed: false };
        entry.promise = this._fetchClip(clip)[file].then(blob => createImageBitmap(blob)).then(bitmap => {
          if (entry.closed) bitmap.close(); else entry.bitmap = bitmap;
        }).catch(error => console.warn("[PuppetGestures] frame failed", key, error));
        this._bitmaps.set(key, entry);
      }
      return entry;
    }

    _ready(clip, position) { return !!this._request(clip, position).bitmap; }

    _draw(clip, position) {
      const entry = this._request(clip, position);
      const key = clip + "/" + this.data.clips[clip].seq[position];
      if (!entry.bitmap || key === this._drawn) return;
      this._drawn = key;
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      this.ctx.drawImage(entry.bitmap, 0, 0);
      this.texture.update();
    }

    // Decode the frames the playhead will need next; free the rest.
    _prefetch(g) {
      if (!g) return;
      const keep = new Set();
      const want = (clip, position) => {
        const c = this.data.clips[clip];
        if (position < 0 || position >= c.seq.length) return;
        this._request(clip, position); keep.add(clip + "/" + c.seq[position]);
      };
      const loopLen = this.data.clips[g.loop].seq.length;
      const [first, last] = this._span(g);
      const nearBase = ["settle", "bridge", "unbridge"].includes(this.state)
        || (this.state === "reverse" && this._pos - first < LOOKAHEAD);
      if (this._bridged(g) && nearBase) for (let i = 0; i <= this._bridgeEnd(g); i++) want(g.bridge, i);
      const instant = this.mode === "instant";
      if (!instant && (this.state === "settle" || this.state === "bridge")) for (let i = 0; i < LOOKAHEAD; i++) want(g.entry, first + i);
      if (this.state === "entry") {
        for (let i = 0; i < LOOKAHEAD; i++) want(g.entry, this._pos + i);
        for (let i = 0; i < Math.max(0, this._pos + LOOKAHEAD - (last + 1)); i++) want(g.loop, i);
      }
      if (this.state === "loop" || (instant && (this.state === "settle" || this.state === "fade"))) {
        for (let i = 0; i < LOOKAHEAD; i++) want(g.loop, (this._pos + i) % loopLen);
        const [lo, hi] = g.silentRun || [0, 0];
        if (hi < loopLen - 1) for (let i = lo; i <= hi; i++) want(g.loop, i);
        if (this._wantBack && !instant) for (let i = 0; i < LOOKAHEAD; i++) want(g.entry, last - i);
      }
      if (this.state === "reverse") for (let i = 0; i < LOOKAHEAD; i++) want(g.entry, this._pos - i);
      this._evict(keep);
    }

    _evict(keep) {
      for (const [key, entry] of this._bitmaps) {
        if (keep.has(key) || key === this._drawn) continue;
        entry.closed = true;
        entry.bitmap?.close();
        this._bitmaps.delete(key);
      }
    }
  }

  root.PuppetGestures = PuppetGestures;
})(typeof window !== "undefined" ? window : globalThis);
