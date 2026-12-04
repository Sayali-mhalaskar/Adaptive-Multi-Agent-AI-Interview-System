/*
 * Facial-expression tracking for the interview page.
 *
 * Everything runs in the browser. The webcam video is never uploaded: for each
 * answer the page sends only a small numeric summary (frame counts + mean
 * expression probabilities) which the server turns into an "expression
 * confidence" score (app/face_confidence.py).
 *
 * PLUGGING IN YOUR FACE MODEL
 * ---------------------------
 * A model is an "adapter": an object with
 *     name:   string
 *     load():   Promise                       // load weights once
 *     detect(videoEl): Promise<null | { expressions: {neutral, happy, sad, angry,
 *                                                     fearful, disgusted, surprised} }>
 * `detect` returns null when no face is visible. Expression values are
 * probabilities (any positive scale; the server re-normalises). Common aliases
 * (happiness, fear, anger, calm ...) are mapped automatically by normalize().
 *
 * Built in: "face-api"  (face-api.js: TinyFaceDetector + FaceExpressionNet).
 *   Put these files in app/static/face/ :
 *     face-api.min.js
 *     models/tiny_face_detector_model-weights_manifest.json (+ shard)
 *     models/face_expression_model-weights_manifest.json    (+ shard)
 *
 * Any other model: register it before the interview starts, e.g.
 *     FaceExpression.register("mine", { name: "mine", load: async () => {...},
 *                                       detect: async (video) => ({expressions: {...}}) });
 *     FaceExpression.use("mine");
 */
(function () {
    const EXPR = ["neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"];
    const ALIASES = {
        happiness: "happy", joy: "happy", smile: "happy",
        sadness: "sad", anger: "angry", fear: "fearful", scared: "fearful",
        disgust: "disgusted", surprise: "surprised", calm: "neutral",
    };
    const BASE = "/static/face/";
    const adapters = {};
    let current = "face-api";

    function normalize(raw) {
        const out = {}; EXPR.forEach(k => out[k] = 0);
        for (const [k, v] of Object.entries(raw || {})) {
            const key = EXPR.includes(k) ? k : ALIASES[String(k).toLowerCase()];
            const n = Number(v);
            if (key && isFinite(n) && n > 0) out[key] += n;
        }
        return out;
    }

    function loadScript(src) {
        return new Promise((resolve, reject) => {
            const s = document.createElement("script");
            s.src = src; s.onload = resolve; s.onerror = () => reject(new Error("Could not load " + src));
            document.head.appendChild(s);
        });
    }

    // ---- built-in adapter: face-api.js ------------------------------------------------
    adapters["face-api"] = {
        name: "face-api",
        async load() {
            if (!window.faceapi) await loadScript(BASE + "face-api.min.js");
            await faceapi.nets.tinyFaceDetector.loadFromUri(BASE + "models");
            await faceapi.nets.faceExpressionNet.loadFromUri(BASE + "models");
        },
        async detect(video) {
            const r = await faceapi
                .detectSingleFace(video, new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.5 }))
                .withFaceExpressions();
            return r ? { expressions: r.expressions } : null;
        },
    };

    // ---- tracker -----------------------------------------------------------------------
    class Tracker {
        /**
         * opts: { video, onStatus(state, text), shouldSample() -> bool, intervalMs }
         * states: "off" | "loading" | "no-model" | "denied" | "face" | "noface"
         */
        constructor(opts) {
            this.video = opts.video;
            this.onStatus = opts.onStatus || (() => {});
            this.shouldSample = opts.shouldSample || (() => true);
            this.intervalMs = opts.intervalMs || 250;      // ~4 frames per second
            this.stream = null; this.adapter = null; this.ready = false;
            this.running = false; this.busy = false; this.timer = null;
            this.reset();
        }

        reset() {
            this.frames = 0; this.faceFrames = 0;
            this.sum = Object.fromEntries(EXPR.map(k => [k, 0]));
        }

        async start() {
            if (this.running) return;
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                this.onStatus("denied", "Camera not supported in this browser"); return;
            }
            this.running = true;
            this.onStatus("loading", "Starting camera…");
            try {
                this.stream = await navigator.mediaDevices.getUserMedia({
                    video: { width: { ideal: 480 }, height: { ideal: 360 }, facingMode: "user" }, audio: false,
                });
            } catch (e) {
                this.running = false;
                this.onStatus("denied", "Camera blocked. Allow it in the address bar to add expression feedback.");
                return;
            }
            this.video.srcObject = this.stream;
            try { await this.video.play(); } catch (e) { /* autoplay quirks: muted+playsinline normally fine */ }

            this.adapter = adapters[current];
            if (!this.adapter) { this.onStatus("no-model", "Camera on. No expression model registered."); }
            else {
                this.onStatus("loading", "Loading expression model…");
                try { await this.adapter.load(); this.ready = true; }
                catch (e) {
                    console.warn("[face] model failed to load:", e);
                    this.onStatus("no-model", "Camera on. Expression model not found, so confidence uses your wording only.");
                }
            }
            if (this.running && this.ready) this._loop();
        }

        stop() {
            this.running = false; this.ready = false;
            clearTimeout(this.timer); this.timer = null;
            if (this.stream) { this.stream.getTracks().forEach(t => t.stop()); this.stream = null; }
            this.video.srcObject = null;
            this.onStatus("off", "");
        }

        _loop() {
            this.timer = setTimeout(async () => {
                if (!this.running) return;
                if (!this.busy && this.video.readyState >= 2) {
                    this.busy = true;
                    try { await this._tick(); } catch (e) { if (!this._warned) { this._warned = true; console.warn("[face] detect error:", e); } }
                    this.busy = false;
                }
                this._loop();
            }, this.intervalMs);
        }

        async _tick() {
            const det = await this.adapter.detect(this.video);
            const probs = det ? normalize(det.expressions) : null;
            const total = probs ? EXPR.reduce((a, k) => a + probs[k], 0) : 0;
            if (this.shouldSample()) {
                this.frames++;
                if (probs && total > 0) {
                    this.faceFrames++;
                    EXPR.forEach(k => { this.sum[k] += probs[k] / total; });
                }
            }
            if (probs && total > 0) {
                const top = EXPR.reduce((a, k) => (probs[k] > probs[a] ? k : a), "neutral");
                this.onStatus("face", "Face detected · " + top[0].toUpperCase() + top.slice(1));
            } else {
                this.onStatus("noface", "No face detected. Face the camera.");
            }
        }

        /** Numeric summary for the answer just given, or null if no usable frames. */
        summary() {
            if (!this.ready || this.faceFrames === 0) return null;
            const expressions = {};
            EXPR.forEach(k => { expressions[k] = +(this.sum[k] / this.faceFrames).toFixed(4); });
            return { frames: this.frames, face_frames: this.faceFrames, expressions, model: this.adapter.name };
        }
    }

    window.FaceExpression = {
        EXPRESSIONS: EXPR,
        Tracker,
        normalize,
        register(name, adapter) { adapters[name] = adapter; },
        use(name) { current = name; },
    };
})();
