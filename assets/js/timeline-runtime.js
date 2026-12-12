/*!
 * Minimal MIT-licensed deterministic timeline runtime for 3D Spatial Typography Poster.
 * Compatible with HyperFrames window.__timelines[id].seek(t) and hf-seek protocol.
 * Zero external network dependencies.
 */
(function (global) {
  "use strict";

  const EASINGS = {
    "none": function (p) { return p; },
    "linear": function (p) { return p; },
    "power2.out": function (p) { const u = 1 - p; return 1 - u * u; },
    "power3.out": function (p) { const u = 1 - p; return 1 - u * u * u; },
    "power4.out": function (p) { const u = 1 - p; return 1 - u * u * u * u; },
    "power3.inOut": function (p) {
      return p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
    },
    "sine.inOut": function (p) {
      return -(Math.cos(Math.PI * p) - 1) / 2;
    }
  };

  function resolveTargets(target) {
    if (!target) return [];
    if (typeof target === "string") {
      return Array.prototype.slice.call(document.querySelectorAll(target));
    }
    if (Array.isArray(target)) {
      const out = [];
      for (let i = 0; i < target.length; i++) {
        const sub = resolveTargets(target[i]);
        for (let j = 0; j < sub.length; j++) out.push(sub[j]);
      }
      return out;
    }
    return [target];
  }

  function isDom(obj) {
    return obj && typeof obj === "object" && obj.nodeType === 1 && obj.style;
  }

  const TRANSFORM_KEYS = { x: 1, y: 1, scale: 1, scaleX: 1, scaleY: 1, rotate: 1 };

  function applyDomProps(el, state) {
    let hasTransform = false;
    for (const k in state) {
      if (TRANSFORM_KEYS[k]) {
        hasTransform = true;
      } else if (k === "opacity") {
        el.style.opacity = String(state[k]);
      } else {
        el.style[k] = String(state[k]);
      }
    }
    if (hasTransform) {
      const x = state.x !== undefined ? state.x : 0;
      const y = state.y !== undefined ? state.y : 0;
      const rot = state.rotate !== undefined ? state.rotate : 0;
      const parts = ["translate3d(" + x.toFixed(2) + "px," + y.toFixed(2) + "px,0)"];
      if (rot !== 0) parts.push("rotate(" + rot.toFixed(2) + "deg)");
      if (state.scale !== undefined) {
        parts.push("scale(" + state.scale.toFixed(4) + ")");
      } else {
        if (state.scaleX !== undefined) parts.push("scaleX(" + state.scaleX.toFixed(4) + ")");
        if (state.scaleY !== undefined) parts.push("scaleY(" + state.scaleY.toFixed(4) + ")");
      }
      el.style.transform = parts.join(" ");
    }
  }

  function extractProps(vars) {
    const out = {};
    for (const k in vars) {
      if (k !== "duration" && k !== "ease" && k !== "stagger" && k !== "delay" && k !== "onUpdate") {
        out[k] = vars[k];
      }
    }
    return out;
  }

  function createTimeline(opts) {
    opts = opts || {};
    const entries = [];
    const tracked = new Map();
    let totalDur = 0;
    let currentTime = 0;

    function ensureTarget(obj) {
      if (!tracked.has(obj)) {
        const init = {};
        if (!isDom(obj)) {
          for (const k in obj) {
            if (typeof obj[k] === "number") init[k] = obj[k];
          }
        }
        tracked.set(obj, init);
      }
    }

    const api = {
      set: function (target, vars, at) {
        const targets = resolveTargets(target);
        const props = extractProps(vars);
        const t0 = typeof at === "number" ? at : 0;
        for (let i = 0; i < targets.length; i++) {
          ensureTarget(targets[i]);
          entries.push({ kind: "set", target: targets[i], props: props, start: t0, end: t0, order: entries.length });
        }
        return api;
      },
      to: function (target, vars, at) {
        const targets = resolveTargets(target);
        const props = extractProps(vars);
        const dur = Math.max(0.0001, Number(vars.duration || 0));
        const stagger = Number(vars.stagger || 0);
        const easeFn = EASINGS[vars.ease || "none"] || EASINGS["none"];
        const baseStart = typeof at === "number" ? at : totalDur;
        for (let i = 0; i < targets.length; i++) {
          ensureTarget(targets[i]);
          const s = baseStart + i * stagger;
          const e = s + dur;
          if (e > totalDur) totalDur = e;
          entries.push({ kind: "to", target: targets[i], props: props, start: s, end: e, dur: dur, ease: easeFn, order: entries.length });
        }
        return api;
      },
      fromTo: function (target, fromVars, toVars, at) {
        const baseStart = typeof at === "number" ? at : totalDur;
        api.set(target, fromVars, baseStart);
        return api.to(target, toVars, baseStart);
      },
      seek: function (t) {
        currentTime = Math.max(0, Number(t || 0));
        const states = new Map();
        tracked.forEach(function (init, obj) {
          const copy = {};
          for (const k in init) copy[k] = init[k];
          states.set(obj, copy);
        });

        const sorted = entries.slice().sort(function (a, b) {
          return a.start !== b.start ? a.start - b.start : a.order - b.order;
        });

        for (let i = 0; i < sorted.length; i++) {
          const item = sorted[i];
          if (currentTime < item.start) continue;
          const cur = states.get(item.target);
          if (item.kind === "set") {
            for (const k in item.props) cur[k] = item.props[k];
          } else {
            if (!item._fromSnap || item._snapOrder === undefined) {
              // Deterministic evaluated start from cur at item.start
            }
            const rawP = item.dur > 0 ? Math.min(1, Math.max(0, (currentTime - item.start) / item.dur)) : 1;
            const p = item.ease(rawP);
            for (const k in item.props) {
              const targetVal = item.props[k];
              if (typeof targetVal === "number") {
                const startVal = cur[k] !== undefined ? cur[k] : (k === "opacity" || k === "scale" || k === "scaleX" || k === "scaleY" ? 1 : 0);
                cur[k] = startVal + (targetVal - startVal) * p;
              } else if (rawP >= 1) {
                cur[k] = targetVal;
              }
            }
          }
        }

        states.forEach(function (st, obj) {
          if (isDom(obj)) {
            applyDomProps(obj, st);
          } else {
            for (const k in st) obj[k] = st[k];
          }
        });

        if (typeof opts.onUpdate === "function") opts.onUpdate();
        return api;
      },
      time: function (t) {
        if (arguments.length === 0) return currentTime;
        return api.seek(t);
      },
      progress: function (p) {
        if (arguments.length === 0) return totalDur > 0 ? currentTime / totalDur : 0;
        return api.seek(Math.max(0, Math.min(1, p)) * totalDur);
      },
      duration: function () { return totalDur; },
      totalDuration: function () { return totalDur; },
      pause: function () { return api; },
      paused: function () { return true; }
    };
    return api;
  }

  global.PosterTimeline = {
    timeline: createTimeline,
    set: function (target, vars) {
      const targets = resolveTargets(target);
      const props = extractProps(vars);
      for (let i = 0; i < targets.length; i++) {
        if (isDom(targets[i])) applyDomProps(targets[i], props);
      }
    }
  };
})(window);
