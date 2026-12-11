// DOM-stub harness for bruhos/dashboard/web/app.js (no browser needed).
// Scenario: the user expands an episode, then a refresh delivers a new
// episode; the expanded detail must stay open across the re-render.
import { readFileSync } from "node:fs";
import vm from "node:vm";

class El {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.dataset = {};
    this.className = "";
    this.open = false;
    this._text = "";
    this._listeners = {};
    const classes = new Set();
    this.classList = {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
    };
  }
  set textContent(value) {
    this._text = String(value);
  }
  get textContent() {
    return this._text;
  }
  get lastElementChild() {
    return this.children.at(-1) ?? (this._last ??= new El("span"));
  }
  append(...nodes) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes) {
    this.children = [...nodes];
  }
  setAttribute() {}
  addEventListener(type, fn) {
    this._listeners[type] = fn;
  }
}

const byId = new Map();
const buttons = ["all", "completed", "other"].map((filter) => {
  const button = new El("button");
  button.dataset.filter = filter;
  return button;
});
const document = {
  getElementById: (id) => {
    if (!byId.has(id)) byId.set(id, new El("div"));
    return byId.get(id);
  },
  createElement: (tag) => new El(tag),
  querySelectorAll: () => buttons,
};

const episode = (id, instruction) => ({
  episode_id: id,
  instruction,
  body: "sim",
  brain: "rules",
  started_at: 1,
  success: true,
  end_reason: "completed",
  recoveries: 0,
  trace_root: "abc",
  n_steps: 1,
  verified: true,
});
const first = episode("ep-1", "Wave hello.");
const second = episode("ep-2", "Kick the ball.");
const payloads = [
  { version: "0.1.0.dev0", episodes: [first], skipped: 0 },
  { version: "0.1.0.dev0", episodes: [second, first], skipped: 0 },
];
const fetch = async () => ({ ok: true, json: async () => payloads.shift() });

const timers = [];
const context = vm.createContext({
  document,
  fetch,
  AbortSignal,
  console,
  setTimeout: (fn) => timers.push(fn),
});
const source = readFileSync(
  new URL("../bruhos/dashboard/web/app.js", import.meta.url),
  "utf8",
);
vm.runInContext(source, context);

const flush = async () => {
  for (let i = 0; i < 10; i += 1) await new Promise(setImmediate);
};
const detailFor = (instruction) =>
  byId
    .get("episodes")
    .children.find(
      (detail) =>
        detail.children[0]?.children[1]?.children[0]?.textContent ===
        instruction,
    );

await flush();
const expanded = detailFor("Wave hello.");
if (!expanded) throw new Error("first render did not list ep-1");
expanded.open = true; // the user expands the episode to read its details

timers.shift()(); // next 2s poll: a new episode has arrived
await flush();

const after = detailFor("Wave hello.");
if (!after) throw new Error("ep-1 vanished after refresh");
if (!after.open)
  throw new Error("expanded episode collapsed when the refresh re-rendered");
if (detailFor("Kick the ball.").open)
  throw new Error("new episode should not start expanded");
console.log("dashboard app: expanded episode survives refresh");
