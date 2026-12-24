// The selective prediction demo: an ensemble that classifies satellite photos and abstains where it is too uncertain.
//
// The data (data.js, written by ../compute/compute.py) holds the uncertainty of every test image, whether its
// prediction is wrong, and the thresholds that probly's selectors fitted on separate calibration data, one per target.
// The page only looks thresholds up and counts what they accept. It can add a row of photos unlike those the ensemble
// was trained on, which no guarantee covers.
//
// Without JavaScript, the static figure in the <noscript> shows; when the data does not load, the
// script shows that figure itself.
(() => {
  const roots = [...document.querySelectorAll(".selective_prediction-demo")];
  if (!roots.length) return;
  // with scripts on, a <noscript>'s content is its HTML as text
  const fallbacks = new Map(roots.map((root) => [root, root.querySelector("noscript")?.textContent ?? ""]));
  const showFallback = (root) => {
    root.classList.remove("selective_prediction-demo-ready");
    root.innerHTML = fallbacks.get(root);
  };

  const RULES = [
    ["coverage", "Coverage"],
    ["risk", "Risk"],
    ["threshold", "Threshold"],
  ];
  // how the risk rule finds its threshold, by the name of selector()'s method
  const METHODS = [
    ["learn_then_test", "Learn then Test"],
    ["sgr", "SGR"],
  ];
  const KINDS = [
    ["total", "Total"],
    ["aleatoric", "Aleatoric"],
    ["epistemic", "Epistemic"],
  ];
  // photos unlike those it was trained on, by their name in the data
  const UNFAMILIAR = [
    ["none", "None"],
    ["held_out", "Highways"],
    ["blood", "Blood cells"],
  ];
  const UNFAMILIAR_TEXT = {
    held_out: { what: "highways", why: "a class withheld from training", one: "a highway, a class withheld from training" },
    blood: { what: "blood cells", why: "which are not satellite photos at all", one: "a blood cell" },
  };
  const THRESHOLD_STEPS = 100; // squared, so that the slider is finer where most images are
  // the curve's drawing, in SVG units
  const [WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM] = [360, 215, 38, 8, 14, 34];

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const svg = (tag, attributes = {}, text) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const RISK_STEP = 0.02; // between the curve's horizontal lines
  const GUESSES = 4; // how many classes the chosen image lists
  const percent = (share, digits = 1) => `${(100 * share).toFixed(digits)}%`;

  // the exact risk-coverage curve: images with the same uncertainty are accepted together
  const riskCoverage = (uncertainty, wrong) => {
    const order = uncertainty.map((_, i) => i).sort((a, b) => uncertainty[a] - uncertainty[b]);
    const points = [];
    let errors = 0;
    order.forEach((image, k) => {
      errors += wrong[image];
      if (k + 1 < order.length && uncertainty[order[k + 1]] === uncertainty[image]) return;
      points.push({ coverage: (k + 1) / order.length, risk: errors / (k + 1) });
    });
    return points;
  };

  const build = (root, data) => {
    const { sizes, tiles, classes } = data;
    const wrong = [...data.wrong].map(Number);
    const fullRisk = wrong.reduce((a, b) => a + b, 0) / wrong.length;
    const curves = {};
    const largest = {};
    for (const [kind] of KINDS) {
      curves[kind] = riskCoverage(data.kinds[kind].uncertainty, wrong);
      largest[kind] = data.kinds[kind].uncertainty.reduce((a, b) => Math.max(a, b));
    }
    const state = {
      unfamiliar: "none",
      from: "test", // where the chosen image is from: the test images or the unfamiliar ones
      rule: "coverage",
      method: "learn_then_test",
      kind: "total",
      chosen: tiles.index.findIndex((image, tile) => wrong[image] && tile > tiles.index.length / 2),
      step: { coverage: data.coverages.indexOf(0.8), risk: data.risks.indexOf(0.02), threshold: 40 },
    };
    if (state.chosen < 0) state.chosen = 0;
    const chosenAtFirst = state.chosen;

    root.replaceChildren();

    // -- controls
    const bar = el("div", "sp-bar");
    const makeSwitch = (parent, name, options, key) => {
      const group = el("div", "sp-group");
      group.setAttribute("role", "group");
      group.setAttribute("aria-label", name);
      group.append(el("span", "sp-group-name", name));
      const box = el("div", "sp-switch");
      const buttons = options.map(([value, label]) => {
        const button = el("button", "sp-option", label);
        button.type = "button";
        button.addEventListener("click", () => {
          state[key] = value;
          update();
        });
        box.append(button);
        return [value, button];
      });
      group.append(box);
      parent.append(group);
      return (visible = true) => {
        group.hidden = !visible;
        buttons.forEach(([value, button]) => button.setAttribute("aria-pressed", String(value === state[key])));
      };
    };
    const showRule = makeSwitch(bar, "Control the", RULES, "rule");
    const showKind = makeSwitch(bar, "Uncertainty", KINDS, "kind");

    const control = el("div", "sp-control");
    const controlHead = el("div", "sp-control-head");
    const sliderLabel = el("label");
    controlHead.append(sliderLabel);
    const showMethod = makeSwitch(controlHead, "Method", METHODS, "method");
    const slider = el("input", "sp-slider");
    slider.type = "range";
    slider.id = `sp-slider-${roots.indexOf(root)}`;
    sliderLabel.htmlFor = slider.id;
    const hint = el("p", "sp-hint");
    control.append(controlHead, slider, hint);
    slider.addEventListener("input", () => {
      state.step[state.rule] = Number(slider.value);
      update();
    });

    // -- the numbers
    const stats = el("div", "sp-stats");
    const makeStat = (name, className) => {
      const box = el("div", `sp-stat ${className}`);
      const value = el("div", "sp-stat-value");
      const note = el("div", "sp-stat-note");
      box.append(el("div", "sp-stat-name", name), value, note);
      stats.append(box);
      return (text, noteText) => {
        value.textContent = text;
        note.textContent = noteText;
      };
    };
    const showAbstain = makeStat("Abstains", "sp-stat-abstain");
    const showAnswer = makeStat("Answers", "sp-stat-answer");
    const showErrors = makeStat("Errors among answers", "");
    const empty = el("p", "sp-empty");
    const said = el("div", "sp-said");
    said.setAttribute("aria-live", "polite");

    // -- the images
    const main = el("div", "sp-main");
    const gallery = el("div");
    const grid = el("div", "sp-tiles");
    const sets = { test: tiles, ...data.unfamiliar };
    const tileNode = (tile, tag, from = "test") => {
      const node = el(tag, "sp-tile");
      const image = el("span", "sp-image");
      image.style.backgroundImage = `url(data:image/jpeg;base64,${sets[from].photos[tile]})`;
      node.append(image);
      if (from === "test" && wrong[tiles.index[tile]]) {
        const badge = el("span", "sp-badge", "\u00d7");
        badge.setAttribute("aria-hidden", "true");
        node.append(badge);
      }
      return node;
    };
    const tileButtons = tiles.index.map((_, tile) => {
      const button = tileNode(tile, "button");
      button.type = "button";
      button.addEventListener("click", () => {
        state.from = "test";
        state.chosen = tile;
        update();
      });
      return button;
    });
    const legend = el("div", "sp-legend");
    for (const [text, color, className] of [
      ["answered", "var(--sp-accepted)", ""],
      ["abstained", "var(--sp-rejected)", ""],
      ["wrong prediction", "transparent", "sp-key-wrong"],
    ]) {
      const key = el("span", className, text);
      key.style.setProperty("--sp-key", color);
      legend.append(key);
    }
    // the row of unfamiliar photos, off at first
    const strange = el("div", "sp-strange");
    const showUnfamiliar = makeSwitch(strange, "Add unfamiliar photos", UNFAMILIAR, "unfamiliar");
    const strangeRow = el("div", "sp-tiles");
    const strangeNote = el("p", "sp-strange-note");
    strangeNote.setAttribute("aria-live", "polite");
    strange.append(strangeRow, strangeNote);
    const strangeButtons = {};
    for (const [name] of UNFAMILIAR.slice(1)) {
      strangeButtons[name] = data.unfamiliar[name].index.map((_, tile) => {
        const button = tileNode(tile, "button", name);
        button.type = "button";
        button.addEventListener("click", () => {
          state.from = name;
          state.chosen = tile;
          update();
        });
        return button;
      });
    }
    gallery.append(
      el("h4", "sp-heading", `${tiles.index.length} of the ${sizes.test.toLocaleString("en-US")} test images, from most to least certain`),
      grid,
      legend,
      strange,
    );

    // -- the curve
    const side = el("div", "sp-side");
    const curveBox = el("div", "sp-curve");
    const chart = svg("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: "img" });
    const top = Math.ceil(Math.max(fullRisk * 1.15, data.risks[data.risks.length - 1]) / RISK_STEP) * RISK_STEP;
    const x = (coverage) => LEFT + coverage * (WIDTH - LEFT - RIGHT);
    const y = (risk) => HEIGHT - BOTTOM - (Math.min(risk, top) / top) * (HEIGHT - TOP - BOTTOM);
    for (let risk = 0; risk <= top + 1e-9; risk += RISK_STEP) {
      chart.append(
        svg("line", { class: "sp-grid", x1: LEFT, x2: WIDTH - RIGHT, y1: y(risk), y2: y(risk) }),
        svg("text", { x: LEFT - 6, y: y(risk) + 4, "text-anchor": "end" }, percent(risk, 0)),
      );
    }
    for (const coverage of [0, 0.25, 0.5, 0.75, 1]) {
      chart.append(svg("text", { x: x(coverage), y: HEIGHT - BOTTOM + 15, "text-anchor": coverage === 1 ? "end" : "middle" }, percent(coverage, 0)));
    }
    chart.append(svg("text", { x: (LEFT + WIDTH - RIGHT) / 2, y: HEIGHT - 3, "text-anchor": "middle" }, "share of images answered"));
    const rest = svg("path", { class: "sp-line sp-line-rest" });
    const line = svg("path", { class: "sp-line" });
    const target = svg("line", { class: "sp-target" });
    const targetText = svg("text", {});
    const cross = svg("line", { class: "sp-cross", y1: TOP, y2: HEIGHT - BOTTOM, visibility: "hidden" });
    const point = svg("circle", { class: "sp-point", r: 6 });
    chart.append(rest, line, target, targetText, cross, point);
    const tip = el("div", "sp-tip");
    tip.hidden = true;
    curveBox.append(chart, tip);
    const hideTip = () => {
      tip.hidden = true;
      cross.setAttribute("visibility", "hidden");
    };
    chart.addEventListener("pointerleave", hideTip);
    chart.addEventListener("pointermove", (event) => {
      const box = chart.getBoundingClientRect();
      const coverage = (((event.clientX - box.left) / box.width) * WIDTH - LEFT) / (WIDTH - LEFT - RIGHT);
      if (coverage < 0 || coverage > 1.02) return hideTip();
      const nearest = curves[state.kind].find((p) => p.coverage >= coverage) ?? curves[state.kind].at(-1);
      tip.replaceChildren(el("div", "", `${percent(nearest.coverage)} answered`), el("div", "", `${percent(nearest.risk)} of them wrong`));
      tip.hidden = false;
      const at = (x(nearest.coverage) / WIDTH) * box.width;
      tip.style.left = `${Math.min(Math.max(at - tip.offsetWidth / 2, 0), box.width - tip.offsetWidth)}px`;
      cross.setAttribute("x1", x(nearest.coverage));
      cross.setAttribute("x2", x(nearest.coverage));
      cross.setAttribute("visibility", "visible");
    });
    const detail = el("div", "sp-detail");
    side.append(el("h4", "sp-heading", "Error rate among the answers"), curveBox, detail);
    main.append(gallery, side);
    root.append(bar, control, stats, empty, said, main);

    const path = (points) =>
      points.map((p, i) => `${i ? "L" : "M"}${x(p.coverage).toFixed(1)},${y(p.risk).toFixed(1)}`).join("");

    const update = () => {
      const { rule, kind, method } = state;
      const step = state.step[rule];
      // the chosen image goes with its row
      if (state.from !== "test" && state.from !== state.unfamiliar) {
        state.from = "test";
        state.chosen = chosenAtFirst;
      }
      const { uncertainty, thresholds, bounds, unfamiliar } = data.kinds[kind];
      const threshold = rule === "threshold" ? largest[kind] * (step / THRESHOLD_STEPS) ** 2 : thresholds[rule === "risk" ? method : rule][step];
      const certified = threshold !== null;
      let answered = 0;
      let errors = 0;
      if (certified) {
        uncertainty.forEach((value, image) => {
          if (value > threshold) return;
          answered += 1;
          errors += wrong[image];
        });
      }
      const coverage = answered / uncertainty.length;
      const risk = answered ? errors / answered : null;

      showRule();
      showKind();
      showMethod(rule === "risk");

      // the slider
      const count = { coverage: data.coverages.length - 1, risk: data.risks.length - 1, threshold: THRESHOLD_STEPS }[rule];
      slider.min = 0;
      slider.max = count;
      slider.value = step;
      const goal = rule === "coverage" ? data.coverages[step] : rule === "risk" ? data.risks[step] : null;
      const labels = {
        coverage: () => `Answer about ${percent(goal, 0)} of the images`,
        risk: () => `At most ${percent(goal)} errors among the answers`,
        threshold: () => `Answer if the uncertainty is at most ${threshold.toFixed(3)}`,
      };
      sliderLabel.textContent = labels[rule]();
      slider.setAttribute("aria-valuetext", sliderLabel.textContent);
      const calib = sizes.calib.toLocaleString("en-US");
      hint.textContent = {
        coverage: `The threshold is fitted on ${calib} calibration images, without using their labels. On average over new data, at least the target share is answered.`,
        risk: `${
          method === "sgr"
            ? "SGR searches for the threshold by bisection and tests an upper bound on the error rate at each step"
            : "Learn then Test moves from strict to more lenient thresholds, from several starting points, and stops each time as soon as a binomial test fails"
        }. This requires the labels of the ${calib} calibration images. Each target, taken on its own, is met with a probability of at least ${percent(1 - data.delta, 0)}.`,
        threshold: "The threshold is set by hand, in nats. This requires no calibration data, but does not guarantee anything either.",
      }[rule];

      // the numbers
      const targetNote = (on, text) => (on ? `target: ${text}` : "");
      showAbstain(
        certified ? percent(1 - coverage) : "–",
        targetNote(rule === "coverage", percent(1 - (goal ?? 0), 0)),
      );
      showAnswer(certified ? percent(coverage) : "–", targetNote(rule === "coverage", percent(goal ?? 0, 0)));
      showErrors(
        risk === null ? "–" : percent(risk),
        rule === "risk" ? `target: at most ${percent(goal)}${certified ? `, certified: ${percent(bounds[method][step], 2)}` : ""}` : `${percent(fullRisk)} without abstaining`,
      );
      empty.hidden = certified;
      empty.textContent = certified
        ? ""
        : `With ${calib} calibration images, ${METHODS.find(([name]) => name === method)[1]} cannot certify an error rate of at most ${percent(goal ?? 0)}. Calibration ` +
          "therefore raises an error, and there is no threshold. A more lenient target or more calibration data may help.";
      said.textContent = certified
        ? `Abstains on ${percent(1 - coverage)}. ${risk === null ? "Answers none." : `${percent(risk)} of the answers are wrong.`}`
        : empty.textContent;

      // the images
      const order = tiles.index.map((_, tile) => tile).sort((a, b) => uncertainty[tiles.index[a]] - uncertainty[tiles.index[b]]);
      const isAccepted = (tile) => certified && uncertainty[tiles.index[tile]] <= threshold;
      if (grid.dataset.kind !== kind) {
        grid.append(...order.map((tile) => tileButtons[tile])); // moving a focused button would drop its focus
        grid.dataset.kind = kind;
      }
      tileButtons.forEach((button, tile) => {
        const accepted = isAccepted(tile);
        button.classList.toggle("sp-off", certified && !accepted);
        button.classList.toggle("sp-undecided", !certified);
        button.setAttribute("aria-pressed", String(state.from === "test" && tile === state.chosen));
        const verdict = wrong[tiles.index[tile]] ? "wrong" : "correct";
        button.setAttribute("aria-label", `${classes[tiles.label[tile]]}, predicted ${classes[tiles.prediction[tile]]}, ${verdict}, ${!certified ? "no threshold" : accepted ? "answered" : "abstained"}`);
      });

      // the unfamiliar photos
      showUnfamiliar();
      const shownSet = state.unfamiliar === "none" ? null : state.unfamiliar;
      const isAnswered = (from, tile) => certified && unfamiliar[from][data.unfamiliar[from].index[tile]] <= threshold;
      strangeRow.hidden = strangeNote.hidden = !shownSet;
      if (shownSet) {
        const scores = unfamiliar[shownSet];
        const { what, why } = UNFAMILIAR_TEXT[shownSet];
        const ids = data.unfamiliar[shownSet].index;
        const key = `${shownSet} ${kind}`;
        if (strangeRow.dataset.key !== key) {
          const sorted = ids.map((_, tile) => tile).sort((a, b) => scores[ids[a]] - scores[ids[b]]);
          strangeRow.replaceChildren(...sorted.map((tile) => strangeButtons[shownSet][tile]));
          strangeRow.dataset.key = key;
        }
        strangeButtons[shownSet].forEach((button, tile) => {
          const accepted = isAnswered(shownSet, tile);
          button.classList.toggle("sp-off", certified && !accepted);
          button.classList.toggle("sp-undecided", !certified);
          button.setAttribute("aria-pressed", String(state.from === shownSet && tile === state.chosen));
          const verdict = !certified ? "no threshold" : accepted ? "answered" : "abstained";
          button.setAttribute("aria-label", `Unfamiliar, predicted ${classes[data.unfamiliar[shownSet].prediction[tile]]}, ${verdict}`);
        });
        const share = scores.filter((value) => certified && value <= threshold).length / scores.length;
        const total = scores.length.toLocaleString("en-US");
        const limit = rule === "threshold" ? "nothing limits their number" : "the target does not extend to them";
        strangeNote.textContent = !certified
          ? `Without a threshold, none of the ${what} are answered.`
          : share === 0
            ? `Abstains on all ${total} ${what}, ${why}.`
            : `Answers ${percent(share)} of ${total} ${what}, ${why}. All of these answers are wrong, and ${limit}.`;
      }

      // the curve
      const points = curves[kind];
      const split = points.filter((p) => p.coverage <= coverage + 1e-9);
      line.setAttribute("d", path(split));
      rest.setAttribute("d", path(points.slice(Math.max(split.length - 1, 0))));
      point.setAttribute("visibility", risk === null ? "hidden" : "visible");
      if (risk !== null) {
        point.setAttribute("cx", x(coverage));
        point.setAttribute("cy", y(risk));
      }
      for (const node of [target, targetText]) node.setAttribute("visibility", goal === null ? "hidden" : "visible");
      if (rule === "coverage") {
        const at = x(goal);
        for (const [key, value] of Object.entries({ x1: at, x2: at, y1: TOP, y2: HEIGHT - BOTTOM })) target.setAttribute(key, value);
        const flip = goal < 0.25;
        for (const [key, value] of Object.entries({ x: at + (flip ? 5 : -5), y: TOP + 6, "text-anchor": flip ? "start" : "end" })) targetText.setAttribute(key, value);
      } else if (rule === "risk") {
        for (const [key, value] of Object.entries({ x1: LEFT, x2: WIDTH - RIGHT, y1: y(goal), y2: y(goal) })) target.setAttribute(key, value);
        for (const [key, value] of Object.entries({ x: LEFT + 4, y: y(goal) - 5, "text-anchor": "start" })) targetText.setAttribute(key, value);
      }
      targetText.textContent = goal === null ? "" : `target ${percent(goal, rule === "risk" ? 1 : 0)}`;
      chart.setAttribute(
        "aria-label",
        `Error rate among the answers against the share answered. ${risk === null ? "No image is answered." : `Now ${percent(coverage)} answered with ${percent(risk)} errors.`}`,
      );

      // the chosen image
      const { chosen: tile, from } = state;
      const known = from === "test";
      const source = sets[from];
      const answers = known ? isAccepted(tile) : isAnswered(from, tile);
      const big = tileNode(tile, "div", from);
      big.classList.toggle("sp-off", certified && !answers);
      big.classList.toggle("sp-undecided", !certified);
      const text = el("div");
      const verdict = !certified ? "No threshold. The answer would be" : answers ? "Answers" : "Abstains. The answer would be";
      const truth = !known
        ? `, but the photo shows ${UNFAMILIAR_TEXT[from].one}`
        : wrong[tiles.index[tile]]
          ? `, but the correct class is “${classes[tiles.label[tile]]}”`
          : ", which is correct";
      // float error can make an uncertainty of zero slightly negative
      const scoreOf = (name) => (known ? data.kinds[name].uncertainty : data.kinds[name].unfamiliar[from])[source.index[tile]];
      const values = KINDS.map(([name]) => `${name} ${Math.max(0, scoreOf(name)).toFixed(3)}`).join(", ");
      text.append(
        el("p", "", `${verdict} “${classes[source.prediction[tile]]}”${truth}.`),
        el("p", "sp-muted", `Uncertainty in nats: ${values}`),
        el("p", "sp-muted", `Mean prediction of the ${sizes.members} networks:`),
      );
      const guesses = source.probabilities[tile]
        .map((p, c) => [classes[c], p])
        .sort((a, b) => b[1] - a[1])
        .slice(0, GUESSES);
      const bars = el("div", "sp-bars");
      bars.setAttribute("role", "img");
      bars.setAttribute("aria-label", `Highest mean predicted probabilities: ${guesses.map(([name, p]) => `${name}: ${percent(p)}`).join(", ")}`);
      for (const [name, p] of guesses) {
        const track = el("div", "sp-bar-track");
        const fill = el("div", "sp-bar-fill");
        fill.style.width = `${(100 * p).toFixed(1)}%`;
        track.append(fill);
        bars.append(el("span", "", name), track, el("span", "sp-bar-value", percent(p)));
      }
      text.append(bars);
      detail.replaceChildren(big, text);
    };
    update();
    root.classList.add("selective_prediction-demo-ready");
  };

  const start = () =>
    roots.forEach((root) => {
      try {
        build(root, window.PROBLY_DEMO_SELECTIVE);
      } catch (error) {
        console.error("The selective prediction demo could not start:", error);
        showFallback(root);
      }
    });
  if (window.PROBLY_DEMO_SELECTIVE) {
    start();
    return;
  }
  const { root: base = "", version = "" } = roots[0].dataset;
  const script = el("script");
  script.src = `${base}data.js${version ? `?v=${version}` : ""}`;
  script.addEventListener("load", start);
  script.addEventListener("error", () => roots.forEach(showFallback));
  document.head.append(script);
})();
