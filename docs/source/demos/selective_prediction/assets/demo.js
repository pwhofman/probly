// The selective prediction demo: an ensemble on MNIST that abstains where it is too uncertain.
//
// The data (data.js, written by ../compute/compute.py) holds the uncertainty of every test image, whether its
// prediction is wrong, and the thresholds that probly's selectors fitted on separate calibration data, one per target.
// The page only looks thresholds up and counts what they accept.
(() => {
  const roots = [...document.querySelectorAll(".selective_prediction-demo")];
  if (!roots.length) return;

  const RULES = [
    ["coverage", "Coverage"],
    ["risk", "Risk"],
    ["threshold", "Threshold"],
  ];
  const KINDS = [
    ["total", "Total"],
    ["aleatoric", "Aleatoric"],
    ["epistemic", "Epistemic"],
  ];
  const THRESHOLD_STEPS = 100; // squared, so that the slider is finer where most digits are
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
  const percent = (share, digits = 1) => `${(100 * share).toFixed(digits)}%`;

  // every digit as an image whose opacity is the ink, to be used as a mask
  const digitImages = (tiles) => {
    const bytes = atob(tiles.pixels);
    const canvas = el("canvas");
    canvas.width = canvas.height = 28;
    const context = canvas.getContext("2d");
    return tiles.index.map((_, tile) => {
      const image = context.createImageData(28, 28);
      for (let i = 0; i < 784; i += 1) image.data[4 * i + 3] = bytes.charCodeAt(784 * tile + i);
      context.putImageData(image, 0, 0);
      return `url(${canvas.toDataURL()})`;
    });
  };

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
    const { sizes, tiles } = data;
    const wrong = [...data.wrong].map(Number);
    const fullRisk = wrong.reduce((a, b) => a + b, 0) / wrong.length;
    const images = digitImages(tiles);
    const curves = {};
    const largest = {};
    for (const [kind] of KINDS) {
      curves[kind] = riskCoverage(data.kinds[kind].uncertainty, wrong);
      largest[kind] = data.kinds[kind].uncertainty.reduce((a, b) => Math.max(a, b));
    }
    const state = {
      rule: "coverage",
      kind: "total",
      chosen: tiles.index.findIndex((image, tile) => wrong[image] && tile > tiles.index.length / 2),
      step: { coverage: data.coverages.indexOf(0.8), risk: data.risks.indexOf(0.03), threshold: 40 },
    };
    if (state.chosen < 0) state.chosen = 0;

    root.replaceChildren();

    // -- controls
    const bar = el("div", "sp-bar");
    const makeSwitch = (name, options, key) => {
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
      bar.append(group);
      return () => buttons.forEach(([value, button]) => button.setAttribute("aria-pressed", String(value === state[key])));
    };
    const showRule = makeSwitch("Control the", RULES, "rule");
    const showKind = makeSwitch("Uncertainty", KINDS, "kind");

    const control = el("div", "sp-control");
    const sliderLabel = el("label");
    const slider = el("input", "sp-slider");
    slider.type = "range";
    slider.id = `sp-slider-${roots.indexOf(root)}`;
    sliderLabel.htmlFor = slider.id;
    const hint = el("p", "sp-hint");
    control.append(sliderLabel, slider, hint);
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

    // -- the digits
    const main = el("div", "sp-main");
    const gallery = el("div");
    const grid = el("div", "sp-tiles");
    const tileNode = (tile, tag) => {
      const node = el(tag, "sp-tile");
      const digit = el("span", "sp-digit");
      digit.style.setProperty("--sp-image", images[tile]);
      node.classList.toggle("sp-wrong", Boolean(wrong[tiles.index[tile]]));
      node.append(digit);
      return node;
    };
    const tileButtons = tiles.index.map((_, tile) => {
      const button = tileNode(tile, "button");
      button.type = "button";
      button.addEventListener("click", () => {
        state.chosen = tile;
        update();
      });
      return button;
    });
    const legend = el("div", "sp-legend");
    for (const [text, color, className] of [
      ["answered", "var(--sp-accepted)", ""],
      ["abstained", "color-mix(in srgb, var(--sp-rejected) 45%, var(--sp-surface))", ""],
      ["wrong prediction", "transparent", "sp-key-wrong"],
    ]) {
      const key = el("span", className, text);
      key.style.setProperty("--sp-key", color);
      legend.append(key);
    }
    gallery.append(
      el("h4", "sp-heading", `${tiles.index.length} of the ${sizes.test.toLocaleString("en-US")} test digits, most certain first`),
      grid,
      legend,
    );

    // -- the curve
    const side = el("div");
    const curveBox = el("div", "sp-curve");
    const chart = svg("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: "img" });
    const top = Math.ceil(Math.max(fullRisk * 1.15, data.risks[data.risks.length - 1]) * 20) / 20;
    const x = (coverage) => LEFT + coverage * (WIDTH - LEFT - RIGHT);
    const y = (risk) => HEIGHT - BOTTOM - (Math.min(risk, top) / top) * (HEIGHT - TOP - BOTTOM);
    for (let risk = 0; risk <= top + 1e-9; risk += 0.05) {
      chart.append(
        svg("line", { class: "sp-grid", x1: LEFT, x2: WIDTH - RIGHT, y1: y(risk), y2: y(risk) }),
        svg("text", { x: LEFT - 6, y: y(risk) + 4, "text-anchor": "end" }, percent(risk, 0)),
      );
    }
    for (const coverage of [0, 0.25, 0.5, 0.75, 1]) {
      chart.append(svg("text", { x: x(coverage), y: HEIGHT - BOTTOM + 15, "text-anchor": coverage === 1 ? "end" : "middle" }, percent(coverage, 0)));
    }
    chart.append(svg("text", { x: (LEFT + WIDTH - RIGHT) / 2, y: HEIGHT - 3, "text-anchor": "middle" }, "share of digits answered"));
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
      const { rule, kind } = state;
      const step = state.step[rule];
      const { uncertainty, thresholds } = data.kinds[kind];
      const threshold = rule === "threshold" ? largest[kind] * (step / THRESHOLD_STEPS) ** 2 : thresholds[rule][step];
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

      // the slider
      const count = { coverage: data.coverages.length - 1, risk: data.risks.length - 1, threshold: THRESHOLD_STEPS }[rule];
      slider.min = 0;
      slider.max = count;
      slider.value = step;
      const goal = rule === "coverage" ? data.coverages[step] : rule === "risk" ? data.risks[step] : null;
      const labels = {
        coverage: () => `Answer about ${percent(goal, 0)} of the digits`,
        risk: () => `At most ${percent(goal)} errors among the answers`,
        threshold: () => `Answer where the uncertainty is at most ${threshold.toFixed(3)}`,
      };
      sliderLabel.textContent = labels[rule]();
      slider.setAttribute("aria-valuetext", sliderLabel.textContent);
      const calib = sizes.calib.toLocaleString("en-US");
      hint.textContent = {
        coverage: `The threshold is fitted on ${calib} other digits, without their labels. On average over new data, at least the target is answered.`,
        risk: `The threshold is fitted on ${calib} other digits with their labels. Each target on its own holds with probability ${percent(1 - data.delta, 0)}.`,
        threshold: "You set the threshold yourself, in nats. It needs no calibration data and guarantees nothing.",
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
        rule === "risk" ? `target: at most ${percent(goal)}` : `${percent(fullRisk)} without abstaining`,
      );
      empty.hidden = certified;
      empty.textContent = certified
        ? ""
        : `${calib} calibration digits are not enough to certify at most ${percent(goal ?? 0)} errors, so calibration ` +
          "raises an error and there is no threshold. Allow more errors, or use more calibration data.";
      said.textContent = certified
        ? `Abstains on ${percent(1 - coverage)}. ${risk === null ? "Answers none." : `${percent(risk)} of the answers are wrong.`}`
        : empty.textContent;

      // the digits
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
        button.setAttribute("aria-pressed", String(tile === state.chosen));
        const verdict = wrong[tiles.index[tile]] ? "wrong" : "right";
        button.setAttribute("aria-label", `Digit ${tiles.label[tile]}, predicted ${tiles.prediction[tile]}, ${verdict}, ${!certified ? "no threshold" : accepted ? "answered" : "abstained"}`);
      });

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
        `Error rate among the answers against the share answered. ${risk === null ? "No digit is answered." : `Now ${percent(coverage)} answered with ${percent(risk)} errors.`}`,
      );

      // the chosen digit
      const tile = state.chosen;
      const big = tileNode(tile, "div");
      big.classList.toggle("sp-off", certified && !isAccepted(tile));
      big.classList.toggle("sp-undecided", !certified);
      const text = el("div");
      const verdict = !certified ? "No threshold; it would answer" : isAccepted(tile) ? "Answers" : "Abstains; it would answer";
      const truth = wrong[tiles.index[tile]] ? `, but it is a ${tiles.label[tile]}` : ", which is right";
      // float error can make an uncertainty of zero slightly negative
      const shown = (name) => Math.max(0, data.kinds[name].uncertainty[tiles.index[tile]]).toFixed(2);
      const values = KINDS.map(([name]) => `${name} ${shown(name)}`).join(", ");
      text.append(el("p", "", `${verdict} ${tiles.prediction[tile]}${truth}.`), el("p", "sp-muted", `Uncertainty: ${values}`));
      const bars = el("div", "sp-bars");
      bars.setAttribute("role", "img");
      bars.setAttribute("aria-label", `Mean predicted probabilities: ${tiles.probabilities[tile].map((p, d) => `${d}: ${percent(p, 0)}`).join(", ")}`);
      tiles.probabilities[tile].forEach((p, d) => {
        const column = el("div", "sp-bar-column");
        const fill = el("div", "sp-bar-fill");
        fill.style.height = `${(2.5 * p).toFixed(3)}rem`;
        column.title = `${d}: ${percent(p)}`;
        column.append(fill, el("span", "", String(d)));
        bars.append(column);
      });
      text.append(bars);
      detail.replaceChildren(big, text);
    };
    update();
  };

  const start = () => roots.forEach((root) => build(root, window.PROBLY_DEMO_SELECTIVE));
  if (window.PROBLY_DEMO_SELECTIVE) {
    start();
    return;
  }
  const { root: base = "", version = "" } = roots[0].dataset;
  const script = el("script");
  script.src = `${base}data.js${version ? `?v=${version}` : ""}`;
  script.addEventListener("load", start);
  document.head.append(script);
})();
