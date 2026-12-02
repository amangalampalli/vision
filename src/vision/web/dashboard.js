"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("scene"),
  ctx = canvas.getContext("2d"),
  crop = $("crop"),
  cc = crop.getContext("2d");
const probabilityCanvas = $("probabilityMap"),
  probabilityContext = probabilityCanvas.getContext("2d");
let beliefTransitionStart = 0,
  probabilityTransform = null;
const motion = matchMedia("(prefers-reduced-motion: reduce)");
let run,
  image,
  index = 0,
  timer = null,
  live = false,
  emberAvailable = false;
let zoom = 1,
  pan = { x: 0, y: 0 },
  drag = null,
  camera = null,
  frame = 0,
  selectedNode = null,
  treeNodes = [],
  treeSignature = "",
  lastDetection = null;
let failureCalls = null,
  truthView = null,
  truthFocused = false;
let selectedCaseId = null,
  showcase = null,
  caseBusy = false,
  initializing = true;
const fmt = (value) => Number(value).toFixed(3);
const cy = cytoscape({
  container: $("tree"),
  elements: [],
  layout: { name: "preset" },
  minZoom: 0.06,
  maxZoom: 2,
  wheelSensitivity: 0.22,
  autoungrabify: true,
  style: [
    {
      selector: "node",
      style: {
        width: "data(size)",
        height: "data(size)",
        "background-color": "data(color)",
        "border-width": 1.5,
        "border-color": "#8FA8BC",
        label: "data(label)",
        "font-family": "Avenir Next, Avenir, sans-serif",
        "font-size": 18,
        color: "#172B46",
        "text-valign": "bottom",
        "text-margin-y": 7,
        "text-background-color": "#FFFFFF",
        "text-background-opacity": 0.8,
        "text-background-padding": 2,
      },
    },
    {
      selector: "edge",
      style: {
        width: 1.4,
        "line-color": "#C5D3DF",
        "curve-style": "bezier",
        "target-arrow-shape": "none",
      },
    },
    {
      selector: ".active",
      style: { "border-width": 3, "border-color": "#2459C4" },
    },
    { selector: "edge.active", style: { width: 3, "line-color": "#2459C4" } },
    {
      selector: ".selected",
      style: { "border-width": 4, "border-color": "#D88A16" },
    },
  ],
});
function stop() {
  clearTimeout(timer);
  timer = null;
  $("play").textContent = "Play";
}
function controls() {
  const has = Boolean(run?.trajectory.length);
  $("casePicker").disabled =
    initializing || live || caseBusy || !showcase?.cases?.length;
  $("loadCase").disabled =
    initializing || live || caseBusy || !showcase?.cases?.length;
  for (const id of ["play"]) $(id).disabled = live || caseBusy || !has;
  $("prev").disabled = live || caseBusy || !has || index === 0;
}
function playbackDelay() {
  const seconds = run?.trajectory[index + 1]?.request_elapsed_seconds;
  return typeof seconds === "number" && Number.isFinite(seconds)
    ? Math.max(250, seconds * 1000)
    : 1100;
}
function schedule() {
  timer = setTimeout(() => {
    if (index >= run.trajectory.length - 1) {
      stop();
      return;
    }
    select(index + 1);
    schedule();
  }, playbackDelay());
}
function play() {
  if (live || caseBusy || !run?.trajectory.length) return;
  if (timer) {
    stop();
    return;
  }
  if (index === run.trajectory.length - 1) select(0);
  $("play").textContent = "Pause";
  schedule();
}
function nodeBox(id) {
  let b = [0, 0, image.width, image.height];
  for (const part of id.split("_").slice(1)) {
    const [x, y, r, d] = b,
      mx = Math.floor((x + r) / 2),
      my = Math.floor((y + d) / 2);
    b = [
      [x, y, mx, my],
      [mx, y, r, my],
      [x, my, mx, d],
      [mx, my, r, d],
    ][Number(part)];
  }
  return b;
}
function pathTo(id) {
  const parts = id.split("_");
  return parts.map((_, i) => parts.slice(0, i + 1).join("_"));
}
function reconstructTree() {
  const map = new Map();
  function ensure(id) {
    if (!map.has(id))
      map.set(id, {
        node_id: id,
        parent_id: id === "0" ? null : id.slice(0, id.lastIndexOf("_")),
        bbox: nodeBox(id),
        depth: id.split("_").length - 1,
        visits: 0,
        cumulative_reward: 0,
        mean_reward: 0,
      });
  }
  ensure("0");
  for (const e of run.trajectory.slice(0, index + 1)) {
    const path = pathTo(e.node_id);
    for (const id of path.slice(0, -1)) {
      ensure(id);
      for (let q = 0; q < 4; q++) ensure(id + "_" + q);
    }
    for (const id of path) {
      ensure(id);
      const node = map.get(id);
      node.visits++;
      node.cumulative_reward += e.reward;
      node.mean_reward = node.cumulative_reward / node.visits;
    }
  }
  return [...map.values()];
}
function isBayesian(entry = run?.trajectory[index]) {
  return (
    entry?.policy === "bayesian" ||
    (run?.policy === "bayesian" && Boolean(entry?.belief_after))
  );
}
function calibrationLabel() {
  const model = run?.observation_model;
  if (model?.calibrated === true && run?.mode !== "mock") {
    const count = Number.isInteger(model.calibration_image_count)
      ? ` (${model.calibration_image_count} images)`
      : "";
    const fallback =
      Array.isArray(model.heuristic_fallback_stages) &&
      model.heuristic_fallback_stages.length
        ? ` Heuristic fallback: ${model.heuristic_fallback_stages.join(", ")}.`
        : "";
    return `Model-based belief; likelihoods learned from separate calibration data${count}.${fallback}`;
  }
  if (model?.calibration_provider && model.calibration_provider !== "ember")
    return "Model-based belief; diagnostic calibration only, not Ember calibration.";
  if (model?.calibration_provider === "ember" && model.likelihood_status)
    return `Model-based belief; ${model.likelihood_status}.`;
  return "Model-based belief; likelihoods not calibrated.";
}
function posteriorFor(node, entry = run?.trajectory[index]) {
  const value =
    node.posterior_probability ?? entry?.belief_after?.[node.node_id];
  return Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : null;
}
function frontierNodes(nodes) {
  const parents = new Set(nodes.map((n) => n.parent_id).filter(Boolean));
  return nodes.filter((n) => !parents.has(n.node_id));
}
function beliefRows(entry) {
  return ["0_0", "0_1", "0_2", "0_3", null].map((id) => {
    const after =
      id === null ? entry.absent_probability : entry.belief_after?.[id];
    const before =
      id === null
        ? Number.isFinite(entry.belief_before?.["0"])
          ? 1 - entry.belief_before["0"]
          : null
        : entry.belief_before?.[id];
    return {
      before: Number.isFinite(before) ? before : null,
      after: Number.isFinite(after) ? after : null,
    };
  });
}
function colorFor(node) {
  const bayes = isBayesian();
  if (!bayes && !node.visits) return "#E0E9F0";
  const value = bayes ? posteriorFor(node) : node.mean_reward;
  if (value === null) return "#E0E9F0";
  const r = Math.max(0, Math.min(1, value));
  const a = [205, 225, 225],
    b = [27, 142, 131];
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * r)).join(",")})`;
}
function probabilityRegions(entry) {
  const after = entry?.belief_after || {},
    before = entry?.belief_before || {};
  const ids = Object.keys(after).filter((id) => /^0(?:_[0-3])*$/.test(id));
  const parents = new Set(ids.flatMap((id) => pathTo(id).slice(0, -1)));
  return ids
    .filter((id) => !parents.has(id))
    .map((id) => {
      const bbox = nodeBox(id),
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]);
      let prior = before[id];
      if (!Number.isFinite(prior)) {
        for (const ancestor of pathTo(id).reverse().slice(1)) {
          if (Number.isFinite(before[ancestor])) {
            const b = nodeBox(ancestor);
            prior = (before[ancestor] * area) / ((b[2] - b[0]) * (b[3] - b[1]));
            break;
          }
        }
      }
      return {
        id,
        bbox,
        before: Number.isFinite(prior) ? prior : after[id],
        after: after[id],
      };
    });
}
function probabilityAt(region, progress) {
  return (
    region.before +
    (region.after - region.before) * Math.max(0, Math.min(1, progress))
  );
}
function probabilityProgress(now) {
  return motion.matches
    ? 1
    : Math.min(1, Math.max(0, (now - beliefTransitionStart) / 650));
}
function paintProbability(context, regions, scale, progress, labels = false) {
  for (const region of regions) {
    const [x, y, r, b] = region.bbox,
      p = Math.max(0, Math.min(1, probabilityAt(region, progress))),
      width = r - x,
      height = b - y,
      cx = (x + r) / 2,
      cy = (y + b) / 2;
    context.save();
    context.beginPath();
    context.rect(x, y, width, height);
    context.clip();
    const gradient = context.createRadialGradient(
      cx,
      cy,
      0,
      cx,
      cy,
      Math.max(width, height) * 0.72,
    );
    gradient.addColorStop(0, `rgba(15,124,146,${0.08 + 0.76 * Math.sqrt(p)})`);
    gradient.addColorStop(1, `rgba(27,142,131,${0.015 + 0.16 * p})`);
    context.fillStyle = gradient;
    context.fillRect(x, y, width, height);
    context.restore();
    context.strokeStyle =
      region.id === selectedNode ? "#D88A16" : "rgba(75,116,139,.22)";
    context.lineWidth = (region.id === selectedNode ? 2 : 1) / scale;
    context.strokeRect(x, y, width, height);
    if (labels && width * scale > 45 && height * scale > 30) {
      context.font = `${14 / scale}px Avenir Next, sans-serif`;
      context.textAlign = "center";
      context.textBaseline = "middle";
      const text = `${(p * 100).toFixed(1)}%`,
        metrics = context.measureText(text);
      context.fillStyle = "rgba(255,255,255,.88)";
      context.fillRect(
        cx - metrics.width / 2 - 4 / scale,
        cy - 10 / scale,
        metrics.width + 8 / scale,
        20 / scale,
      );
      context.fillStyle = "#172B46";
      context.fillText(text, cx, cy);
    }
  }
}
function drawProbabilityMap(now = performance.now()) {
  const e = run?.trajectory[index];
  if (!image || !isBayesian(e)) return;
  const context = probabilityContext,
    dpr = devicePixelRatio || 1,
    w = probabilityCanvas.clientWidth,
    h = probabilityCanvas.clientHeight;
  if (w <= 0 || h <= 0) return;
  const desiredWidth = Math.round(w * dpr),
    desiredHeight = Math.round(h * dpr);
  if (
    probabilityCanvas.width !== desiredWidth ||
    probabilityCanvas.height !== desiredHeight
  ) {
    probabilityCanvas.width = desiredWidth;
    probabilityCanvas.height = desiredHeight;
  }
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, w, h);
  context.fillStyle = "#EDF4F7";
  context.fillRect(0, 0, w, h);
  const scale = Math.min((w - 36) / image.width, (h - 36) / image.height),
    x = (w - image.width * scale) / 2,
    y = (h - image.height * scale) / 2;
  probabilityTransform = { scale, x, y };
  context.translate(x, y);
  context.scale(scale, scale);
  paintProbability(
    context,
    probabilityRegions(e),
    scale,
    probabilityProgress(now),
    true,
  );
  if ($("truth").checked && run.ground_truth?.bbox) {
    const b = run.ground_truth.bbox;
    context.setLineDash([5 / scale, 4 / scale]);
    context.strokeStyle = "#A34DB1";
    context.lineWidth = 2 / scale;
    context.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    context.setLineDash([]);
  }
}
function probabilityView(entry) {
  const bayes = isBayesian(entry);
  $("decisionPane").classList.toggle("bayesian-view", bayes);
  $("decisionTitle").textContent = bayes ? "Probability field" : "Search tree";
  $("probabilityMap").hidden = !bayes;
  $("probabilityDetail").hidden = !bayes;
  $("probabilityOverlayControl").hidden = !bayes;
  if (!bayes) return;
  const id = selectedNode || entry.node_id,
    p = entry.belief_after?.[id],
    before = entry.belief_before?.[id];
  $("probabilitySelection").textContent =
    `${selectedNode ? "Selected" : "Inspected"} region ${id}: ${Number.isFinite(p) ? (p * 100).toFixed(1) + "%" : "—"}`;
  $("probabilityAbsent").textContent =
    `Absent ${(entry.absent_probability * 100).toFixed(1)}%`;
  $("probabilityShift").textContent =
    Number.isFinite(p) && Number.isFinite(before)
      ? `Probability shifted from ${(before * 100).toFixed(1)}% to ${(p * 100).toFixed(1)}%.`
      : "";
  $("probabilityReason").textContent =
    entry.selection_reason || "Belief updated from this inspection.";
  $("probabilityCalibration").textContent =
    "Smoothed display; values are region totals. " + calibrationLabel();
}
function renderTree() {
  const e = run?.trajectory[index];
  treeNodes = e?.tree_nodes?.length
    ? e.tree_nodes
    : run?.trajectory.length
      ? reconstructTree()
      : [
          {
            node_id: "0",
            parent_id: null,
            bbox: [0, 0, image?.width || 1, image?.height || 1],
            depth: 0,
            visits: 0,
            mean_reward: 0,
          },
        ];
  if (isBayesian(e)) {
    showNodeDetails();
    return;
  }
  const byId = new Map(treeNodes.map((n) => [n.node_id, n])),
    positions = {},
    active = new Set(e?.active_path || pathTo(e?.node_id || "0"));
  let cursor = 0;
  function place(id) {
    const children = [0, 1, 2, 3]
      .map((q) => id + "_" + q)
      .filter((child) => byId.has(child));
    const xs = children.map(place);
    const x = xs.length
      ? xs.reduce((a, b) => a + b, 0) / xs.length
      : cursor++ * 42;
    positions[id] = { x, y: byId.get(id).depth * 150 };
    return x;
  }
  place("0");
  const signature = treeNodes.map((n) => n.node_id).join("|"),
    changed = signature !== treeSignature;
  cy.batch(() => {
    const ids = new Set(treeNodes.map((n) => n.node_id));
    cy.nodes().forEach((n) => {
      if (!ids.has(n.id())) n.remove();
    });
    for (const n of treeNodes) {
      const data = {
        id: n.node_id,
        label:
          n.node_id === "0"
            ? "Root"
            : ["TL", "TR", "BL", "BR"][Number(n.node_id.split("_").at(-1))],
        size: 30 + Math.min(26, Math.sqrt(n.visits) * 5),
        color: colorFor(n),
      };
      let el = cy.getElementById(n.node_id);
      if (el.empty())
        el = cy.add({
          data,
          position: { ...(positions[n.parent_id] || positions[n.node_id]) },
        });
      else el.data(data);
      el.toggleClass("active", active.has(n.node_id));
      el.toggleClass("selected", n.node_id === selectedNode);
      if (n.parent_id) {
        const edgeId = "edge-" + n.node_id;
        if (cy.getElementById(edgeId).empty())
          cy.add({
            data: { id: edgeId, source: n.parent_id, target: n.node_id },
          });
        cy.getElementById(edgeId).toggleClass(
          "active",
          active.has(n.node_id) && active.has(n.parent_id),
        );
      }
    }
  });
  if (changed) {
    treeSignature = signature;
    cy.layout({
      name: "preset",
      positions: (node) => ({ ...positions[node.id()] }),
      fit: true,
      padding: 28,
      animate: !motion.matches,
      animationDuration: 300,
    }).run();
  }
  $("nodePicker").replaceChildren(
    ...treeNodes.map((n) => {
      const option = document.createElement("option");
      option.value = n.node_id;
      option.textContent = n.node_id === "0" ? "0 (root)" : n.node_id;
      return option;
    }),
  );
  $("nodePicker").value = selectedNode || e?.node_id || "0";
  showNodeDetails();
}
function renderBeliefs(entry) {
  const bayes = isBayesian(entry);
  $("beliefPanel").hidden = !bayes;
  if (!bayes) return;
  for (const [i, row] of beliefRows(entry).entries()) {
    const after = row.after,
      before = row.before;
    $("beliefValue" + i).textContent =
      after === null ? "—" : `${(after * 100).toFixed(1)}%`;
    $("beliefBar" + i).style.width = `${after === null ? 0 : after * 100}%`;
    $("beliefChange" + i).textContent =
      after !== null && before !== null
        ? `${(before * 100).toFixed(1)}% → ${(after * 100).toFixed(1)}%`
        : "Not partitioned";
  }
  $("beliefNote").textContent =
    calibrationLabel() +
    " " +
    (beliefRows(entry).every((row) => row.after !== null)
      ? "The four regions plus absent sum to 100%."
      : "The image is not yet represented by four regions.");
  $("beliefEntropy").textContent = Number.isFinite(entry.belief_entropy)
    ? `Entropy ${entry.belief_entropy.toFixed(2)} nats`
    : "";
}
function showNodeDetails() {
  const e = run?.trajectory[index],
    id = selectedNode || e?.node_id || "0",
    node =
      treeNodes.find((n) => n.node_id === id) ||
      (isBayesian(e) && Number.isFinite(e?.belief_after?.[id])
        ? {
            node_id: id,
            bbox: nodeBox(id),
            visits: 0,
            posterior_probability: e.belief_after[id],
          }
        : null),
    bayes = isBayesian(e);
  $("treeSelection").textContent = selectedNode
    ? "Selected region"
    : "Active arm";
  $("treeMeanLabel").textContent = bayes
    ? "Posterior probability"
    : "Mean reward";
  $("treeLegend").textContent = bayes ? "Posterior probability" : "Mean reward";
  $("heatLegend").textContent = bayes
    ? "Spatial probability"
    : "Reward history";
  $("selectionLabel").textContent = bayes ? "Lookahead value" : "Selection UCT";
  const probability = node ? posteriorFor(node, e) : null;
  $("treeMean").textContent = bayes
    ? probability === null
      ? "—"
      : `${(probability * 100).toFixed(1)}%`
    : node
      ? fmt(node.mean_reward)
      : "—";
  const before = e?.belief_before?.[id];
  $("treeDelta").textContent =
    bayes && probability !== null && Number.isFinite(before)
      ? `${(before * 100).toFixed(1)}% → ${(probability * 100).toFixed(1)}%`
      : "";
  $("treeVisits").textContent = node ? node.visits : "—";
  $("uct").textContent = bayes
    ? !selectedNode || selectedNode === e?.node_id
      ? Number.isFinite(e?.action_value)
        ? fmt(e.action_value)
        : "—"
      : "Not selected"
    : !selectedNode || selectedNode === e?.node_id
      ? e?.uct_score == null
        ? "Unvisited"
        : fmt(e.uct_score)
      : "Not selected";
  $("selectionReason").textContent = bayes
    ? e.selection_reason ||
      "Two-step search under the stated observation model."
    : "";
  $("treeNote").textContent =
    (bayes
      ? calibrationLabel() + " "
      : !e
        ? "No model inspections yet. "
        : e.tree_nodes?.length
          ? "Recorded tree state. "
          : "Reconstructed from recorded observations. ") +
    (node
      ? `Region [${node.bbox.join(", ")}]`
      : "Select a node to inspect its region.");
  $("tree").setAttribute(
    "aria-label",
    bayes
      ? "Interactive quadtree. Color represents posterior region probability; size represents visits."
      : "Interactive quadtree. Color represents mean reward; size represents visits.",
  );
  renderBeliefs(e);
  probabilityView(e);
}
function selectTree(id) {
  truthFocused = false;
  selectedNode = id;
  const node =
    treeNodes.find((n) => n.node_id === id) ||
    (isBayesian() && Number.isFinite(run?.trajectory[index]?.belief_after?.[id])
      ? { bbox: nodeBox(id) }
      : null);
  if (!node) return;
  cy.nodes().removeClass("selected");
  cy.getElementById(id).addClass("selected");
  $("nodePicker").value = id;
  showNodeDetails();
  focusBox(node.bbox);
  draw();
}
cy.on("tap", "node", (event) => selectTree(event.target.id()));
$("nodePicker").onchange = () => selectTree($("nodePicker").value);
$("fitTree").onclick = () => {
  cy.stop();
  cy.fit(undefined, 28);
};
function baseScale() {
  return (
    Math.min(
      canvas.clientWidth / image.width,
      canvas.clientHeight / image.height,
    ) * 0.92
  );
}
function transform() {
  const s = baseScale() * zoom;
  return {
    s,
    x: (canvas.clientWidth - image.width * s) / 2 + pan.x,
    y: (canvas.clientHeight - image.height * s) / 2 + pan.y,
  };
}
function focusBox(box, immediate = false) {
  if (!image) return;
  const [x, y, r, b] = box,
    scale =
      Math.min(canvas.clientWidth / (r - x), canvas.clientHeight / (b - y)) *
      0.8;
  const targetZoom = Math.max(0.5, Math.min(45, scale / baseScale()));
  const s = baseScale() * targetZoom;
  const targetPan = {
    x: (image.width / 2 - (x + r) / 2) * s,
    y: (image.height / 2 - (y + b) / 2) * s,
  };
  if (motion.matches || immediate) {
    zoom = targetZoom;
    pan = targetPan;
    camera = null;
    draw();
    return;
  }
  camera = {
    start: performance.now(),
    fromZoom: zoom,
    fromPan: { ...pan },
    zoom: targetZoom,
    pan: targetPan,
  };
  wake();
}
function detectionBox(e) {
  const b = e?.response?.bbox_within_crop;
  if (
    !e?.is_leaf ||
    e.response.target_detected !== true ||
    !Array.isArray(b) ||
    b.length !== 4 ||
    !b.every(Number.isFinite) ||
    b[0] < 0 ||
    b[1] < 0 ||
    b[2] <= b[0] ||
    b[3] <= b[1] ||
    !Array.isArray(e.bbox)
  )
    return null;
  const pw = e.patch_size?.[0] ?? e.bbox[2] - e.bbox[0],
    ph = e.patch_size?.[1] ?? e.bbox[3] - e.bbox[1];
  if (
    !Number.isFinite(pw) ||
    !Number.isFinite(ph) ||
    pw <= 0 ||
    ph <= 0 ||
    b[2] > pw ||
    b[3] > ph
  )
    return null;
  const sx = (e.bbox[2] - e.bbox[0]) / pw,
    sy = (e.bbox[3] - e.bbox[1]) / ph;
  return [
    Math.floor(b[0] * sx + e.bbox[0]),
    Math.floor(b[1] * sy + e.bbox[1]),
    Math.ceil(b[2] * sx + e.bbox[0]),
    Math.ceil(b[3] * sy + e.bbox[1]),
  ];
}
function bestPrediction(trajectory, endIndex, threshold = 0.95) {
  let best = null;
  for (const entry of trajectory.slice(0, Math.max(0, endIndex + 1))) {
    const box = detectionBox(entry),
      confidence = entry.response?.confidence;
    if (
      box &&
      Number.isFinite(confidence) &&
      confidence >= 0 &&
      confidence <= 1 &&
      (!best || confidence > best.confidence)
    )
      best = { box, confidence, entry, qualified: confidence >= threshold };
  }
  return best;
}
function currentPrediction() {
  return bestPrediction(
    run?.trajectory || [],
    index,
    run?.detection_threshold ?? 0.95,
  );
}
function predictionWithinCrop(prediction, entry) {
  const [x, y, r, b] = prediction.box,
    [cx, cy, cr, cb] = entry.bbox;
  const left = Math.max(x, cx),
    top = Math.max(y, cy),
    right = Math.min(r, cr),
    bottom = Math.min(b, cb);
  if (right <= left || bottom <= top) return null;
  const sx = entry.patch_size[0] / (cr - cx),
    sy = entry.patch_size[1] / (cb - cy);
  return [
    (left - cx) * sx,
    (top - cy) * sy,
    (right - cx) * sx,
    (bottom - cy) * sy,
  ];
}
function paintPrediction(context, box, prediction, scale, label = true) {
  const [x, y, r, b] = box;
  context.save();
  context.setLineDash(prediction.qualified ? [] : [5 / scale, 3 / scale]);
  context.strokeStyle = "#FFFFFF";
  context.lineWidth = 6 / scale;
  context.strokeRect(x, y, r - x, b - y);
  context.strokeStyle = "#B66A00";
  context.lineWidth = 3 / scale;
  context.strokeRect(x, y, r - x, b - y);
  if (label) {
    context.setLineDash([]);
    context.font = `${14 / scale}px Avenir Next, sans-serif`;
    context.textAlign = "left";
    context.textBaseline = "middle";
    const text = `Predicted target${prediction.qualified ? "" : " (unverified)"} ${Math.round(prediction.confidence * 100)}%`,
      width = context.measureText(text).width;
    const matrix = context.getTransform(),
      left = -matrix.e / matrix.a,
      right = (context.canvas.width - matrix.e) / matrix.a,
      top = -matrix.f / matrix.d,
      bottom = (context.canvas.height - matrix.f) / matrix.d;
    const tx = Math.max(
        left + 5 / scale,
        Math.min(x, right - width - 5 / scale),
      ),
      ty = Math.max(
        top + 14 / scale,
        Math.min(y - 14 / scale, bottom - 14 / scale),
      );
    context.fillStyle = "rgba(255,255,255,.96)";
    context.fillRect(
      tx - 4 / scale,
      ty - 11 / scale,
      width + 8 / scale,
      22 / scale,
    );
    context.fillStyle = "#663C00";
    context.fillText(text, tx, ty);
  }
  context.restore();
}
function renderCrop() {
  const e = run?.trajectory[index];
  if (!image || !e) return;
  const [x, y, r, b] = e.bbox;
  crop.width = e.patch_size[0];
  crop.height = e.patch_size[1];
  cc.drawImage(image, x, y, r - x, b - y, 0, 0, crop.width, crop.height);
  const prediction = currentPrediction();
  if (prediction && $("showPrediction").checked) {
    const local = predictionWithinCrop(prediction, e);
    if (local)
      paintPrediction(
        cc,
        local,
        prediction,
        Math.max(0.01, Math.min(94 / crop.width, 80 / crop.height)),
        false,
      );
  }
}
function updatePrediction() {
  const prediction = currentPrediction();
  $("showPrediction").disabled = !prediction;
  $("predictionDetail").hidden = !prediction;
  if (!prediction) return;
  const [x, y, r, b] = prediction.box;
  $("predictionDetail").textContent =
    `Predicted target: [${x}, ${y}, ${r}, ${b}] · ${r - x} × ${b - y} px · ${Math.round(prediction.confidence * 100)}% ${prediction.qualified ? "verification confidence" : "confidence (unverified)"} · inspection ${prediction.entry.step ?? "—"}`;
}
function detectionFocus(box) {
  const cx = (box[0] + box[2]) / 2,
    cy = (box[1] + box[3]) / 2,
    edge = Math.max(100, box[2] - box[0], box[3] - box[1]) * 2;
  return [cx - edge / 2, cy - edge / 2, cx + edge / 2, cy + edge / 2];
}
function outline(box, color, width = 1, fill = null) {
  const [x, y, r, b] = box;
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fillRect(x, y, r - x, b - y);
  }
  ctx.strokeRect(x, y, r - x, b - y);
}
function toggleTruth() {
  const box = run?.ground_truth?.bbox;
  if (!box) {
    $("truth").checked = false;
    return;
  }
  if ($("truth").checked) {
    stop();
    truthView = { zoom, pan: { ...pan }, follow: $("follow").checked };
    $("follow").checked = false;
    truthFocused = true;
    selectedNode = null;
    renderTree();
    focusBox(detectionFocus(box));
    $("viewport").scrollIntoView({
      behavior: motion.matches ? "instant" : "smooth",
      block: "center",
    });
  } else {
    truthFocused = false;
    camera = null;
    if (truthView) {
      zoom = truthView.zoom;
      pan = { ...truthView.pan };
      $("follow").checked = truthView.follow;
      truthView = null;
    }
  }
  draw();
  drawProbabilityMap();
}
function draw(now = performance.now()) {
  if (!image || !run) return;
  $("focusLabel").textContent = truthFocused
    ? "Ground truth (reference annotation)"
    : selectedNode
      ? `Selected region ${selectedNode}`
      : run.mode === "unrun"
        ? "Dataset preview"
        : $("follow").checked && lastDetection
          ? `Verified region ${lastDetection}`
          : $("follow").checked
            ? `Current region ${run.trajectory[index]?.node_id || "0"}`
            : "Manual view";
  const dpr = devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  const t = transform();
  ctx.translate(t.x, t.y);
  ctx.scale(t.s, t.s);
  ctx.drawImage(image, 0, 0);
  const seen = run.trajectory.slice(0, index + 1),
    expanded = new Set();
  for (const e of seen)
    for (const id of pathTo(e.node_id).slice(0, -1)) expanded.add(id);
  for (const id of expanded)
    for (let q = 0; q < 4; q++)
      outline(nodeBox(id + "_" + q), "rgba(42,80,114,.38)", 0.8 / t.s);
  const current = seen.at(-1);
  if (isBayesian(current)) {
    if ($("probabilityOverlay").checked)
      paintProbability(
        ctx,
        probabilityRegions(current),
        t.s,
        probabilityProgress(now),
      );
  } else {
    const history = new Map();
    for (const e of seen.slice(0, -1)) {
      const a = history.get(e.node_id) || { box: e.bbox, sum: 0, count: 0 };
      a.sum += e.reward;
      a.count++;
      history.set(e.node_id, a);
    }
    for (const a of history.values())
      outline(
        a.box,
        "rgba(27,142,131,.26)",
        0.6 / t.s,
        `rgba(27,142,131,${0.025 + (0.24 * a.sum) / a.count})`,
      );
  }
  const e = seen.at(-1);
  if (e) {
    const pulse = motion.matches
      ? 0.8
      : 0.55 + (0.4 * (1 + Math.sin(now / 260))) / 2;
    outline(
      e.bbox,
      `rgba(36,89,196,${pulse})`,
      (2 + 1.2 * pulse) / t.s,
      "rgba(36,89,196,.05)",
    );
  }
  const prediction = currentPrediction();
  if (prediction && $("showPrediction").checked)
    paintPrediction(ctx, prediction.box, prediction, t.s);
  if (selectedNode) outline(nodeBox(selectedNode), "#D88A16", 2.5 / t.s);
  if ($("truth").checked && run.ground_truth?.bbox) {
    ctx.setLineDash([6 / t.s, 4 / t.s]);
    outline(run.ground_truth.bbox, "#A34DB1", 3 / t.s, "rgba(163,77,177,.18)");
    ctx.setLineDash([]);
    const b = run.ground_truth.bbox,
      cx = (b[0] + b[2]) / 2,
      cy = (b[1] + b[3]) / 2;
    const hw = Math.max((b[2] - b[0]) / 2, 10 / t.s),
      hh = Math.max((b[3] - b[1]) / 2, 10 / t.s);
    outline([cx - hw, cy - hh, cx + hw, cy + hh], "#A34DB1", 1.5 / t.s);
    ctx.font = `${14 / t.s}px sans-serif`;
    ctx.fillStyle = "#6B2677";
    ctx.fillText("Ground truth", cx + hw + 6 / t.s, cy - hh - 5 / t.s);
  }
}
function wake() {
  if (frame) return;
  frame = requestAnimationFrame(tick);
}
function tick(now) {
  frame = 0;
  if (document.hidden) return;
  if (camera) {
    const p = Math.min(1, (now - camera.start) / 750),
      ease = 1 - Math.pow(1 - p, 3);
    zoom = camera.fromZoom + (camera.zoom - camera.fromZoom) * ease;
    pan = {
      x: camera.fromPan.x + (camera.pan.x - camera.fromPan.x) * ease,
      y: camera.fromPan.y + (camera.pan.y - camera.fromPan.y) * ease,
    };
    if (p === 1) camera = null;
  }
  draw(now);
  drawProbabilityMap(now);
  if (camera || (!motion.matches && run?.trajectory.length)) wake();
}
function resize() {
  const box = canvas.getBoundingClientRect(),
    dpr = devicePixelRatio || 1;
  canvas.width = Math.round(box.width * dpr);
  canvas.height = Math.round(box.height * dpr);
  camera = null;
  if (truthFocused && run?.ground_truth?.bbox) {
    focusBox(detectionFocus(run.ground_truth.bbox), true);
  } else if (image && run?.trajectory.length && $("follow").checked) {
    const e = run.trajectory[index],
      held = run.trajectory
        .slice(0, index + 1)
        .find(
          (entry) => entry.node_id === lastDetection && detectionBox(entry),
        );
    const box = selectedNode
      ? nodeBox(selectedNode)
      : held
        ? detectionFocus(detectionBox(held))
        : e.bbox;
    focusBox(box, true);
  }
  draw();
  drawProbabilityMap();
  if (!isBayesian()) {
    cy.resize();
    if (cy.nodes().length) cy.fit(undefined, 28);
  }
}
function updateTelemetry(e, overrideCalls = null) {
  if (run?.mode === "unrun") {
    for (const id of ["cost", "confidence"]) $(id).textContent = "Not run";
    $("calls").textContent = `0 / ${run.budget ?? 12}`;
    $("callNote").textContent = "No model calls made";
    $("costLabel").textContent = "API cost";
    $("costNote").textContent = "Preview only";
    $("confidenceLabel").textContent = "Target probability";
    $("confidenceNote").textContent = "Awaiting model evaluation";
    return;
  }
  const calls = overrideCalls ?? e?.total_calls ?? 0,
    budget = run?.budget ?? run?.total_calls ?? 0;
  $("calls").textContent = `${calls} / ${budget}`;
  $("callNote").textContent =
    `${e ? index + 1 : 0} inspections${e ? `; depth ${e.depth}` : ""}`;
  if (run?.mode === "mock") {
    $("cost").textContent = "$0.0000";
    $("costLabel").textContent = "API cost";
    $("costNote").textContent = "Offline mock; no paid calls";
  } else if (
    typeof e?.cumulative_cost_usd_estimate === "number" &&
    Number.isFinite(e.cumulative_cost_usd_estimate)
  ) {
    $("cost").textContent = "$" + e.cumulative_cost_usd_estimate.toFixed(5);
    $("costLabel").textContent = "Recorded API cost (est.)";
    const usage = e.cumulative_usage;
    $("costNote").textContent = usage
      ? `${usage.input_tokens.toLocaleString()} input / ${usage.output_tokens.toLocaleString()} output tokens`
      : "Recorded usage × saved token rates";
    $("cost").title =
      "Estimated original inference cost; playback makes no paid calls.";
  } else if (
    typeof run?.cost_per_call_usd_estimate === "number" &&
    Number.isFinite(run.cost_per_call_usd_estimate)
  ) {
    $("cost").textContent =
      "$" + (calls * run.cost_per_call_usd_estimate).toFixed(4);
    $("costLabel").textContent = "Estimated API cost";
    $("costNote").textContent = "Supplied rate × actual attempts";
  } else {
    $("cost").textContent = "Unknown";
    $("costLabel").textContent = "API cost";
    $("costNote").textContent = "Set a per-call estimate for live runs";
  }
  const r = e?.response;
  $("confidenceLabel").textContent = e?.is_leaf
    ? r.target_detected
      ? "Detection confidence"
      : "Absence confidence"
    : e?.policy === "bayesian"
      ? "Model presence score"
      : "Target probability";
  $("confidence").textContent = r
    ? `${Math.round((e.is_leaf ? r.confidence : r.target_probability) * 100)}%`
    : "—";
  $("confidenceNote").textContent = e
    ? `Patch reward ${fmt(e.reward)}`
    : "Awaiting evidence";
}
function select(n) {
  if (!run?.trajectory.length) return;
  const next = Math.max(0, Math.min(n, run.trajectory.length - 1));
  if (next < index) lastDetection = null;
  index = next;
  beliefTransitionStart = performance.now();
  selectedNode = null;
  const e = run.trajectory[index],
    r = e.response;
  $("step").textContent = `${index + 1} / ${run.trajectory.length}`;
  $("node").textContent = e.node_id;
  $("status").textContent = e.is_leaf
    ? r.target_detected
      ? "Target verified"
      : "Verified absence"
    : "Region proposal";
  $("reason").textContent =
    r.verdict || r.reasoning || "No explanation recorded.";
  $("reason").title = $("reason").textContent;
  $("patchSize").textContent = e.patch_size.join(" × ") + " px";
  $("focusLabel").textContent = `${e.node_id} / depth ${e.depth}`;
  renderCrop();
  updatePrediction();
  renderTree();
  updateTelemetry(e, index === run.trajectory.length - 1 ? failureCalls : null);
  controls();
  if ($("follow").checked) {
    const prediction = currentPrediction();
    if (prediction?.qualified) {
      if (lastDetection !== prediction.entry.node_id) {
        focusBox(detectionFocus(prediction.box));
        lastDetection = prediction.entry.node_id;
      }
    } else if (!lastDetection) focusBox(e.bbox);
  }
  wake();
  draw();
  drawProbabilityMap();
}
function clearView() {
  $("predictionDetail").hidden = true;
  $("showPrediction").disabled = true;
  beliefTransitionStart = 0;
  probabilityTransform = null;
  $("beliefPanel").hidden = true;
  $("decisionPane").classList.remove("bayesian-view");
  $("probabilityMap").hidden = true;
  $("probabilityDetail").hidden = true;
  $("probabilityOverlayControl").hidden = true;
  truthView = null;
  truthFocused = false;
  selectedNode = null;
  lastDetection = null;
  treeSignature = "";
  camera = null;
  zoom = 1;
  pan = { x: 0, y: 0 };
  failureCalls = null;
  cy.elements().remove();
}
function metadata() {
  $("query").textContent = run.query || "Visual search";
  $("mode").textContent =
    run.mode === "unrun"
      ? "Dataset preview (not evaluated)"
      : `${run.mode === "mock" ? "Offline mock" : "Ember model"} / ${run.policy === "bayesian" ? "Bayesian search" : "UCB baseline"}`;
  $("dimensions").textContent =
    `${image.width.toLocaleString()} × ${image.height.toLocaleString()} px`;
  $("truth").checked = false;
  $("truth").disabled = !run.ground_truth?.bbox;
  $("truthNote").textContent = run.ground_truth?.bbox
    ? "Reveal reference target"
    : run.ground_truth?.target_present === false
      ? "Ground truth: no target"
      : "Ground truth unavailable";
  $("truth").parentElement.title = run.ground_truth?.bbox
    ? "Reveal the reference annotation; this does not change search results."
    : "This run has no reference bounding box. Uploaded images do not include ground-truth annotations.";
}
function emptyInspection() {
  index = 0;
  crop.width = 1;
  crop.height = 1;
  $("step").textContent = "0 / 0";
  $("node").textContent = "Root";
  $("status").textContent = "Examining the overview";
  $("reason").textContent = "Waiting for the first assessment.";
  $("patchSize").textContent = "Model input";
  updateTelemetry(null);
  $("callNote").textContent = "No inspections completed";
  renderTree();
}
function showError(message) {
  $("error").style.display = "block";
  $("error").textContent = message;
}
function validateEntry(e, source) {
  if (
    !/^0(?:_[0-3])*$/.test(e.node_id) ||
    !Array.isArray(e.bbox) ||
    e.bbox.length !== 4 ||
    !e.bbox.every(Number.isFinite) ||
    e.bbox[0] < 0 ||
    e.bbox[1] < 0 ||
    e.bbox[2] > source.width ||
    e.bbox[3] > source.height ||
    e.bbox[2] <= e.bbox[0] ||
    e.bbox[3] <= e.bbox[1] ||
    !Array.isArray(e.patch_size) ||
    e.patch_size.length !== 2 ||
    !e.patch_size.every((v) => Number.isInteger(v) && v > 0 && v <= 32768) ||
    !e.response
  )
    throw Error("Run contains an invalid inspection.");
}
async function loadImage(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw Error("Source image could not be loaded.");
  const objectUrl = URL.createObjectURL(await response.blob());
  try {
    const source = new Image();
    source.src = objectUrl;
    await source.decode();
    return source;
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}
async function load() {
  try {
    const response = await fetch("/run.json");
    if (response.status === 404) {
      $("mode").textContent = "Ready to search";
      $("query").textContent = "Choose an image and describe the target.";
      $("settings").open = true;
      return;
    }
    if (!response.ok) throw Error("Saved run could not be loaded.");
    const data = await response.json();
    if (!Array.isArray(data.trajectory) || !data.trajectory.length)
      throw Error("The saved run has no inspections.");
    const source = await loadImage("/source.png");
    if (
      data.image_size &&
      (data.image_size[0] !== source.width ||
        data.image_size[1] !== source.height)
    )
      throw Error("Source dimensions do not match the saved run.");
    for (const e of data.trajectory) validateEntry(e, source);
    run = data;
    image = source;
    clearView();
    metadata();
    resize();
    select(0);
  } catch (error) {
    showError(
      `Unable to replay: ${error.message} Upload an image to start a new search.`,
    );
    $("mode").textContent = "Saved run unavailable";
    $("settings").open = true;
  } finally {
    controls();
  }
}
function modeHelp() {
  $("modeHelp").textContent =
    $("searchMode").value === "mock"
      ? selectedCaseId
        ? "Mock cannot recognize these real-world targets. Use Ember to evaluate this case; mock only checks the pipeline."
        : "Mock detects magenta pixels, ignores query semantics, and makes no API requests."
      : "Ember sends crops and your query to Meta. Calls may incur charges. The per-call rate is an estimate, not a billing quote.";
}
$("searchMode").onchange = modeHelp;
async function configure() {
  try {
    const response = await fetch("/config.json");
    if (response.ok)
      emberAvailable = (await response.json()).ember_available === true;
  } catch {}
  $("emberOption").disabled = !emberAvailable;
  $("emberOption").textContent = emberAvailable
    ? "Ember API"
    : "Ember (key required)";
}
function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () =>
      reject(Error("The selected image could not be read."));
    reader.readAsDataURL(file);
  });
}
$("searchForm").onsubmit = async (event) => {
  event.preventDefault();
  if (live || caseBusy || !$("searchForm").reportValidity()) return;
  const file = $("imageFile").files[0],
    query = $("targetQuery").value.trim(),
    budget = Number($("callBudget").value),
    depth = Number($("maxDepth").value),
    mode = $("searchMode").value,
    policy = $("searchPolicy").value,
    rate =
      $("costPerCall").value.trim() === ""
        ? null
        : Number($("costPerCall").value);
  if ((!file && !selectedCaseId) || !query) {
    showError("Choose an image or dataset example and enter a target query.");
    return;
  }
  if (file && file.size > 80 * 1024 * 1024) {
    showError("Choose an image smaller than 80 MiB.");
    return;
  }
  if (
    !Number.isInteger(budget) ||
    budget < 1 ||
    budget > 100 ||
    !Number.isInteger(depth) ||
    depth < 0 ||
    depth > 8 ||
    (rate !== null && (!Number.isFinite(rate) || rate < 0))
  ) {
    showError(
      "Use a budget of 1–100, a depth of 0–8, and a nonnegative cost estimate.",
    );
    return;
  }
  if (mode === "ember" && !emberAvailable) {
    showError("Set META_MODEL_API_KEY on the server to use Ember.");
    return;
  }
  live = true;
  stop();
  controls();
  $("searchFields").disabled = true;
  $("startSearch").disabled = true;
  $("startSearch").textContent = "Searching…";
  $("error").style.display = "none";
  $("runState").textContent = "Uploading image and preparing the search…";
  let began = false,
    finished = false,
    reader;
  try {
    const response = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...(selectedCaseId
          ? { case_id: selectedCaseId }
          : { image_base64: await readBase64(file) }),
        query,
        budget,
        mode,
        policy,
        max_depth: depth,
        cost_per_call: rate,
      }),
    });
    if (!response.ok) {
      let message = `Search request failed (${response.status}).`;
      try {
        message = (await response.json()).error || message;
      } catch {}
      throw Error(message);
    }
    if (!response.body) throw Error("This browser cannot read live updates.");
    reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    async function consume(line) {
      if (!line.trim()) return;
      const message = JSON.parse(line);
      if (message.type === "start") {
        if (began) throw Error("The server started this search twice.");
        const source = await loadImage(message.image_url);
        if (
          message.run.image_size[0] !== source.width ||
          message.run.image_size[1] !== source.height
        )
          throw Error("Live image dimensions do not match the search.");
        run = { ...message.run, trajectory: [] };
        image = source;
        began = true;
        clearView();
        metadata();
        emptyInspection();
        resize();
        $("settings").open = false;
        $("runState").textContent =
          "Search running. Waiting for the first assessment…";
      } else if (message.type === "inspection") {
        if (!began) throw Error("An inspection arrived before the image.");
        validateEntry(message.inspection, image);
        run.trajectory.push(message.inspection);
        select(run.trajectory.length - 1);
        $("runState").textContent =
          `Inspecting region ${message.inspection.node_id}. ${message.inspection.total_calls} of ${budget} attempts used.`;
        await new Promise((resolve) => requestAnimationFrame(resolve));
      } else if (message.type === "complete") {
        if (!began) throw Error("Search completed without an image.");
        for (const entry of message.result.trajectory)
          validateEntry(entry, image);
        run = { ...run, ...message.result };
        finished = true;
        if (run.trajectory.length) select(run.trajectory.length - 1);
        $("runState").textContent =
          run.stop_reason === "target_verified"
            ? `Stopped after verification: target confirmed at ${Math.round(run.confidence * 100)}% confidence. Used ${run.total_calls} of ${budget} allowed calls.`
            : `${run.stop_reason === "search_exhausted" ? "All available region inspections completed" : "Budget reached"}: ${run.total_calls} attempts. ${run.target_detected ? "A detection was reported below the stopping threshold." : "No verified target."} Replay the search below.`;
      } else if (message.type === "error") {
        if (began && Number.isInteger(message.total_calls)) {
          failureCalls = message.total_calls;
          run.total_calls = message.total_calls;
          updateTelemetry(run.trajectory.at(-1), failureCalls);
        }
        throw Error(message.message || "The search failed.");
      }
    }
    while (true) {
      const { value, done } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      let end;
      while ((end = pending.indexOf("\n")) >= 0) {
        const line = pending.slice(0, end);
        pending = pending.slice(end + 1);
        await consume(line);
      }
      if (done) {
        if (pending.trim()) await consume(pending);
        break;
      }
    }
    if (!finished)
      throw Error("The connection ended before the search completed.");
  } catch (error) {
    showError(`Search failed: ${error.message}`);
    $("runState").textContent = began
      ? "Search stopped. Completed observations remain available for replay."
      : "Search could not start. Check the settings and try again.";
    if (began && !run.trajectory.length) {
      $("status").textContent = "No completed inspections";
      $("reason").textContent = error.message;
    }
    if (reader)
      try {
        await reader.cancel();
      } catch {}
  } finally {
    live = false;
    $("searchFields").disabled = false;
    $("emberOption").disabled = !emberAvailable;
    $("startSearch").disabled = false;
    $("startSearch").textContent = "Start search";
    controls();
    if (began) updateTelemetry(run.trajectory[index], failureCalls);
  }
};
function updateCaseAction() {
  const item = showcase?.cases?.find((c) => c.id === $("casePicker").value);
  $("loadCase").textContent = item?.replay_url ? "Run" : "Load example";
}
async function loadShowcase() {
  try {
    const response = await fetch("/showcase.json", { cache: "no-store" });
    if (!response.ok) throw Error("Dataset examples are unavailable.");
    const data = await response.json();
    if (!Array.isArray(data.cases)) throw Error("Invalid example catalog.");
    showcase = data;
    const total = data.expected_samples ?? 50,
      done = data.evaluated_samples ?? 0,
      ready = data.status === "ready";
    $("benchmarkStatus").textContent = ready
      ? `Full evaluation: ${done}/${total}`
      : data.status === "incomplete"
        ? `Evaluation incomplete: ${done}/${total}`
        : `Evaluation pending: ${done}/${total}`;
    $("showcaseTitle").textContent = ready
      ? "Saved searches"
      : "Demo candidates";
    $("casePicker").replaceChildren(
      ...data.cases.map((item) => {
        const option = document.createElement("option");
        option.value = item.id;
        option.textContent = item.title || item.query;
        return option;
      }),
    );
    if (!data.cases.length) {
      const option = document.createElement("option");
      option.textContent = ready
        ? "No qualifying successful demos"
        : "No dataset examples available";
      $("casePicker").append(option);
    }
    updateCaseAction();
  } catch (error) {
    $("benchmarkStatus").textContent = "Evaluation status unavailable";
  } finally {
    controls();
  }
}
async function loadCase() {
  if (initializing || live || caseBusy) return;
  const item = showcase?.cases?.find((c) => c.id === $("casePicker").value);
  if (!item) return;
  let autoplay = false;
  caseBusy = true;
  stop();
  controls();
  $("startSearch").disabled = true;
  $("error").style.display = "none";
  $("runState").textContent = "Loading the original dataset image…";
  try {
    const response = await fetch(item.replay_url || item.case_url, {
      cache: "no-store",
    });
    if (!response.ok) throw Error("The selected example could not be loaded.");
    const data = await response.json();
    const source = await loadImage(data.image_url || item.image_url);
    if (
      !Array.isArray(data.image_size) ||
      data.image_size[0] !== source.width ||
      data.image_size[1] !== source.height
    )
      throw Error("Example image dimensions do not match its metadata.");
    if (!Array.isArray(data.trajectory))
      throw Error("Invalid example trajectory.");
    for (const entry of data.trajectory) validateEntry(entry, source);
    if (item.replay_url && !data.trajectory.length)
      throw Error("The measured demo has no recorded inspections.");
    run = data;
    image = source;
    index = 0;
    selectedCaseId = item.id;
    clearView();
    metadata();
    $("imageFile").value = "";
    $("imageFile").required = false;
    $("targetQuery").value = item.query;
    $("callBudget").value = data.budget || 12;
    $("sourceSelection").hidden = false;
    $("sourceSelection").textContent =
      `Selected dataset image: ${item.id}. Choose a file to replace it.`;
    modeHelp();
    resize();
    if (item.replay_url) {
      run.replay = true;
      metadata();
      $("follow").checked = true;
      $("settings").open = false;
      select(0);
      autoplay = true;
      $("runState").textContent = `Inspecting: ${item.query}.`;
    } else {
      emptyInspection();
      $("status").textContent = "Ready to search";
      $("reason").textContent = item.question
        ? `Reference task: ${item.question}`
        : "This candidate has a reference target but has not been evaluated by the model.";
      $("patchSize").textContent = "Original image";
      $("focusLabel").textContent = "Dataset preview";
      $("runState").textContent =
        "Candidate loaded. Open New search to run it; this preview is not a successful model result.";
      draw();
    }
  } catch (error) {
    showError(`Unable to load example: ${error.message}`);
    $("runState").textContent = "Select another example or upload an image.";
  } finally {
    caseBusy = false;
    $("startSearch").disabled = false;
    controls();
    if (autoplay) play();
  }
}
$("casePicker").onchange = updateCaseAction;
$("loadCase").onclick = loadCase;
$("imageFile").onchange = () => {
  if ($("imageFile").files.length) {
    selectedCaseId = null;
    $("imageFile").required = true;
    $("sourceSelection").hidden = true;
    modeHelp();
  }
};
$("probabilityOverlay").onchange = () => {
  draw();
  drawProbabilityMap();
};
$("showPrediction").onchange = () => {
  renderCrop();
  draw();
};
probabilityCanvas.onclick = (event) => {
  if (!probabilityTransform || !isBayesian()) return;
  const bounds = probabilityCanvas.getBoundingClientRect(),
    t = probabilityTransform,
    x = (event.clientX - bounds.left - t.x) / t.scale,
    y = (event.clientY - bounds.top - t.y) / t.scale;
  const region = probabilityRegions(run.trajectory[index]).find(
    (r) => x >= r.bbox[0] && x < r.bbox[2] && y >= r.bbox[1] && y < r.bbox[3],
  );
  if (region) {
    selectTree(region.id);
    drawProbabilityMap();
  }
};
function manual() {
  truthFocused = false;
  camera = null;
  $("follow").checked = false;
}
$("play").onclick = play;
$("prev").onclick = () => {
  stop();
  select(index - 1);
};
$("truth").onchange = toggleTruth;
$("fit").onclick = () => {
  manual();
  zoom = 1;
  pan = { x: 0, y: 0 };
  draw();
};
$("follow").onchange = () => {
  truthFocused = false;
  lastDetection = null;
  if ($("follow").checked && run?.trajectory.length) select(index);
};
function zoomBy(f) {
  manual();
  zoom = Math.max(0.5, Math.min(45, zoom * f));
  draw();
}
$("zoomIn").onclick = () => zoomBy(1.4);
$("zoomOut").onclick = () => zoomBy(1 / 1.4);
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    zoomBy(Math.exp(-e.deltaY * 0.001));
  },
  { passive: false },
);
canvas.onpointerdown = (e) => {
  manual();
  drag = { x: e.clientX, y: e.clientY };
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
  if (drag) {
    pan.x += e.clientX - drag.x;
    pan.y += e.clientY - drag.y;
    drag = { x: e.clientX, y: e.clientY };
    draw();
  }
};
canvas.onpointerup = canvas.onpointercancel = () => (drag = null);
document.addEventListener("keydown", (e) => {
  if (
    live ||
    ["INPUT", "SELECT", "BUTTON", "TEXTAREA", "SUMMARY"].includes(
      document.activeElement.tagName,
    )
  )
    return;
  if (e.code === "Space") {
    e.preventDefault();
    play();
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    stop();
    select(index - 1);
  }
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) wake();
});
motion.addEventListener("change", () => wake());
new ResizeObserver(resize).observe($("viewport"));
new ResizeObserver(() => drawProbabilityMap()).observe($("decisionViewport"));
controls();
Promise.all([load(), configure(), loadShowcase()]).finally(() => {
  initializing = false;
  controls();
  $("startSearch").disabled = false;
  $("runState").textContent =
    "Choose a sample to begin, or open New search to upload an image.";
});
