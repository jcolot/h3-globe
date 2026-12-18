import { AP7_ROT, RES0_U_GNOMONIC } from "./h3Math";
import { type DecodeTrace, unitVec } from "./h3Decode";
import { AXIS_CSS, type DecodeStep } from "./decodeAnimation";
import { h, iconButton } from "./dom";

const DIGIT_NAME = ["centre", "k", "j", "jk", "i", "ik", "ij", "unused"];
const MAX_DIM = [2, 0, 14, 0, 98, 0, 686, 0, 4802, 0, 33614, 0, 235298, 0, 1647086, 0, 11529602];

const ijk = (c: number[]) => `(${c.join(", ")})`;
const deg = (AP7_ROT * 180) / Math.PI;

type Field = "mode" | "base" | number | "all" | null;

function highlightFor(step: DecodeStep): Field {
  switch (step.kind) {
    case "icosa":
      return "mode";
    case "base":
      return "base";
    case "digit":
      return step.r;
    case "done":
      return "all";
    default:
      return null;
  }
}

/** The index's 64 bits, one box per bit, grouped by field as H3 lays them out, with one field lit. */
function bitsView(trace: DecodeTrace, field: Field): HTMLElement {
  const index = BigInt(`0x${trace.cell}`);
  const group = (label: string, hi: number, n: number, lit: boolean, unused = false, showLabel = true) => {
    const cells = h("div", { className: "h3-bits-cells" });
    cells.style.gridTemplateColumns = `repeat(${n}, var(--bit))`;
    for (let k = 0; k < n; k++) {
      const b = Number((index >> BigInt(hi - k)) & 1n);
      cells.append(h("span", { className: `h3-bit${b ? " is-one" : ""}`, title: `bit ${hi - k}` }, String(b)));
    }
    return h(
      "div",
      { className: `h3-bits-field${lit ? " is-lit" : ""}${unused ? " is-unused" : ""}`, title: label },
      cells,
      h("div", { className: "h3-bits-label" }, showLabel ? label : ""),
    );
  };
  const all = field === "all";
  return h(
    "div",
    { className: "h3-bits", "aria-label": "Index bits" },
    group("reserved", 63, 1, false, true, false),
    group(`mode ${Number((index >> 59n) & 15n)}`, 62, 4, all || field === "mode"),
    group("edge / vertex", 58, 3, false, true, false),
    group(`res ${trace.res}`, 55, 4, all),
    group(`base cell ${trace.baseCell}`, 51, 7, all || field === "base"),
    ...Array.from({ length: 15 }, (_, i) => {
      const r = i + 1;
      const used = r <= trace.res;
      return group(used ? `r${r} = ${trace.digits[i]}` : `r${r}`, 44 - i * 3, 3, field === r || (all && used), !used);
    }),
  );
}

function text(trace: DecodeTrace, step: DecodeStep): { title: string; body: string } {
  switch (step.kind) {
    case "icosa":
      return {
        title: "The icosahedron",
        body:
          "H3 wraps the Earth in an icosahedron whose 20 faces each touch the sphere at their centre. " +
          "Each face carries its own flat hexagonal lattice. The index says which face, and where on it.",
      };
    case "base": {
      const rot = trace.pentRotated
        ? " Base cell is a pentagon and the leading digit is 5, a deleted direction: every digit is first turned 60° clockwise."
        : "";
      return {
        title: `Base cell ${trace.baseCell} → face ${trace.homeFace}`,
        body:
          `Bits 45–51 hold the base cell, ${trace.baseCell}${trace.pentagon ? " (a pentagon)" : ""}. ` +
          `Its home is face ${trace.homeFace}, at ijk ${ijk(trace.homeIjk)} on the face's res 0 lattice, ` +
          `where i + j + k ≤ 2 covers the face.` +
          rot,
      };
    }
    case "digit": {
      const s = trace.steps[step.r - 1];
      const cls = s.classIII
        ? `Class III: the lattice shrinks by √7 and turns ${deg.toFixed(1)}° (downAp7)`
        : `Class II: the lattice shrinks by √7 and turns back ${deg.toFixed(1)}° (downAp7r)`;
      const move = s.digit
        ? `Digit ${s.digit} (${DIGIT_NAME[s.digit]}) adds unit vector ${ijk(unitVec(s.digit))}: ${ijk(s.ijk)}.`
        : "Digit 0 keeps the centre child.";
      const changed = trace.pentRotated && trace.walked[step.r - 1] !== trace.digits[step.r - 1];
      return {
        title: `Res ${s.r} · digit ${trace.digits[step.r - 1]}${changed ? ` → ${s.digit}` : ""}`,
        body: `${cls}. Parent ${ijk(s.parent)} becomes centre child ${ijk(s.centre)}. ${move}`,
      };
    }
    case "overage": {
      const o = trace.overage!;
      const last = trace.steps[trace.steps.length - 1].ijk;
      return {
        title: `Overage → face ${o.face}`,
        body:
          `${ijk(last)} lies past face ${trace.homeFace}'s edge (i + j + k beyond ${MAX_DIM[trace.res + (trace.res % 2)]} on the Class II grid). ` +
          `H3 rotates and translates it into neighbouring face ${o.face}'s coordinates: ${ijk(o.ijk)}.`,
      };
    }
    case "gnomonic": {
      const [x, y] = trace.hex2d;
      const [gx, gy] = trace.gnomonic;
      const r = Math.hypot(gx, gy);
      const chk = trace.overageCheck;
      const onFace = trace.overage
        ? ""
        : chk
          ? ` i + j + k = ${chk.sum} ≤ ${chk.maxDim}${chk.res !== trace.res ? ` (res ${chk.res} Class II)` : ""}: it stays on face ${trace.face}, no overage.`
          : ` The centre base cell's hierarchy never leaves face ${trace.face}: no overage.`;
      return {
        title: "Gnomonic projection",
        body:
          `ijk ${ijk(trace.ijk)} → hex2d (${x.toFixed(2)}, ${y.toFixed(2)}) → × ${RES0_U_GNOMONIC.toFixed(4)} / √7^${trace.res}` +
          `${trace.res % 2 ? `, turned ${deg.toFixed(1)}°` : ""} → (${gx.toPrecision(5)}, ${gy.toPrecision(5)}) on face ${trace.face}'s plane. ` +
          `A ray through the Earth's centre takes it to the sphere: ${r.toPrecision(5)} Earth radii out is atan → ${((Math.atan(r) * 180) / Math.PI).toPrecision(5)}° from the face centre.` +
          onFace,
      };
    }
    case "done": {
      const [x, y, z] = trace.vec3;
      const lat = (Math.asin(y) * 180) / Math.PI;
      const lng = (Math.atan2(x, z) * 180) / Math.PI;
      return {
        title: "Cell centre",
        body: `${trace.cell} is centred at ${lat.toFixed(6)}, ${lng.toFixed(6)}.`,
      };
    }
  }
}

export interface DecodePanelState {
  trace: DecodeTrace;
  steps: DecodeStep[];
  index: number;
  playing: boolean;
}

export interface DecodePanelActions {
  onIndex: (i: number) => void;
  onPlaying: (p: boolean) => void;
  onClose: () => void;
}

/** The decode panel's contents for one step; rebuilt whenever the step or the play state changes. */
export function decodePanel(state: DecodePanelState, actions: DecodePanelActions): Node[] {
  const { trace, steps, index, playing } = state;
  const step = steps[index];
  const { title, body } = text(trace, step);
  const nodes: Node[] = [
    bitsView(trace, highlightFor(step)),
    h("div", { className: "h3-decode-title" }, title),
    h("p", { className: "h3-decode-body" }, body),
  ];
  if (step.kind === "icosa" || step.kind === "base") {
    const axes = ["i (1, 0, 0)", "j (0, 1, 0)", "k (0, 0, 1)"].map((label, k) => {
      const span = h("span", {}, `→ ${label}`);
      span.style.color = AXIS_CSS[k];
      return span;
    });
    nodes.push(h("div", { className: "h3-decode-axes" }, ...axes, "120° apart; i + j + k = 0, so any two place a cell"));
  }
  const dots = steps.map((_, i) =>
    h("button", {
      type: "button",
      className: `h3-decode-dot${i === index ? " is-on" : ""}${i < index ? " is-past" : ""}`,
      "aria-label": `Step ${i + 1}`,
      onclick: () => actions.onIndex(i),
    }),
  );
  nodes.push(
    h(
      "div",
      { className: "h3-decode-controls" },
      iconButton("⏮\uFE0E", "Previous step", () => actions.onIndex(index - 1), index === 0),
      iconButton(playing ? "⏸\uFE0E" : "▶\uFE0E", playing ? "Pause" : "Play", () => actions.onPlaying(!playing)),
      iconButton("⏭\uFE0E", "Next step", () => actions.onIndex(index + 1), index === steps.length - 1),
      h("span", { className: "h3-decode-dots" }, ...dots),
      iconButton("✕", "Close decode", actions.onClose),
    ),
  );
  return nodes;
}
