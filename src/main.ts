import "cm-chessboard/assets/chessboard.css";
import "cm-chessboard/assets/extensions/markers/markers.css";
import "./style.css";
import { Chessboard, BORDER_TYPE, POINTER_EVENTS } from "cm-chessboard/src/Chessboard.js";
import { Markers, MARKER_TYPE } from "cm-chessboard/src/extensions/markers/Markers.js";
import { fromFile, snapshot, startCamera, stopCamera, type Still } from "./capture";
import { CornerEditor } from "./corners";
import { warpBoard } from "./homography";
import {
  buildFen,
  checkPosition,
  chesscomUrl,
  emptyGrid,
  getPiece,
  lichessUrl,
  possibleCastling,
  rotateClockwise,
  setPiece,
  startGrid,
  toPlacement,
  type Castling,
  type Color,
  type Grid,
  type Piece,
} from "./position";

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const WARP_SIZE = 512;

// ---------- screens ----------
type Screen = "capture" | "corners" | "edit";
function show(screen: Screen) {
  for (const s of ["capture", "corners", "edit"] as Screen[]) $(`#screen-${s}`).hidden = s !== screen;
  if (screen === "capture") openCamera();
  else closeCamera();
  window.scrollTo(0, 0);
}

// ---------- capture ----------
const video = $<HTMLVideoElement>("#video");
const shutter = $<HTMLButtonElement>("#shutter");
const cameraMsg = $("#camera-msg");
let stream: MediaStream | null = null;

async function openCamera() {
  if (stream) return;
  cameraMsg.hidden = true;
  shutter.disabled = true;
  try {
    stream = await startCamera(video);
    shutter.disabled = false;
  } catch (err) {
    const denied = err instanceof DOMException && err.name === "NotAllowedError";
    cameraMsg.textContent = denied
      ? "Camera access was blocked. Allow it in your browser settings, or upload a photo instead."
      : "Couldn't open the camera. You can upload a photo instead.";
    cameraMsg.hidden = false;
  }
}

function closeCamera() {
  stopCamera(stream);
  stream = null;
  video.srcObject = null;
}

shutter.addEventListener("click", () => {
  if (video.videoWidth) goToCorners(snapshot(video));
});

$<HTMLInputElement>("#upload").addEventListener("change", async (e) => {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = "";
  if (!file) return;
  try {
    goToCorners(await fromFile(file));
  } catch {
    alert("That file couldn't be opened as an image.");
  }
});

$("#skip-photo").addEventListener("click", () => openEditor(null));

// ---------- corners ----------
let still: Still | null = null;
let cornerEditor: CornerEditor | null = null;

function goToCorners(image: Still) {
  still = image;
  show("corners");
  cornerEditor?.destroy();
  cornerEditor = new CornerEditor($<HTMLCanvasElement>("#corner-canvas"), image);
}

$("#retake").addEventListener("click", () => show("capture"));
$("#corners-done").addEventListener("click", () => {
  if (!still || !cornerEditor) return;
  let warped: HTMLCanvasElement;
  try {
    warped = warpBoard(still, cornerEditor.orderedCorners(), WARP_SIZE);
  } catch {
    alert("Those corners don't form a board. Spread the four dots out onto the board's corners.");
    return;
  }
  openEditor(warped);
});

// ---------- editor ----------
type Tool = Piece | "erase";
const state = {
  grid: emptyGrid() as Grid,
  turn: "w" as Color,
  castlingOff: { K: false, Q: false, k: false, q: false } as Castling,
  viewAs: "w" as Color,
  rotation: 0, // quarter turns applied to the reference photo
  tool: "wp" as Tool,
  photo: null as HTMLCanvasElement | null,
};

const board = new Chessboard($("#board"), {
  assetsUrl: "./assets/",
  style: { borderType: BORDER_TYPE.frame, showCoordinates: true, animationDuration: 0 },
  extensions: [{ class: Markers, props: { autoMarkers: null } }],
});
board.enableSquareSelect(POINTER_EVENTS.pointerdown, ({ square }) => {
  if (!square) return;
  const current = getPiece(state.grid, square);
  const next = state.tool === "erase" || current === state.tool ? null : state.tool;
  state.grid = setPiece(state.grid, square, next);
  render();
});

// Palette
const palette = $("#palette");
const PALETTE: Tool[] = ["wk", "wq", "wr", "wb", "wn", "wp", "erase", "bk", "bq", "br", "bb", "bn", "bp"];
for (const tool of PALETTE) {
  const btn = document.createElement("button");
  btn.dataset.tool = tool;
  if (tool === "erase") {
    btn.className = "erase";
    btn.textContent = "Clear";
    btn.title = "Clear squares";
    btn.style.gridRow = "1 / span 2";
    btn.style.gridColumn = "7";
    btn.style.aspectRatio = "auto";
  } else {
    if (tool[0] === "b") btn.classList.add("dark-row");
    btn.title = tool;
    btn.innerHTML = `<svg viewBox="0 0 40 40"><use href="./assets/pieces/standard.svg#${tool}"></use></svg>`;
  }
  btn.addEventListener("click", () => {
    state.tool = tool;
    renderPalette();
  });
  palette.append(btn);
}
function renderPalette() {
  palette.querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
    b.classList.toggle("on", b.dataset.tool === state.tool);
  });
}

// Side to move
document.querySelectorAll<HTMLButtonElement>("[data-turn]").forEach((btn) =>
  btn.addEventListener("click", () => {
    state.turn = btn.dataset.turn as Color;
    render();
  }),
);

// Castling: shown as allowed when the placement permits it, unless the user unticked it.
const castleBoxes = document.querySelectorAll<HTMLInputElement>("[data-castle]");
castleBoxes.forEach((box) =>
  box.addEventListener("change", () => {
    state.castlingOff[box.dataset.castle as keyof Castling] = !box.checked;
    render();
  }),
);

$("#rotate").addEventListener("click", () => {
  state.grid = rotateClockwise(state.grid);
  state.rotation = (state.rotation + 1) % 4;
  render();
});
$("#flip").addEventListener("click", () => {
  state.viewAs = state.viewAs === "w" ? "b" : "w";
  board.setOrientation(state.viewAs);
  render();
});
$("#start-pos").addEventListener("click", () => {
  state.grid = startGrid();
  state.turn = "w";
  state.castlingOff = { K: false, Q: false, k: false, q: false };
  render();
});
$("#clear").addEventListener("click", () => {
  state.grid = emptyGrid();
  render();
});
$("#new-photo").addEventListener("click", () => show("capture"));

function currentFen(): string {
  const possible = possibleCastling(state.grid);
  const castling = {} as Castling;
  for (const k of ["K", "Q", "k", "q"] as const) castling[k] = possible[k] && !state.castlingOff[k];
  return buildFen(state.grid, state.turn, castling);
}

const toast = $("#toast");
let toastTimer = 0;
function say(text: string) {
  toast.textContent = text;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (toast.textContent = ""), 6000);
}

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

$("#to-lichess").addEventListener("click", () => {
  window.open(lichessUrl(currentFen(), state.viewAs), "_blank", "noopener");
});
$("#to-chesscom").addEventListener("click", () => {
  window.open(chesscomUrl(currentFen(), state.viewAs), "_blank", "noopener");
});
$("#copy-fen").addEventListener("click", async () => {
  say((await copyText(currentFen())) ? "FEN copied." : "Couldn't copy. Select the FEN text below instead.");
});

function render() {
  board.setPosition(toPlacement(state.grid));
  renderPalette();

  document.querySelectorAll<HTMLButtonElement>("[data-turn]").forEach((b) => {
    b.classList.toggle("on", b.dataset.turn === state.turn);
  });

  const possible = possibleCastling(state.grid);
  castleBoxes.forEach((box) => {
    const k = box.dataset.castle as keyof Castling;
    box.disabled = !possible[k];
    box.checked = possible[k] && !state.castlingOff[k];
  });

  $("#flip").textContent = state.viewAs === "w" ? "View as Black" : "View as White";

  const { errors, warnings } = checkPosition(state.grid, state.turn);
  board.removeMarkers();
  for (const e of errors) for (const sq of e.squares) board.addMarker(MARKER_TYPE.frameDanger, sq);
  for (const w of warnings) for (const sq of w.squares) board.addMarker(MARKER_TYPE.frame, sq);
  const list = $("#problems");
  list.replaceChildren(
    ...errors.map((e) => li(e.message, "error")),
    ...warnings.map((w) => li(w.message, "warning")),
  );

  const blocked = errors.length > 0;
  for (const id of ["#to-lichess", "#to-chesscom", "#copy-fen"]) $<HTMLButtonElement>(id).disabled = blocked;
  $("#fen").textContent = blocked ? "Fix the problems above to get a FEN." : currentFen();

  drawReference();
}

function li(text: string, cls: string) {
  const el = document.createElement("li");
  el.className = cls;
  el.textContent = text;
  return el;
}

/** The flattened photo, turned to match the digital board's orientation. */
function drawReference() {
  const wrap = $("#ref-wrap");
  wrap.hidden = !state.photo;
  if (!state.photo) return;
  const c = $<HTMLCanvasElement>("#ref");
  c.width = c.height = WARP_SIZE;
  const ctx = c.getContext("2d")!;
  const turns = (state.rotation + (state.viewAs === "b" ? 2 : 0)) % 4;
  ctx.save();
  ctx.translate(WARP_SIZE / 2, WARP_SIZE / 2);
  ctx.rotate((turns * Math.PI) / 2);
  ctx.drawImage(state.photo, -WARP_SIZE / 2, -WARP_SIZE / 2);
  ctx.restore();
}

function openEditor(photo: HTMLCanvasElement | null) {
  state.photo = photo;
  state.rotation = 0;
  show("edit");
  render();
}

show("capture");
