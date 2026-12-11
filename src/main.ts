import "cm-chessboard/assets/chessboard.css";
import "cm-chessboard/assets/extensions/markers/markers.css";
import "./style.css";
import { Chessboard, BORDER_TYPE, POINTER_EVENTS } from "cm-chessboard/src/Chessboard.js";
import { Markers, MARKER_TYPE } from "cm-chessboard/src/extensions/markers/Markers.js";
import { fromFile, snapshot, startCamera, stopCamera, type Still } from "./capture";
import { CornerEditor } from "./corners";
import { detectBoard, grayFromCanvas, type Detection } from "./detect";
import { cameraElevation, warpBoard, type Point } from "./homography";
import { loadModel, recognize, recognizerHelp } from "./recognize";
import {
  buildFen,
  checkPosition,
  chesscomUrl,
  emptyGrid,
  getPiece,
  lichessUrl,
  orientationFromPieces,
  possibleCastling,
  rcToSquare,
  rotateClockwise,
  setPiece,
  squareToRC,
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
  if (video.videoWidth) findBoard(snapshot(video));
});

$<HTMLInputElement>("#upload").addEventListener("change", async (e) => {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = "";
  if (!file) return;
  try {
    findBoard(await fromFile(file));
  } catch {
    alert("That file couldn't be opened as an image.");
  }
});

$("#skip-photo").addEventListener("click", () => {
  still = null;
  boardCorners = null;
  state.unsure = noFlags();
  openEditor(null, true);
});

// ---------- finding the board ----------
let still: Still | null = null;
let boardCorners: Point[] | null = null; // in `still` pixels, clockwise from top-left
const busy = $("#busy");

function setBusy(text: string | null) {
  busy.hidden = text === null;
  if (text) $("#busy-text").textContent = text;
}

const rotateFlags = (g: boolean[][]) => g.map((row, r) => row.map((_, c) => g[7 - c][r]));
const noFlags = () => Array.from({ length: 8 }, () => Array<boolean>(8).fill(false));

/** Recognize the pieces, turn the board so White is at the bottom, and open the editor. */
async function readPieces(image: Still, corners: Point[], intro = "") {
  const warped = warpBoard(image, corners, WARP_SIZE);
  setBusy("Reading the pieces…");
  const notes = intro ? [intro] : [];
  let turns = 0;
  let askWhere = false;
  try {
    const rec = await recognize(image, corners);
    const orient = orientationFromPieces(rec.grid);
    turns = orient.turns;
    // Kept in the photo's orientation here; setTurns() below turns it so White is on ranks 1-2.
    state.grid = rec.grid;
    state.unsure = rec.unsure;
    const n = rec.unsure.flat().filter(Boolean).length;
    if (n) notes.push(`Check the ${n} circled square${n > 1 ? "s" : ""}.`);
    askWhere = orient.confidence < 0.5;
    // On our test photos, shots from above 55 degrees had about 4x fewer misread pieces than lower ones.
    if (cameraElevation(corners, image.width, image.height) < 50)
      notes.push("Tip: hold the phone higher, more above the board. Pieces are read far more reliably from above.");
  } catch (err) {
    console.error(err);
    state.grid = emptyGrid();
    state.unsure = noFlags();
    notes.push(`${recognizerHelp(err)} Until then, set up the pieces by hand.`);
  }
  state.turn = "w";
  state.castlingOff = { K: false, Q: false, k: false, q: false };
  setBusy(null);
  openEditor(warped, true);
  setTurns(turns);
  // Unsure which side is White's: ask first; the side-view question waits for that answer.
  $("#ask-white").hidden = !askWhere;
  if (askWhere) $("#ask-view").hidden = true;
  say(notes.join(" "), 12000);
}

/** Try to find the board; skip the corner step when the detector is confident. */
function findBoard(image: Still) {
  still = image;
  loadModel().catch(() => {}); // start the download while the board is found
  setBusy("Finding the board…");
  // Let the "Finding the board" message paint before the (synchronous) detector runs.
  setTimeout(() => {
    let found: Detection | null = null;
    try {
      const { gray, scale } = grayFromCanvas(image);
      found = detectBoard(gray);
      if (found) found.corners = found.corners.map((p) => ({ x: p.x / scale, y: p.y / scale }));
    } catch (err) {
      console.error(err);
    }
    setBusy(null);
    if (found?.ok) {
      boardCorners = found.corners;
      readPieces(image, found.corners, "Board found automatically. If the photo below looks skewed, tap Adjust corners.");
    } else {
      // Only offer the guess when it rests on real grid lines; otherwise start from the default square.
      const plausible = found && found.rows >= 4 && found.cols >= 4;
      goToCorners(plausible ? found!.corners : null, plausible ? "unsure" : "missed");
    }
  }, 30);
}

// ---------- corners ----------
let cornerEditor: CornerEditor | null = null;
let adjusting = false; // true when the corner screen was opened from the editor

function goToCorners(initial: Point[] | null, reason: "unsure" | "missed" | "adjust") {
  if (!still) return;
  adjusting = reason === "adjust";
  const msg = $("#corners-msg");
  msg.textContent =
    reason === "missed"
      ? "Couldn't find the board automatically. Drag the four dots onto its corners."
      : reason === "unsure"
        ? "Not sure this is right. Check the green grid sits on the squares and fix any dots that are off."
        : "";
  msg.hidden = reason === "adjust";
  $("#retake").textContent = adjusting ? "Cancel" : "Retake";
  show("corners");
  cornerEditor?.destroy();
  cornerEditor = new CornerEditor($<HTMLCanvasElement>("#corner-canvas"), still, initial ?? undefined);
}

$("#retake").addEventListener("click", () => {
  if (adjusting) show("edit");
  else show("capture");
});
$("#corners-done").addEventListener("click", () => {
  if (!still || !cornerEditor) return;
  const corners = cornerEditor.orderedCorners();
  let warped: HTMLCanvasElement;
  try {
    warped = warpBoard(still, corners, WARP_SIZE);
  } catch {
    alert("Those corners don't form a board. Spread the four dots out onto the board's corners.");
    return;
  }
  boardCorners = corners;
  if (adjusting) openEditor(warped, false);
  else readPieces(still, corners);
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
  /** Squares the recognizer was least sure about; circled until the user touches them. */
  unsure: Array.from({ length: 8 }, () => Array<boolean>(8).fill(false)) as boolean[][],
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
  const [r, c] = squareToRC(square);
  state.unsure[r][c] = false;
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

/**
 * Turn the position so that `turns` clockwise quarter turns separate it from the photo (the photo's
 * bottom edge is the side the camera was on), then view it from where the camera was: from White's
 * side as White, from Black's side as Black, and from the side as White unless the user picks Black.
 * Squares the user already edited turn with the rest.
 */
function setTurns(turns: number) {
  turns = ((turns % 4) + 4) % 4;
  for (let i = 0; i < (turns - state.rotation + 4) % 4; i++) {
    state.grid = rotateClockwise(state.grid);
    state.unsure = rotateFlags(state.unsure);
  }
  state.rotation = turns;
  // After `turns` turns the camera's edge sits at: 0 bottom (White), 1 left, 2 top (Black), 3 right.
  setView(turns === 2 ? "b" : "w");
  $("#ask-view").hidden = turns % 2 === 0;
}

function setView(color: Color) {
  state.viewAs = color;
  board.setOrientation(color);
  document.querySelectorAll<HTMLButtonElement>("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === color));
  render();
}

$("#rotate").addEventListener("click", () => {
  $("#ask-white").hidden = true;
  setTurns(state.rotation + 1);
});
document.querySelectorAll<HTMLButtonElement>("[data-view]").forEach((btn) =>
  btn.addEventListener("click", () => setView(btn.dataset.view as Color)),
);
// Where White sat, seen from the camera -> clockwise quarter turns from the photo to White-at-bottom.
const WHITE_AT: Record<string, number> = { near: 0, right: 1, far: 2, left: 3 };
document.querySelectorAll<HTMLButtonElement>("[data-white]").forEach((btn) =>
  btn.addEventListener("click", () => {
    $("#ask-white").hidden = true;
    setTurns(WHITE_AT[btn.dataset.white!]);
  }),
);
$("#flip").addEventListener("click", () => setView(state.viewAs === "w" ? "b" : "w"));
$("#start-pos").addEventListener("click", () => {
  state.grid = startGrid();
  state.unsure = noFlags();
  state.turn = "w";
  state.castlingOff = { K: false, Q: false, k: false, q: false };
  render();
});
$("#clear").addEventListener("click", () => {
  state.grid = emptyGrid();
  state.unsure = noFlags();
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
function say(text: string, ms = 6000) {
  toast.textContent = text;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (toast.textContent = ""), ms);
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
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++) if (state.unsure[r][c]) board.addMarker(MARKER_TYPE.circle, rcToSquare(r, c));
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

/** `fresh` is a new photo; otherwise only the corners changed and the edited position stays. */
function openEditor(photo: HTMLCanvasElement | null, fresh: boolean) {
  state.photo = photo;
  if (fresh) state.rotation = 0;
  if (fresh || !photo) $("#ask-white").hidden = $("#ask-view").hidden = true;
  for (const id of ["#adjust-corners", "#save-example", "#model-note"]) $(id).hidden = !photo;
  show("edit");
  render();
}

$("#adjust-corners").addEventListener("click", () => goToCorners(boardCorners, "adjust"));

/**
 * Download the photo, its corners and the corrected position as one JSON file, for
 * ml/finetune.py (put it in training-data/examples/). Labels are stored in the photo's own
 * orientation, so the user's rotations are undone first.
 */
$("#save-example").addEventListener("click", () => {
  if (!still || !boardCorners) return;
  let grid = state.grid;
  for (let i = 0; i < (4 - state.rotation) % 4; i++) grid = rotateClockwise(grid);
  const example = {
    version: 1,
    created: new Date().toISOString(),
    corners: boardCorners.map((p) => [Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10]),
    rows: toPlacement(grid).split("/"),
    image: still.toDataURL("image/jpeg", 0.92),
  };
  const stamp = example.created.replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(example)], { type: "application/json" }));
  a.download = `snapeval-${stamp}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  say("Saved. Copy the file into training-data/examples on your laptop.");
});

show("capture");
// Fetch the recognizer and compile its GPU shaders while the user frames the shot.
setTimeout(() => loadModel().catch(() => {}), 500);
