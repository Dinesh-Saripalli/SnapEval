// Copy the SVG sprites cm-chessboard loads at runtime into public/ (its CSS is bundled by Vite).
import { cpSync, rmSync } from "node:fs";

const board = "node_modules/cm-chessboard/assets";
rmSync("public/assets", { recursive: true, force: true });
for (const file of ["pieces/standard.svg", "extensions/markers/markers.svg"]) {
  cpSync(`${board}/${file}`, `public/assets/${file}`);
}

