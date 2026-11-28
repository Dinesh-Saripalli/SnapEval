declare module "cm-chessboard/src/Chessboard.js" {
  export const COLOR: { white: "w"; black: "b" };
  export const FEN: { start: string; empty: string };
  export const BORDER_TYPE: { none: string; thin: string; frame: string };
  export const POINTER_EVENTS: { pointerdown: string; pointerup: string };
  export class Chessboard {
    constructor(context: HTMLElement, props?: Record<string, unknown>);
    setPosition(fen: string, animated?: boolean): Promise<void>;
    setOrientation(color: "w" | "b", animated?: boolean): Promise<void>;
    enableSquareSelect(
      eventType: string,
      handler: (e: { square: string | null; event: Event }) => void,
    ): void;
    addMarker(type: unknown, square: string): void;
    removeMarkers(type?: unknown, square?: string): void;
  }
}
declare module "cm-chessboard/src/extensions/markers/Markers.js" {
  export const MARKER_TYPE: Record<string, unknown>;
  export class Markers {}
}
