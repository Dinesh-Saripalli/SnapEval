// Getting a still image: live camera with a shutter, or a photo from the gallery.
const MAX_SIDE = 1600; // keeps warping fast on phones without losing square detail

export type Still = HTMLCanvasElement;

function toCanvas(source: CanvasImageSource, w: number, h: number): Still {
  const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
  const c = document.createElement("canvas");
  c.width = Math.round(w * scale);
  c.height = Math.round(h * scale);
  c.getContext("2d")!.drawImage(source, 0, 0, c.width, c.height);
  return c;
}

export async function startCamera(video: HTMLVideoElement): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser can't open the camera here.");
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1920 } },
  });
  video.srcObject = stream;
  await video.play();
  return stream;
}

export function stopCamera(stream: MediaStream | null) {
  stream?.getTracks().forEach((t) => t.stop());
}

export function snapshot(video: HTMLVideoElement): Still {
  return toCanvas(video, video.videoWidth, video.videoHeight);
}

export async function fromFile(file: File): Promise<Still> {
  // createImageBitmap applies the photo's EXIF rotation, so phone pictures come out upright.
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  const still = toCanvas(bmp, bmp.width, bmp.height);
  bmp.close();
  return still;
}
