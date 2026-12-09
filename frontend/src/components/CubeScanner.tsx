import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, api, type FaceRead, type ScanResult } from "../api";
import { COLOR_NAME, FACE_COLOR, FACES, type Color, type Face } from "../cube";

/** The order faces are scanned in, and how to hold the cube for each. */
const STEPS: { face: Face; how: string; edge: { side: "top" | "bottom"; color: Color } }[] = [
  { face: "F", how: "Hold the cube with white on top and green facing the camera.", edge: { side: "top", color: "W" } },
  { face: "R", how: "Turn the whole cube a quarter turn to the left, so red faces the camera. White stays on top.", edge: { side: "top", color: "W" } },
  { face: "B", how: "Turn it a quarter turn to the left again, so blue faces the camera. White stays on top.", edge: { side: "top", color: "W" } },
  { face: "L", how: "Once more to the left, so orange faces the camera. White stays on top.", edge: { side: "top", color: "W" } },
  {
    face: "U",
    how: "Turn back to green in front, then tip the top of the cube towards the camera so white faces it. Green is now at the bottom.",
    edge: { side: "bottom", color: "G" },
  },
  { face: "D", how: "Tip the cube the other way, so yellow faces the camera and green is at the top.", edge: { side: "top", color: "G" } },
];

const GUIDE = 0.76; // the guide square is this share of the camera view's square
const SHOT = 640; // pixels sent per face

type Shot = { read: FaceRead; url: string };
type Props = { onUse: (r: ScanResult) => void; onClose: () => void };

function cameraError(e: unknown): string {
  const name = (e as { name?: string })?.name;
  if (name === "NotAllowedError" || name === "SecurityError")
    return "Camera access is blocked. Allow the camera for this page in the browser's address bar, or use photos instead.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No camera was found. You can use photos instead.";
  if (name === "NotReadableError") return "The camera is busy in another app. Close it there, or use photos instead.";
  return "The camera couldn't start. You can use photos instead.";
}

export function CubeScanner({ onUse, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const captureBtn = useRef<HTMLButtonElement>(null);
  const [camera, setCamera] = useState<"starting" | "on" | "off">("starting");
  const [cameraNote, setCameraNote] = useState<string | null>(null);
  const [mirror, setMirror] = useState(false);
  const [current, setCurrent] = useState<Face>("F");
  const [shots, setShots] = useState<Partial<Record<Face, Shot>>>({});
  const [result, setResult] = useState<ScanResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [errors, setErrors] = useState<string[]>([]);
  const [said, setSaid] = useState("");
  const [flash, setFlash] = useState(0);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  // open as a modal; the camera runs only while it's open
  useEffect(() => {
    const d = dialog.current;
    if (d && !d.open) d.showModal();
    // Esc: close straight away (the native close event can arrive late); the parent unmounts us
    const cancel = (e: Event) => {
      e.preventDefault();
      onCloseRef.current();
    };
    const closed = () => onCloseRef.current();
    d?.addEventListener("cancel", cancel);
    d?.addEventListener("close", closed);
    let stream: MediaStream | null = null;
    let cancelled = false;
    (async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCamera("off");
        setCameraNote("The camera only works on a secure page (https, or localhost on this computer). You can use photos instead.");
        return;
      }
      try {
        const s = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } },
          audio: false,
        });
        if (cancelled) {
          s.getTracks().forEach((t) => t.stop());
          return;
        }
        stream = s;
        const facing = s.getVideoTracks()[0]?.getSettings().facingMode;
        setMirror(facing !== "environment");
        if (video.current) {
          video.current.srcObject = s;
          await video.current.play().catch(() => undefined);
        }
        setCamera("on");
        captureBtn.current?.focus();
      } catch (e) {
        if (!cancelled) {
          setCamera("off");
          setCameraNote(cameraError(e));
        }
      }
    })();
    return () => {
      cancelled = true;
      d?.removeEventListener("cancel", cancel);
      d?.removeEventListener("close", closed);
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  // free the captured pictures when the scanner closes
  const shotsRef = useRef(shots);
  shotsRef.current = shots;
  useEffect(() => () => Object.values(shotsRef.current).forEach((s) => s && URL.revokeObjectURL(s.url)), []);

  const step = STEPS.find((s) => s.face === current)!;
  const colour = FACE_COLOR[current];
  const done = FACES.filter((f) => shots[f]).length;

  const accept = useCallback(
    async (face: Face, blob: Blob, mode: "guide" | "photo") => {
      setBusy(true);
      setErrors([]);
      try {
        const read = await api.scanFace(blob, mode);
        const url = URL.createObjectURL(blob);
        const next = { ...shotsRef.current, [face]: { read, url } };
        const old = shotsRef.current[face];
        if (old) URL.revokeObjectURL(old.url);
        setShots(next);
        const colours: Partial<Record<string, string[]>> = {};
        for (const f of FACES) if (next[f]) colours[f] = next[f]!.read.colors;
        const r = await api.classifyScan(colours);
        setResult(r);
        const missing = STEPS.find((s) => !next[s.face]);
        if (missing) {
          setCurrent(missing.face);
          setSaid(`${COLOR_NAME[FACE_COLOR[face]]} face read. Next: ${COLOR_NAME[FACE_COLOR[missing.face]].toLowerCase()} face.`);
        } else {
          setSaid(`${COLOR_NAME[FACE_COLOR[face]]} face read. All six faces are read.`);
        }
      } catch (e) {
        setErrors((e as ApiError).errors ?? [String(e)]);
      } finally {
        setBusy(false);
      }
    },
    [],
  );

  const capture = () => {
    const v = video.current;
    if (!v || camera !== "on" || !v.videoWidth || busy) return;
    const m = Math.min(v.videoWidth, v.videoHeight);
    const side = m * GUIDE;
    const c = document.createElement("canvas");
    c.width = c.height = SHOT;
    c.getContext("2d")!.drawImage(v, (v.videoWidth - side) / 2, (v.videoHeight - side) / 2, side, side, 0, 0, SHOT, SHOT);
    setFlash((n) => n + 1);
    setBusy(true);
    c.toBlob((b) => (b ? void accept(current, b, "guide") : setBusy(false)), "image/jpeg", 0.92);
  };

  const fromFile = async (f: File | undefined) => {
    if (!f || busy) return;
    setBusy(true);
    const face = current;
    try {
      const bmp = await createImageBitmap(f);
      const s = Math.min(1, 1000 / Math.max(bmp.width, bmp.height));
      const c = document.createElement("canvas");
      c.width = Math.round(bmp.width * s);
      c.height = Math.round(bmp.height * s);
      c.getContext("2d")!.drawImage(bmp, 0, 0, c.width, c.height);
      c.toBlob((b) => (b ? void accept(face, b, "photo") : setBusy(false)), "image/jpeg", 0.92);
    } catch {
      setErrors(["Cube Cam can't open that file. Use a JPEG or PNG picture."]);
      setBusy(false);
    }
  };

  const close = () => onClose();

  const shot = shots[current];
  const faceLetters = (f: Face) => (result ? result.facelets.slice(FACES.indexOf(f) * 9, FACES.indexOf(f) * 9 + 9) : "?????????");
  const uncertain = new Set(result?.uncertain ?? []);
  const nUnsure = result?.complete ? result.uncertain.length : 0;

  return (
    <dialog ref={dialog} className="scan-dialog" aria-labelledby="scan-h">
      <div className="scan">
        <header className="scan-head">
          <h2 id="scan-h">Scan your cube</h2>
          <button type="button" className="btn-quiet" onClick={close}>
            Close
          </button>
        </header>

        <div className="scan-camera">
          <div className={`scan-view${camera === "on" ? "" : " is-off"}`}>
            <video ref={video} playsInline muted className={mirror ? "is-mirrored" : undefined} aria-label="Camera view" />
            {camera !== "on" && (
              <p className="scan-view-note">{camera === "starting" ? "Starting the camera…" : cameraNote}</p>
            )}
            <div className="scan-guide" aria-hidden="true">
              {Array.from({ length: 9 }, (_, i) => (
                <i key={i} className={i === 4 ? `is-centre c-ring-${colour}` : undefined} />
              ))}
            </div>
            <div className={`scan-edge is-${step.edge.side} c-${step.edge.color}`} aria-hidden="true">
              <span>
                {COLOR_NAME[step.edge.color]} side {step.edge.side === "top" ? "up" : "down"}
              </span>
            </div>
            {flash > 0 && <div key={flash} className="scan-flash" aria-hidden="true" />}
          </div>
        </div>

        <div className="scan-side">
          <p className="scan-count">
            Face {STEPS.findIndex((s) => s.face === current) + 1} of 6
          </p>
          <h3 className="scan-face-title">
            <span className={`scan-chip c-${colour}`} aria-hidden="true" />
            {COLOR_NAME[colour]} face{shot ? " (read)" : ""}
          </h3>
          <p className="scan-how">{step.how}</p>
          <p className="scan-tip">
            Fill the guide with the face, keep it flat to the camera and avoid shine from lamps.
          </p>

          <div className="row-actions">
            <button
              ref={captureBtn}
              type="button"
              className={`btn${result?.complete ? "" : " btn-hot"}`}
              onClick={capture}
              disabled={camera !== "on" || busy}
              aria-busy={busy}
            >
              {busy ? "Reading…" : shot ? `Capture ${COLOR_NAME[colour].toLowerCase()} again` : `Capture ${COLOR_NAME[colour].toLowerCase()}`}
            </button>
            <button type="button" className="btn-quiet" onClick={() => file.current?.click()} disabled={busy}>
              Use a photo
            </button>
            <input
              ref={file}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => {
                void fromFile(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </div>

          <p className="sr-only" aria-live="polite">
            {said}
          </p>
          {errors.length > 0 && (
            <div className="errors" role="alert">
              {errors.map((e, i) => (
                <p key={i}>{e}</p>
              ))}
            </div>
          )}
          {shot && shot.read.warnings.length > 0 && (
            <ul className="scan-warnings">
              {shot.read.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          )}

          {shot && (
            <figure className="scan-shot">
              <div className="scan-shot-pic" style={{ aspectRatio: `${shot.read.width} / ${shot.read.height}` }}>
                <img src={shot.url} alt="" />
                <svg viewBox={`0 0 ${shot.read.width} ${shot.read.height}`} aria-hidden="true">
                  {shot.read.cells.map((cell, k) => {
                    const i = FACES.indexOf(current) * 9 + k;
                    const cx = cell.reduce((a, p) => a + p[0], 0) / 4;
                    const cy = cell.reduce((a, p) => a + p[1], 0) / 4;
                    const r = Math.hypot(cell[1][0] - cell[0][0], cell[1][1] - cell[0][1]) * 0.16;
                    const letter = faceLetters(current)[k];
                    return (
                      <g key={k} className={uncertain.has(i) ? "is-unsure" : undefined}>
                        <polygon points={cell.map((p) => p.join(",")).join(" ")} />
                        <circle cx={cx} cy={cy} r={r} className={`dot c-fill-${letter}`} />
                      </g>
                    );
                  })}
                </svg>
              </div>
              <figcaption>
                What Cube Cam read{shot.read.grid_found ? "" : " (at the guide squares)"}. A dot is the colour it decided on.
              </figcaption>
            </figure>
          )}

          {result?.complete && (
            <div className="scan-result">
              {result.valid ? (
                <p className="scan-ok">
                  All six faces read and they make a real cube.
                  {nUnsure > 0 ? ` ${nUnsure} sticker${nUnsure > 1 ? "s are" : " is"} marked to check.` : ""}
                </p>
              ) : (
                <div className="errors">
                  <p>The colours read don't make a real cube yet.</p>
                  {result.errors.map((e, i) => (
                    <p key={i}>{e}</p>
                  ))}
                  <p>Scan the marked faces again, or use these colours and fix the stickers on the net.</p>
                </div>
              )}
              {result.notes.length > 0 && (
                <ul className="scan-warnings">
                  {result.notes.map((n, i) => (
                    <li key={i}>{n}</li>
                  ))}
                </ul>
              )}
              <button type="button" className="btn btn-hot" onClick={() => onUse(result)}>
                Use these colours
              </button>
            </div>
          )}
          {result && !result.complete && result.notes.length > 0 && (
            <ul className="scan-warnings">
              {result.notes.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          )}
        </div>

        <ol className="scan-faces" aria-label="Faces">
          {STEPS.map(({ face }) => {
            const letters = faceLetters(face);
            const fi = FACES.indexOf(face);
            const read = !!shots[face];
            return (
              <li key={face}>
                <button
                  type="button"
                  className={`scan-face${face === current ? " is-current" : ""}`}
                  aria-current={face === current ? "step" : undefined}
                  onClick={() => setCurrent(face)}
                >
                  <span className="mini-face" aria-hidden="true">
                    {Array.from({ length: 9 }, (_, k) => {
                      const l = read ? letters[k] : k === 4 ? FACE_COLOR[face] : "?";
                      return (
                        <i
                          key={k}
                          className={`${l === "?" ? "c-none" : `c-${l}`}${read && uncertain.has(fi * 9 + k) ? " is-unsure" : ""}`}
                        />
                      );
                    })}
                  </span>
                  <span className="scan-face-name">
                    {COLOR_NAME[FACE_COLOR[face]]}
                    <span className="scan-face-state">{read ? "read" : "to scan"}</span>
                  </span>
                </button>
              </li>
            );
          })}
        </ol>
        {done > 0 && !result?.complete && (
          <p className="scan-partial">
            {done} of 6 read.{" "}
            <button type="button" className="link" onClick={() => result && onUse(result)}>
              Use what's read so far
            </button>{" "}
            and fill the rest on the net.
          </p>
        )}
      </div>
    </dialog>
  );
}
