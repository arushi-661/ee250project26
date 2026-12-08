/*
 * Webcam dodging: MediaPipe Pose finds your body in the webcam image, and
 * simple rules turn it into lean left / lean right / duck / shield.
 *
 * Press C in the game to turn the camera on (and again to recalibrate).
 *
 * How a dodge is decided
 *   1. Calibration: stand normally for 3 seconds. We save where the middle
 *      of your shoulders is, how wide your shoulders are, and how long your
 *      torso is (shoulders to hips).
 *   2. Every frame we compare your body to that:
 *        lean  = shoulder middle moved sideways more than LEAN x shoulder width
 *        duck  = shoulder middle dropped more than DUCK x torso length
 *        shield= one wrist is above your nose
 *        nova  = BOTH wrists above your nose (fires the Nova when it's charged)
 *      Measuring in "shoulder widths" and "torso lengths" means it works for
 *      tall or short people, near or far from the camera.
 *   3. A pose only counts after HOLD frames in a row, so one glitchy frame
 *      can't dodge for you (or cancel your dodge).
 */
const LEAN = 0.5;
const DUCK = 0.2;
const JUMP = 0.15;
const HOLD = 3;
const ADAPT = 0.03;   // how fast your "normal position" follows you between attacks (per camera frame, about 1 s to settle)
const CALIB_SECONDS = 3;
const MIN_VIS = 0.5;

const LIB = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

// MediaPipe landmark numbers
const NOSE = 0, L_SH = 11, R_SH = 12, L_WR = 15, R_WR = 16, L_HIP = 23, R_HIP = 24;

/* ---------------- the rules (pure functions, so they can be tested) ---------------- */

// Landmarks are in image coordinates: x 0..1 left to right, y 0..1 top to bottom,
// in the RAW camera image. Your left side shows up on the right of a raw webcam
// image, so moving to your left makes x go UP.
export function measure(lm) {
  const ok = i => lm[i] && (lm[i].visibility ?? 1) >= MIN_VIS;
  if (!ok(L_SH) || !ok(R_SH)) return null;
  const sx = (lm[L_SH].x + lm[R_SH].x) / 2, sy = (lm[L_SH].y + lm[R_SH].y) / 2;
  const width = Math.hypot(lm[L_SH].x - lm[R_SH].x, lm[L_SH].y - lm[R_SH].y);
  // Hips are often out of frame on a laptop camera; then guess the torso from shoulder width.
  const torso = ok(L_HIP) && ok(R_HIP) ? Math.abs((lm[L_HIP].y + lm[R_HIP].y) / 2 - sy) : width * 1.6;
  const lUp = ok(L_WR) && ok(NOSE) && lm[L_WR].y < lm[NOSE].y, rUp = ok(R_WR) && ok(NOSE) && lm[R_WR].y < lm[NOSE].y;
  return { sx, sy, width, torso, wristUp: lUp || rUp, bothUp: lUp && rUp };
}

export function calibrate(bodies) {
  const avg = k => bodies.reduce((s, b) => s + b[k], 0) / bodies.length;
  return { sx: avg('sx'), sy: avg('sy'), width: avg('width'), torso: avg('torso') };
}

export function classify(body, base) {
  if (!body || !base) return 'neutral';
  if (body.bothUp) return 'nova';
  if (body.wristUp) return 'shield';
  if (body.sy - base.sy > DUCK * base.torso) return 'duck';
  const dx = body.sx - base.sx;
  if (dx > LEAN * base.width) return 'left';
  if (dx < -LEAN * base.width) return 'right';
  return 'neutral';
}

// Only switch after the same answer HOLD frames in a row.
export function makeSmoother(hold = HOLD) {
  let current = 'neutral', candidate = 'neutral', count = 0;
  return p => {
    if (p === candidate) count++; else { candidate = p; count = 1; }
    if (count >= hold) current = candidate;
    return current;
  };
}

/* ---------------- camera + MediaPipe + little preview panel ---------------- */

const game = () => window.spellcaster;
let landmarker = null, video = null, panel = null, overlay = null, label = null;
let running = false, base = null, calibBodies = [], calibUntil = 0, smooth = makeSmoother(), lastPose = 'neutral';
let lastVideoTime = -1, inferMs = 0, fps = 0, frames = 0, fpsT = performance.now();

function buildPanel() {
  panel = document.createElement('div');
  panel.style.cssText = 'position:fixed;right:16px;bottom:16px;width:200px;background:rgba(10,3,7,.88);border:1px solid rgba(193,18,31,.6);border-radius:8px;padding:6px;font:12px Trebuchet MS,sans-serif;color:#e8dcc8;z-index:10';
  const box = document.createElement('div');
  box.style.cssText = 'position:relative;width:188px;height:141px;border-radius:4px;overflow:hidden;background:#000';
  video = document.createElement('video');
  video.autoplay = true; video.playsInline = true; video.muted = true;
  video.style.cssText = 'width:100%;height:100%;object-fit:cover;transform:scaleX(-1)';   // mirrored like a mirror
  overlay = document.createElement('canvas'); overlay.width = 188; overlay.height = 141;
  overlay.style.cssText = 'position:absolute;inset:0;transform:scaleX(-1)';
  label = document.createElement('div'); label.style.cssText = 'padding-top:5px;line-height:1.35';
  box.append(video, overlay); panel.append(box, label); document.body.append(panel);
  panel.box = box;
}

function say(html) { if (label) label.innerHTML = html; }

async function startCamera() {
  if (!panel) buildPanel();
  panel.style.display = 'block'; panel.box.style.display = 'block';
  say('Loading pose model...');
  try {
    if (!landmarker) {
      const { FilesetResolver, PoseLandmarker } = await import(LIB + '/vision_bundle.mjs');
      const files = await FilesetResolver.forVisionTasks(LIB + '/wasm');
      landmarker = await PoseLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: MODEL, delegate: 'GPU' }, runningMode: 'VIDEO', numPoses: 1,
      });
    }
    say('Asking for the camera...');
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    await video.play();
  } catch (e) {
    panel.box.style.display = 'none';
    say('Camera not available: ' + (e && e.message ? e.message : e) + '<br>Keyboard dodging (A/D/S/F) still works. Press C to try again, Esc to close.');
    return;
  }
  running = true; recalibrate(); requestAnimationFrame(loop);
}

function stopCamera() {
  running = false;
  if (video && video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
  if (panel) panel.style.display = 'none';
  game() && game().pose(null);
}

function recalibrate() { base = null; calibBodies = []; calibUntil = performance.now() + CALIB_SECONDS * 1000; smooth = makeSmoother(); }

function drawDots(lm) {
  const g = overlay.getContext('2d'); g.clearRect(0, 0, overlay.width, overlay.height);
  if (!lm) return;
  g.fillStyle = '#ff3a4a';
  [NOSE, L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP].forEach(i => { const p = lm[i]; if (p && (p.visibility ?? 1) > MIN_VIS) { g.beginPath(); g.arc(p.x * overlay.width, p.y * overlay.height, 3, 0, 7); g.fill(); } });
  if (base) {   // where your shoulders were when calibrated, and the lean limits
    const y = base.sy * overlay.height;
    g.strokeStyle = 'rgba(143,233,168,.7)'; g.setLineDash([3, 3]);
    [base.sx - LEAN * base.width, base.sx + LEAN * base.width].forEach(x => { g.beginPath(); g.moveTo(x * overlay.width, 0); g.lineTo(x * overlay.width, overlay.height); g.stroke(); });
    g.beginPath(); g.moveTo(0, (base.sy + DUCK * base.torso) * overlay.height); g.lineTo(overlay.width, (base.sy + DUCK * base.torso) * overlay.height); g.stroke();
    g.setLineDash([]);
  }
}

function loop() {
  if (!running) return;
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const t0 = performance.now();
    const res = landmarker.detectForVideo(video, t0);
    inferMs = inferMs * .9 + (performance.now() - t0) * .1;
    frames++; if (t0 - fpsT > 1000) { fps = frames * 1000 / (t0 - fpsT); frames = 0; fpsT = t0; }
    const lm = res.landmarks && res.landmarks[0];
    drawDots(lm);
    const body = lm ? measure(lm) : null;

    if (!base) {
      const left = Math.max(0, (calibUntil - t0) / 1000);
      if (body) calibBodies.push(body);
      if (left <= 0 && calibBodies.length > 10) base = calibrate(calibBodies);
      else if (left <= 0) calibUntil = t0 + 1000;   // not enough frames with you in view: keep going
      say('<b>Stand still, facing the camera</b><br>Calibrating... ' + left.toFixed(1) + ' s' + (body ? '' : '<br>(can\'t see your shoulders)'));
    } else {
      // Keep "your normal position" up to date, so it works sitting or standing at any
      // table height and after you shift around. It only freezes while an attack is
      // asking you to dodge, so a real duck or lean during an attack still counts.
      const g = game(), attacking = g && g.state && g.state().attack;
      if (body && !attacking) for (const k of ['sx', 'sy', 'width', 'torso']) base[k] += (body[k] - base[k]) * ADAPT;
      const p = smooth(classify(body, base));
      if (p !== lastPose) {
        lastPose = p;
        if (p === 'nova') { game() && game().nova(); game() && game().pose(null); }   // both arms up: fire once
        else game() && game().pose(p === 'neutral' ? null : p);
      }
      say('Pose: <b style="color:' + (p === 'neutral' ? '#e8dcc8' : '#8fe9a8') + '">' + p + '</b>' + (body ? '' : ' (no body)') +
        '<br><span style="color:#9b8a8a">' + fps.toFixed(0) + ' fps, model ' + inferMs.toFixed(0) + ' ms. C = recalibrate</span>');
    }
  }
  requestAnimationFrame(loop);
}

addEventListener('keydown', e => {
  if (e.repeat || e.key.toLowerCase() !== 'c') return;
  if (!running) startCamera(); else recalibrate();
});
addEventListener('keydown', e => { if (e.key === 'Escape' && panel) stopCamera(); });

// For tests in the browser console
window.spellcasterPose = { measure, calibrate, classify, makeSmoother, start: startCamera, stop: stopCamera, settings: { LEAN, DUCK, JUMP, HOLD } };
