/*
 * Physical wand moves, detected from the raw IMU stream (wand/imu) while the
 * button is NOT held. No machine learning: each one is a simple physics rule,
 * so they are fast and reliable. (The button + drawn shapes go through the
 * trained model instead.)
 *
 *   thrust      a sharp jolt (acceleration well above gravity) with little
 *               rotation: a stab forward. Fires a bolt.
 *   shake       the rotation speed flips direction back and forth several
 *               times within a short window. Unleashes the Nova when charged.
 *   point up    the wand's gravity direction tilts far from where it rests
 *               and stays there: raises a shield until you lower it.
 *
 * The numbers below are the knobs if a move triggers too easily or not at all.
 * window.wandMoves.debug = true prints every detection to the console.
 */
(function () {
  const S = {
    THRUST_G: 1.6,          // jolt size, in g on top of gravity
    THRUST_MAX_GYRO: 220,   // deg/s: more rotation than this is a swing or a shake, not a stab
    THRUST_COOLDOWN: 0.6,   // s
    SHAKE_GYRO: 200,        // deg/s: how fast each back-and-forth must be
    SHAKE_FLIPS: 4,         // direction changes needed...
    SHAKE_WINDOW: 0.9,      // ...within this many seconds
    SHAKE_COOLDOWN: 1.5,
    UP_ON_DEG: 55,          // tilt from the resting angle to raise the shield
    UP_OFF_DEG: 40,         // tilt back below this to lower it
    UP_HOLD: 0.25,          // s the tilt must last (so a swing doesn't count)
  };

  const game = () => window.spellcaster;
  const norm = v => { const m = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / m, v[1] / m, v[2] / m]; };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  let btn = false, lp = null, rest = null, stillN = 0, gmag = null;   // gmag: what this sensor reads for gravity (not exactly 1 g)
  let thrustCool = 0, shakeCool = 0, flips = [], lastSign = 0, lastAxis = -1;
  let up = false, upSince = null;
  const counts = { thrust: 0, shake: 0, shield: 0 };

  function emit(kind, on) {
    counts[kind] += (kind !== 'shield' || on) ? 1 : 0;
    if (window.wandMoves.debug) console.log('wand move:', kind, on ?? '');
    const g = game();
    if (g && g.wandMove) g.wandMove(kind, on);
  }

  // One reading: [t_ms, ax, ay, az, gx, gy, gz] (g and deg/s)
  function feed(r) {
    const t = r[0] / 1000, a = [r[1], r[2], r[3]], w = [r[4], r[5], r[6]];
    lp = lp ? lp.map((v, i) => v * 0.9 + a[i] * 0.1) : a.slice();   // smoothed accel = mostly gravity
    const amag = Math.hypot(a[0], a[1], a[2]), wmag = Math.hypot(w[0], w[1], w[2]);

    // Learn what gravity reads on this sensor (ours says ~1.10 g at rest) while it isn't rotating.
    if (wmag < 15) gmag = gmag == null ? amag : gmag * 0.98 + amag * 0.02;
    // Learn the resting angle while the wand is still (and keep updating it slowly).
    if (gmag != null && Math.abs(amag - gmag) < 0.06 && wmag < 15) {
      stillN++;
      if (!rest && stillN > 50) rest = norm(lp);
      else if (rest && !up) rest = norm(rest.map((v, i) => v * 0.995 + norm(lp)[i] * 0.005));
    } else stillN = 0;

    if (btn) { flips = []; return; }   // button held = drawing a shape, leave it to the model

    // thrust
    if (gmag != null && amag - gmag > S.THRUST_G && wmag < S.THRUST_MAX_GYRO && t > thrustCool) {
      thrustCool = t + S.THRUST_COOLDOWN;
      emit('thrust');
    }

    // shake: the strongest rotation axis keeps changing sign
    let k = 0;
    for (let i = 1; i < 3; i++) if (Math.abs(w[i]) > Math.abs(w[k])) k = i;
    if (Math.abs(w[k]) > S.SHAKE_GYRO) {
      const s = Math.sign(w[k]);
      if (k === lastAxis && lastSign && s !== lastSign) flips.push(t);
      lastSign = s; lastAxis = k;
    }
    flips = flips.filter(f => t - f < S.SHAKE_WINDOW);
    if (flips.length >= S.SHAKE_FLIPS && t > shakeCool) {
      shakeCool = t + S.SHAKE_COOLDOWN; thrustCool = t + S.THRUST_COOLDOWN; flips = [];
      emit('shake');
    }

    // point up
    if (rest) {
      const ang = Math.acos(Math.max(-1, Math.min(1, dot(norm(lp), rest)))) * 180 / Math.PI;
      if (!up && ang > S.UP_ON_DEG) {
        if (upSince == null) upSince = t;
        if (t - upSince > S.UP_HOLD) { up = true; emit('shield', true); }
      } else if (!up) upSince = null;
      if (up && ang < S.UP_OFF_DEG) { up = false; upSince = null; emit('shield', false); }
    }
  }

  window.wandMoves = {
    settings: S, counts, debug: false,
    imu: msg => { if (msg && Array.isArray(msg.s)) msg.s.forEach(feed); },
    trigger: msg => {
      btn = !!(msg && msg.down);
      if (btn && up) { up = false; upSince = null; emit('shield', false); }
    },
    feed,   // for tests
    reset: () => { btn = false; lp = rest = gmag = null; stillN = 0; flips = []; up = false; upSince = null; },
  };
})();
