/*
 * Connects the game to the MQTT broker so spells from the classifier
 * (on the wand, or classify_live.py on the laptop) reach the game, and the
 * raw IMU stream reaches js/wandmoves.js (thrust / shake / point up).
 *
 * Browsers can't speak plain MQTT, so this uses the broker's WebSocket
 * listener on port 9001 (see mosquitto.conf).
 * Different broker? Open index.html?mqtt=ws://192.168.1.20:9001
 * Skipped when the page uses the plain ?ws= hook instead.
 */
(function () {
  const game = window.spellcaster;
  const params = new URLSearchParams(location.search);
  if (params.get('ws')) return;
  const url = params.get('mqtt') || 'ws://localhost:9001';
  if (!window.mqtt) { game.status('no MQTT library'); return; }

  const client = mqtt.connect(url, { reconnectPeriod: 2000, connectTimeout: 3000 });
  client.on('connect', () => {
    game.status('connected');
    client.subscribe(['wand/spell', 'wand/imu', 'wand/trigger']);
  });
  client.on('close', () => game.status('offline'));

  client.on('message', (topic, payload) => {
    let msg;
    try { msg = JSON.parse(payload.toString()); } catch (e) { return; }
    // Raw readings and button presses feed the physical wand moves (js/wandmoves.js).
    if (topic === 'wand/imu') { window.wandMoves && window.wandMoves.imu(msg); return; }
    if (topic === 'wand/trigger') { window.wandMoves && window.wandMoves.trigger(msg); return; }
    // msg = {t, gesture, conf, src}. t is when the classifier sent it,
    // so Date.now() - t is how long the message took to reach the game.
    const lat = typeof msg.t === 'number' ? Date.now() - msg.t : null;
    game.cast(msg.gesture, msg.conf, msg.src || 'wand', lat);
  });
})();
