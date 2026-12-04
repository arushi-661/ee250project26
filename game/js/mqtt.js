/*
 * Connects the game to the MQTT broker so spells from the classifier
 * (laptop or wand) reach the game.
 *
 * Browsers can't speak plain MQTT, so this uses the broker's WebSocket
 * listener on port 9001 (see mosquitto.conf).
 * Different broker? Open index.html?mqtt=ws://192.168.1.20:9001
 */
(function () {
  const rc = window.runecaster;
  const url = new URLSearchParams(location.search).get('mqtt') || 'ws://localhost:9001';
  if (!window.mqtt) { rc.status('no MQTT library'); return; }

  const client = mqtt.connect(url, { reconnectPeriod: 2000, connectTimeout: 3000 });
  client.on('connect', () => { rc.status('connected'); client.subscribe(['wand/spell', 'rune/touch']); });
  client.on('close', () => rc.status('offline'));

  const RUNE_NAMES = { fire: 'fire', ice: 'ice', bolt: 'bolt', lightning: 'bolt' };

  client.on('message', (topic, payload) => {
    let msg;
    try { msg = JSON.parse(payload.toString()); } catch (e) { return; }

    if (topic === 'wand/spell') {
      // msg = {t, gesture, conf, src}. t is when the classifier sent it,
      // so Date.now() - t is how long the message took to reach the game.
      const lat = typeof msg.t === 'number' ? Date.now() - msg.t : null;
      rc.cast(msg.gesture, msg.conf, msg.src || 'wand', lat);
    } else if (topic === 'rune/touch' && RUNE_NAMES[msg.element]) {
      rc.rune(RUNE_NAMES[msg.element]);
    }
  });
})();
