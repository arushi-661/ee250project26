// Wand firmware: reads the MPU6050 at 100 Hz, streams it over MQTT, and
// (in "play" mode) classifies each cast on the wand itself.
//
// Messages (must match ml/README.md):
//   wand/imu      {"s":[[t_ms,ax,ay,az,gx,gy,gz], x10]}   accel in g, gyro in deg/s
//   wand/trigger  {"t":t_ms,"down":1}  /  {"t":t_ms,"down":0}
//   wand/spell    {"t":t_ms,"gesture":"left","conf":0.87,"src":"wand","infer_us":2100}
//   wand/mode     (we listen) "record" | "play" | "laptop"
//
// Modes:
//   record  stream only (record.py is saving training data)
//   play    stream AND classify on the wand          <- default
//   laptop  stream only (classify_live.py does the classifying)
#include <Arduino.h>
#include <PubSubClient.h>
#include <WiFi.h>
#include <Wire.h>
#include <sys/time.h>

#if __has_include("wand_config.h")
#include "wand_config.h"
#else
#warning "wand_config.h not found: using wand_config.example.h. Copy it to wand_config.h and fill in your Wi-Fi."
#include "wand_config.example.h"
#endif

#include "features.h"
#include "model.h"

// ---------- MPU6050 (read with plain I2C, no library needed) ----------
static const uint8_t MPU = 0x68;

static void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

static bool mpuBegin() {
  Wire.begin(PIN_SDA, PIN_SCL, 400000);
  mpuWrite(0x6B, 0x00);  // wake up (it starts asleep)
  mpuWrite(0x1A, 0x03);  // low-pass filter ~44 Hz: removes buzz above what a hand can do
  mpuWrite(0x1B, 0x08);  // gyro  +-500 deg/s  -> 65.5 per deg/s (a fast wand flick goes past 250)
  mpuWrite(0x1C, 0x08);  // accel +-4 g        -> 8192 per g (a flick goes past 2 g)
  Wire.beginTransmission(MPU);
  Wire.write(0x75);      // WHO_AM_I register
  Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)1);
  uint8_t id = Wire.available() ? Wire.read() : 0;
  return id == 0x68 || id == 0x70 || id == 0x72;  // clones report different ids
}

static bool mpuRead(float *out6) {
  Wire.beginTransmission(MPU);
  Wire.write(0x3B);  // ACCEL_XOUT_H: accel(6) temp(2) gyro(6)
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU, (uint8_t)14) != 14) return false;
  int16_t v[7];
  for (int i = 0; i < 7; i++) v[i] = (int16_t)((Wire.read() << 8) | Wire.read());
  out6[0] = v[0] / 8192.0f;
  out6[1] = v[1] / 8192.0f;
  out6[2] = v[2] / 8192.0f;
  out6[3] = v[4] / 65.5f;  // v[3] is temperature, skipped
  out6[4] = v[5] / 65.5f;
  out6[5] = v[6] / 65.5f;
  return true;
}

// ---------- Time ----------
// Unix time in ms from NTP. If NTP never syncs (no internet), it still counts
// up from boot, which is fine: the laptop only compares wand times with wand times.
static uint64_t nowMs() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return (uint64_t)tv.tv_sec * 1000ULL + tv.tv_usec / 1000;
}

// ---------- LED ----------
static void led(uint8_t r, uint8_t g, uint8_t b) { neopixelWrite(PIN_LED, r, g, b); }

// ---------- Trigger ----------
static uint32_t touchBaseline = 0;

static void triggerBegin() {
#if TRIGGER_MODE == TRIGGER_TOUCH
  uint64_t sum = 0;
  for (int i = 0; i < 50; i++) { sum += touchRead(PIN_TRIGGER); delay(10); }
  touchBaseline = sum / 50;
  Serial.printf("touch baseline %u\n", touchBaseline);
#else
  pinMode(PIN_TRIGGER, INPUT_PULLUP);
#endif
}

static bool triggerRaw() {
#if TRIGGER_MODE == TRIGGER_TOUCH
  return touchRead(PIN_TRIGGER) > touchBaseline * TOUCH_RATIO;
#else
  return digitalRead(PIN_TRIGGER) == LOW;
#endif
}

// ---------- MQTT ----------
WiFiClient wifi;
PubSubClient mqtt(wifi);
enum Mode { MODE_RECORD, MODE_PLAY, MODE_LAPTOP };
static Mode mode = MODE_PLAY;

static void onMessage(char *topic, byte *payload, unsigned int len) {
  String msg;
  for (unsigned int i = 0; i < len; i++) msg += (char)payload[i];
  msg.trim();
  if (msg == "record") mode = MODE_RECORD;
  else if (msg == "play") mode = MODE_PLAY;
  else if (msg == "laptop") mode = MODE_LAPTOP;
  Serial.printf("mode -> %s\n", msg.c_str());
}

static void ensureConnected() {
  if (WiFi.status() != WL_CONNECTED) {
    led(20, 0, 0);
    static bool firstTry = true;
    if (firstTry) {   // once at boot: list the networks the wand can see, and log why a join fails
      firstTry = false;
      WiFi.onEvent([](WiFiEvent_t, WiFiEventInfo_t info) {
        // 201 = network not found, 202/15/204 = wrong password, 2xx others: see esp_wifi_types.h
        Serial.printf("\n  Wi-Fi dropped, reason %d\n", info.wifi_sta_disconnected.reason);
      }, ARDUINO_EVENT_WIFI_STA_DISCONNECTED);
      WiFi.mode(WIFI_STA);
      int n = WiFi.scanNetworks();
      Serial.printf("Wi-Fi: I can see %d networks:\n", n);
      for (int i = 0; i < n; i++) Serial.printf("  \"%s\"  signal %d  channel %d  security %d\n", WiFi.SSID(i).c_str(), WiFi.RSSI(i), WiFi.channel(i), (int)WiFi.encryptionType(i));
      WiFi.scanDelete();
    }
    // Some ESP32-S3 boards fail the Wi-Fi password exchange (reason 204) at full power; 8.5 dBm is plenty indoors.
    WiFi.setTxPower(WIFI_POWER_8_5dBm);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.printf("Wi-Fi: joining \"%s\"", WIFI_SSID);
    for (int i = 1; WiFi.status() != WL_CONNECTED; i++) {
      delay(250); Serial.print(".");
      if (i % 20 == 0) {   // every 5 s, say why it isn't connected yet
        wl_status_t s = WiFi.status();
        Serial.printf("\n  still not connected: %s\n",
          s == WL_NO_SSID_AVAIL ? "can't see that network (name wrong, or it's 5 GHz only)" :
          s == WL_CONNECT_FAILED ? "network refused it (wrong password?)" :
          s == WL_IDLE_STATUS ? "joined the network but got no IPv4 address" :
          "trying (disconnected)");
      }
    }
    Serial.printf(" ok, ip %s\n", WiFi.localIP().toString().c_str());
    configTime(0, 0, "pool.ntp.org", "time.google.com");
  }
  while (!mqtt.connected()) {
    led(20, 10, 0);
    String id = "wand-" + String((uint32_t)ESP.getEfuseMac(), HEX);
    if (mqtt.connect(id.c_str())) {
      mqtt.subscribe("wand/mode");
      Serial.println("MQTT connected");
      led(0, 0, 0);
    } else {
      Serial.printf("MQTT failed (%d), retrying. Is Mosquitto running with mosquitto.conf?\n", mqtt.state());
      delay(1000);
    }
  }
}

// ---------- Streaming and casting ----------
static float batch[BATCH][7];  // t (as offset), ax..gz
static uint64_t batchT[BATCH];
static int batchN = 0;

static float cast[MAX_CAST_SAMPLES][6];
static int castN = 0;
static bool castActive = false, castOverflow = false;
static uint64_t castStart = 0;

static void publishBatch() {
  static char buf[1024];
  int n = snprintf(buf, sizeof buf, "{\"s\":[");
  for (int i = 0; i < batchN; i++) {
    n += snprintf(buf + n, sizeof buf - n, "%s[%llu,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f]", i ? "," : "",
                  (unsigned long long)batchT[i], batch[i][1], batch[i][2], batch[i][3], batch[i][4],
                  batch[i][5], batch[i][6]);
  }
  snprintf(buf + n, sizeof buf - n, "]}");
  mqtt.publish("wand/imu", buf);
  batchN = 0;
}

static void publishTrigger(bool down, uint64_t t) {
  char buf[64];
  snprintf(buf, sizeof buf, "{\"t\":%llu,\"down\":%d}", (unsigned long long)t, down ? 1 : 0);
  mqtt.publish("wand/trigger", buf);
}

static void classifyCast(uint64_t endT) {
  if (castN < 15 || castOverflow) return;  // tap or held too long: ignore
  uint32_t t0 = micros();
  float feats[FEAT_N];
  compute_features(cast, castN, (endT - castStart) / 1000.0f, feats);
  float conf;
  int best = model_predict(feats, &conf);
  uint32_t us = micros() - t0;

  const char *g = MODEL_CLASSES[best];
  Serial.printf("cast: %s %.2f (%u us)\n", g, conf, us);
  char buf[160];
  // every decision, even rejected ones, so ml/tools/live_debug.py can show what the wand thought
  snprintf(buf, sizeof buf, "{\"t\":%llu,\"gesture\":\"%s\",\"conf\":%.3f,\"n\":%d}", (unsigned long long)nowMs(), g, conf, castN);
  mqtt.publish("wand/debug", buf);
  if (best == MODEL_JUNK_INDEX || conf < MODEL_THRESHOLD) { led(10, 10, 10); return; }

  snprintf(buf, sizeof buf, "{\"t\":%llu,\"gesture\":\"%s\",\"conf\":%.3f,\"src\":\"wand\",\"infer_us\":%u}",
           (unsigned long long)nowMs(), g, conf, us);
  mqtt.publish("wand/spell", buf);
  led(conf >= 0.9f ? 60 : 0, 40, conf >= 0.9f ? 0 : 60);  // gold for a critical, blue otherwise
}

void setup() {
  Serial.begin(115200);
  delay(300);
  led(0, 0, 20);
  if (!mpuBegin()) {
    Serial.println("MPU6050 not found. Check SDA/SCL pins and 3.3V/GND wiring.");
    while (true) { led(40, 0, 0); delay(200); led(0, 0, 0); delay(200); }
  }
  triggerBegin();
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(1024);  // a batch of 10 readings is ~600 bytes
  mqtt.setCallback(onMessage);
  ensureConnected();
}

void loop() {
  ensureConnected();
  mqtt.loop();

  static uint32_t nextUs = micros();
  if ((int32_t)(micros() - nextUs) < 0) return;
  nextUs += 1000000 / SAMPLE_HZ;
  // After a Wi-Fi stall, don't fire a burst of catch-up readings 1 ms apart (that squashes a cast): skip ahead.
  if ((int32_t)(micros() - nextUs) > 50000) nextUs = micros() + 1000000 / SAMPLE_HZ;

  float s[6];
  if (!mpuRead(s)) return;
  uint64_t t = nowMs();

  // Trigger with a 20 ms debounce: it must read the same way twice in a row.
  static bool lastRaw = false, held = false;
  bool raw = triggerRaw();
  if (raw == lastRaw && raw != held) {
    held = raw;
    publishTrigger(held, t);
    if (held) {
      castActive = true; castN = 0; castOverflow = false; castStart = t;
      led(0, 20, 0);
    } else if (castActive) {
      castActive = false;
      led(0, 0, 0);
      if (mode == MODE_PLAY) classifyCast(t);
    }
  }
  lastRaw = raw;

  if (castActive) {
    if (castN < MAX_CAST_SAMPLES) memcpy(cast[castN++], s, sizeof s);
    else castOverflow = true;
  }

  batchT[batchN] = t;
  for (int i = 0; i < 6; i++) batch[batchN][i + 1] = s[i];
  if (++batchN == BATCH) publishBatch();
}
