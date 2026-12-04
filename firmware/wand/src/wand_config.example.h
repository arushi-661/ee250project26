// Wand settings. Copy this file to wand_config.h (same folder) and fill it in.
// wand_config.h is in .gitignore, so your Wi-Fi password never goes on GitHub.
#pragma once

// ---------- Network ----------
#define WIFI_SSID "your-wifi-name"
#define WIFI_PASS "your-wifi-password"
#define MQTT_HOST "192.168.1.20"   // the laptop running Mosquitto: ipconfig getifaddr en0
#define MQTT_PORT 1883

// ---------- Pins (check your board!) ----------
#define PIN_SDA 8          // MPU6050 SDA
#define PIN_SCL 9          // MPU6050 SCL
#define PIN_LED 48         // onboard RGB LED (some S3 boards use 38)

// Cast trigger: a push button OR an aluminum-foil touch pad.
#define TRIGGER_BUTTON 1   // button between the pin and GND
#define TRIGGER_TOUCH 2    // foil pad wired to a touch-capable pin
#define TRIGGER_MODE TRIGGER_BUTTON
#define PIN_TRIGGER 5      // the wand: button between GPIO 5 and GND (GPIO 1-14 can also do touch)
#define TOUCH_RATIO 1.3f   // touched when the reading is 30% above the baseline
                           // (on the S3 the value goes UP when touched)

// ---------- Behavior ----------
#define SAMPLE_HZ 100
#define BATCH 10           // readings per wand/imu message
#define MAX_CAST_SAMPLES 300   // 3 s at 100 Hz
