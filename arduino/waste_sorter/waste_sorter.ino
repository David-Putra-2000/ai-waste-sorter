// AI Waste Sorter - Arduino side
// The laptop's AI decides what the item is and sends one character over Bluetooth:
//   '1' = open lid 1 (plastic), '2' = lid 2 (paper), '3' = lid 3 (food)
// The board opens that lid, waits, closes it, and every 2 seconds sends back
// each sensor's distance in millimetres as a line like "D,110,112,131"
// (-1 = no echo). The web page turns distances into "how full".
// You can also type 1, 2 or 3 into the Arduino Serial Monitor (9600 baud) to test.

#include <Servo.h>
#include <SoftwareSerial.h>

// ---------- Settings you can tune ----------
const int  NUM_BINS        = 3;
const int  SERVO_PIN[3]    = {9, 10, 11};    // orange signal wires (through 1k resistors)
const int  TRIG_PIN[3]     = {4, 6, 8};      // ultrasonic sensor "Trig" pins
const int  ECHO_PIN[3]     = {5, 7, 12};     // ultrasonic sensor "Echo" pins

// Lid angles in degrees. Every servo sits a bit differently, so tune these per lid.
// Motor on the RIGHT wall (seen from the front): closed 0, open 90. On the LEFT wall it turns the other way.
int CLOSED_ANGLE[3] = {0, 90, 90};    // lid 1 (plastic) is on the right wall, lids 2 (paper) and 3 (food) on the left
int OPEN_ANGLE[3]   = {80, 15, 15};   // lid 1 opens 80 degrees, lids 2 and 3 open 75; too far and the flap falls backwards

const unsigned long LID_OPEN_MS   = 3000;  // how long a lid stays open
const unsigned long SETTLE_MS     = 600;   // time for a servo to finish moving
const unsigned long REPORT_MS     = 2000;  // how often distances are sent
// -------------------------------------------

SoftwareSerial bt(2, 3);   // RX = pin 2 (from HM-10 TX), TX = pin 3 (to HM-10 RX via divider)
Servo lid[3];

unsigned long openedAt[3]  = {0, 0, 0};   // 0 = lid is closed
unsigned long detachAt[3]  = {0, 0, 0};   // when to switch the servo off again
unsigned long lastReport   = 0;

void moveLid(int i, int angle) {
  if (!lid[i].attached()) lid[i].attach(SERVO_PIN[i]);
  lid[i].write(angle);
  detachAt[i] = millis() + SETTLE_MS;
}

void openLid(int i) {
  moveLid(i, OPEN_ANGLE[i]);
  detachAt[i] = 0;                  // keep holding the lid up while it is open
  openedAt[i] = millis();
  if (openedAt[i] == 0) openedAt[i] = 1;   // 0 means "closed", so never store 0
  Serial.print(F("Open lid ")); Serial.println(i + 1);
}

// Returns distance in mm, or -1 if no echo came back.
int readDistanceMm(int i) {
  digitalWrite(TRIG_PIN[i], LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN[i], HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN[i], LOW);
  // ponytail: blocking read, up to 20 ms per sensor; fine every 2 s, use NewPing if it ever matters
  unsigned long us = pulseIn(ECHO_PIN[i], HIGH, 20000UL);
  if (us == 0) return -1;
  return (int)(us * 10UL / 58UL);            // 32-bit maths: us * 10 is too big for an int
}

void handleCommand(char c) {
  if (c >= '1' && c <= '0' + NUM_BINS) openLid(c - '1');
}

void setup() {
  Serial.begin(9600);
  bt.begin(9600);                            // HM-10 factory speed
  for (int i = 0; i < NUM_BINS; i++) {
    pinMode(TRIG_PIN[i], OUTPUT);
    pinMode(ECHO_PIN[i], INPUT);
    moveLid(i, CLOSED_ANGLE[i]);             // start with every lid shut
  }
  Serial.println(F("Waste sorter ready. Type 1, 2 or 3 to open a lid."));
}

void loop() {
  while (bt.available())     handleCommand((char)bt.read());
  while (Serial.available()) handleCommand((char)Serial.read());

  unsigned long now = millis();   // read AFTER commands, so a just-opened lid isn't closed at once

  for (int i = 0; i < NUM_BINS; i++) {
    if (openedAt[i] && now - openedAt[i] >= LID_OPEN_MS) {
      openedAt[i] = 0;
      moveLid(i, CLOSED_ANGLE[i]);
    }
    // Switching a still servo off stops it twitching when Bluetooth data arrives.
    if (detachAt[i] && (long)(now - detachAt[i]) >= 0) {
      lid[i].detach();
      detachAt[i] = 0;
    }
  }

  if (now - lastReport >= REPORT_MS) {
    lastReport = now;
    String line = "D";
    for (int i = 0; i < NUM_BINS; i++) {
      line += ',';
      line += readDistanceMm(i);
    }
    bt.println(line);
    Serial.println(line);
  }
}
