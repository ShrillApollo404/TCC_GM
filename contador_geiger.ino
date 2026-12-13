/**
 * @file display_tft.ino
 * @brief Aquisição de pulsos e exibição local em display TFT ST7735S.
 *
 * Realiza a contagem de pulsos TTL provenientes do circuito condicionador
 * (74HC14) em janelas temporais fixas de 10 s por meio do temporizador
 * de hardware do Arduino Nano (pino D5) e atualiza a leitura no display
 * IPS ST7735S (80 x 160 pixels) via interface SPI.
 *
 * @project Desenvolvimento e caracterização de um contador Geiger-Müller de baixo custo baseado no tubo Geiger M4011 integrado ao Arduino Nano
 * @institution Instituto de Física, Universidade Federal de Uberlândia (UFU)
 * @author Willi Kendrick Dias Acacio
 * @advisor Prof. Dr. Mauricio Foschini
 * @date 2026-10-21
 * @version 1.0.0
 *
 * @hardware Arduino Nano (ATmega328P), tubo Geiger-Müller M4011,
 *           Schmitt Trigger 74HC14, display TFT IPS 0,96" ST7735S (80x160)
 * @dependencies SPI, Adafruit_GFX, Adafruit_ST7735, FreqCount
 */

#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7735.h>
#include <FreqCount.h>         // Entrada de pulsos no pino D5 (hardware)

// Pinos de controle SPI do display (SCK = D13 e MOSI = D11 são fixos)
#define TFT_CS    10           // Chip Select
#define TFT_DC    9            // Data/Command
#define TFT_RST   8            // Reset

// Perfil de inicialização do controlador ST7735S (80 x 160 px).
// Caso as cores ou o enquadramento fiquem invertidos, alterne entre
// INITR_MINI160x80_PLUGIN e INITR_MINI160x80.
#define TFT_INIT  INITR_MINI160x80_PLUGIN

Adafruit_ST7735 tft = Adafruit_ST7735(TFT_CS, TFT_DC, TFT_RST);

unsigned long cont;            // Acumulador de pulsos na janela atual

void setup() {
  FreqCount.begin(10000);      // Inicia contagem com janela de 10 s (10000 ms)

  // Inicialização e orientação do display
  tft.initR(TFT_INIT);
  tft.setRotation(3);          // Orientação paisagem (160 x 80 px)
  // tft.invertDisplay(true);  // Habilitar se houver inversão cromática

  // Renderiza o cabeçalho estático da interface uma única vez
  tft.fillScreen(ST7735_BLACK);
  tft.setTextColor(ST7735_WHITE);
  tft.setTextSize(1);
  tft.setCursor(5, 5);
  tft.print("Janela de contagem: 10s");
}

void loop() {
  if (FreqCount.available()) {
    cont = FreqCount.read();

    // Limpa apenas a região numérica inferior para evitar cintilação (flicker)
    tft.fillRect(0, 40, 160, 40, ST7735_BLACK);
    tft.setTextColor(ST7735_WHITE);
    tft.setTextSize(2);
    tft.setCursor(10, 40);
    tft.print(cont);
  }
}