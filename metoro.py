import time
import os
import pygame

METRONOME_FILE = os.path.join("notes", "metronome.wav")  
INITIAL_BPM = 120.0 
pygame.mixer.init()

if not os.path.exists(METRONOME_FILE):
    raise FileNotFoundError(f"メトロノーム音が見つかりません: {METRONOME_FILE}")

metro_sound = pygame.mixer.Sound(METRONOME_FILE)
metro_sound.set_volume(0.4)
pygame.init()
screen = pygame.display.set_mode((400, 100))
pygame.display.set_caption("Metronome")

font = pygame.font.Font(None, 32)

def draw_status(bpm, is_on):
    screen.fill((30, 30, 30))
    txt1 = font.render(f"BPM: {int(bpm)}", True, (255, 255, 255))
    txt2 = font.render(f"Metronome: {'ON' if is_on else 'OFF'}", True,
                       (0, 255, 0) if is_on else (180, 180, 180))
    txt3 = font.render("SPACE/m: ON/OFF  ↑↓: BPM  q: quit", True, (200, 200, 200))

    screen.blit(txt1, (20, 20))
    screen.blit(txt2, (20, 50))
    screen.blit(txt3, (20, 75))
    pygame.display.flip()
def main():
    bpm = INITIAL_BPM
    interval = 60.0 / bpm
    metronome_on = False
    last_tick = time.time()

    print("=== Metronome ===")
    print("SPACE または m : ON/OFF 切替")
    print("↑ / ↓          : BPM 増減（±1）")  
    print("q               : 終了")
    print("=================")

    running = True
    clock = pygame.time.Clock()

    while running:
       
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    running = False

               
                elif event.key == pygame.K_SPACE or event.key == pygame.K_m:
                    metronome_on = not metronome_on
                    last_tick = time.time()
                    print(f"[METRO] {'ON' if metronome_on else 'OFF'} (BPM={int(bpm)})")

               
                elif event.key == pygame.K_UP:
                    bpm += 1  
                    if bpm < 10:
                        bpm = 10
                    interval = 60.0 / bpm
                    print(f"[METRO] BPM = {int(bpm)}")

             
                elif event.key == pygame.K_DOWN:
                    bpm -= 1  
                    if bpm < 10:
                        bpm = 10
                    interval = 60.0 / bpm
                    print(f"[METRO] BPM = {int(bpm)}")
                    
        now = time.time()
        if metronome_on and now - last_tick >= interval:
            metro_sound.play()
            last_tick += interval  

        draw_status(bpm, metronome_on)
 
        clock.tick(60) 

    pygame.quit()
if __name__ == "__main__":
    main()