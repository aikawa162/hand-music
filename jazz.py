import numpy as np
from scipy.io.wavfile import write
import os
note_freqs = {
    "do": 261.63,  
    "re": 293.66,  
    "mi": 329.63,  
    "fa": 349.23,  
    "so": 392.00, 
    "la": 440.00,  
    "si": 493.88, 
    "do2": 523.25  
}

sample_rate = 44100  
duration = 1.0       

output_dir = "notes"
os.makedirs(output_dir, exist_ok=True)

for name, freq in note_freqs.items():
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(2 * np.pi * freq * t) * 0.5 
    audio = (tone * 32767).astype(np.int16)   
    filepath = os.path.join(output_dir, f"{name}.wav")
    write(filepath, sample_rate, audio)
    print(f"Saved: {filepath}")

buzzer_freq = 900.0 

t = np.linspace(0, duration, int(sample_rate * duration), False)

buzzer_wave = np.sign(np.sin(2 * np.pi * buzzer_freq * t)) * 0.5  # -0.5〜0.5
buzzer_audio = (buzzer_wave * 32767).astype(np.int16)
buzzer_path = os.path.join(output_dir, "nomatch.wav")
write(buzzer_path, sample_rate, buzzer_audio)
print(f"Saved buzzer (no-match): {buzzer_path}")

# メトロノーム
metronome_total = 1.0  
click_len = 0.05      
click_freq = 2000.0    

t_click = np.linspace(0, click_len, int(sample_rate * click_len), False)
envelope = np.linspace(1.0, 0.0, t_click.size)  
click_wave = np.sin(2 * np.pi * click_freq * t_click) * envelope * 0.8
wave_all = np.zeros(int(sample_rate * metronome_total), dtype=np.float32)
wave_all[:click_wave.size] = click_wave

click_audio = (wave_all * 32767).astype(np.int16)
metronome_path = os.path.join(output_dir, "metronome.wav")
write(metronome_path, sample_rate, click_audio)
print(f"Saved metronome click: {metronome_path}")




