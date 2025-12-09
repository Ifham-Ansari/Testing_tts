import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

model = ChatterboxTTS.from_pretrained(device="cpu")

text = "Hello, my name is Ifham Ansari. This is a longer example of English voice generation using voice cloning. I hope everything sounds natural and clear."
wav = model.generate(text)
ta.save("test_english.wav", wav, model.sr)

AUDIO_PROMPT_PATH="Record (online-voice-recorder.com).mp3"
wav = model.generate(text, audio_prompt_path=AUDIO_PROMPT_PATH)
ta.save("test_clone.wav", wav, model.sr)
