import torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

# Load multi-lang model
model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")

# Your reference audio (voice cloning)
reference_audio = "testing\Record (online-voice-recorder.com).mp3"

# English voice clone
english_text = "Hello, this is voice cloning in English. Testing one, two, three."
wav_en = model.generate(
    text=english_text,
    language_id="en",
    reference_audio=reference_audio
)
ta.save("clone_english.wav", wav_en, 22050)

# Arabic voice clone
arabic_text = "مرحبا، هذا نموذج استنساخ الصوت باللغة العربية."
wav_ar = model.generate(
    text=arabic_text,
    language_id="ar",
    reference_audio=reference_audio
)
ta.save("clone_arabic.wav", wav_ar, 22050)
