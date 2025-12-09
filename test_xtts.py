from TTS.api import TTS

# Load the multilingual XTTS model
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")

# Path to your reference voice
REFERENCE_VOICE = "Record (online-voice-recorder.com).mp3"

# ---------- English ----------
# english_text = """
# Hello, my name is Ifham Ansari. 
# This is a longer example of English voice generation using voice cloning. 
# I hope everything sounds natural and clear.
# """

# tts.tts_to_file(
#     text=english_text,
#     file_path="tts_english.wav",
#     speaker_wav=REFERENCE_VOICE,
#     language="en"
# )


# ---------- Arabic ----------
# arabic_text = """
# السلام عليكم، اسمي افهام أنصاري.
# هذه مثال أطول لإنشاء الصوت باللغة العربية باستخدام تقنية استنساخ الصوت.
# أتمنى أن يبدو الصوت طبيعيًا وواضحًا.
# """

# tts.tts_to_file(
#     text=arabic_text,
#     file_path="tts_arabic.wav",
#     speaker_wav=REFERENCE_VOICE,
#     language="ar"
# )

# ---------- Hindi ----------
hindi_text = """
नमस्ते, मेरा नाम इफ़्हाम अंसारी है।
यह हिंदी में आवाज़ बनाने का एक लंबा उदाहरण है।
उम्मीद है कि आवाज़ बिल्कुल प्राकृतिक और साफ सुनाई देगी।
"""

tts.tts_to_file(
    text=hindi_text,
    file_path="tts_hindi.wav",
    speaker_wav=REFERENCE_VOICE,
    language="hi"
)


print("All audios generated successfully!")
