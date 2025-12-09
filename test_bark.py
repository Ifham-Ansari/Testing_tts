from transformers import AutoProcessor, BarkModel
import scipy
import torch
import warnings
warnings.filterwarnings('ignore')

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load model
print("Loading Bark model...")
processor = AutoProcessor.from_pretrained("suno/bark")
model = BarkModel.from_pretrained(
    "suno/bark",
    torch_dtype=torch.float32,  # Use float32 for CPU
).to(device)

print("✓ Model loaded!\n")

text_prompt = "Hello, my name is Ifham [laughs]. Welcome to our course on Project Management. This course is based on PMI's project management body of knowledge."

# Process input
inputs = processor(
    text_prompt, 
    voice_preset="v2/en_speaker_5",
    return_tensors="pt"
)

print("Generating audio... (this will take 2-5 minutes on CPU)")

# Generate
with torch.inference_mode():
    audio_array = model.generate(
        **inputs,
        do_sample=True,
        fine_temperature=0.4,
        coarse_temperature=0.8,
        pad_token_id=10000
    )

audio_array = audio_array.cpu().numpy().squeeze()
sample_rate = model.generation_config.sample_rate

scipy.io.wavfile.write("bark_output_speaker_5.wav", rate=sample_rate, data=audio_array)
print("✓ Done! Saved to bark_output.wav")