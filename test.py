import torch
from transformers import VitsModel, AutoTokenizer
import scipy.io.wavfile
import time

device = "cuda" if torch.cuda.is_available() else "cpu"

class MultilingualTTS:
    def __init__(self):
        print("Initializing TTS models...")
        # Facebook MMS for English
        self.english_model = VitsModel.from_pretrained("facebook/mms-tts-eng")
        self.english_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
        
        # Facebook MMS for Arabic
        self.arabic_model = VitsModel.from_pretrained("facebook/mms-tts-ara")
        self.arabic_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-ara")
        
        # Facebook MMS for Urdu
        self.urdu_model = VitsModel.from_pretrained("facebook/mms-tts-urd-script_arabic")
        self.urdu_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-urd-script_arabic")
        
        print("✓ All models loaded successfully!")
    
    def generate_english(self, text, output_file):
        """Generate English speech using Facebook MMS"""
        print(f"\nGenerating English speech...")
        start = time.time()
        
        inputs = self.english_tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = self.english_model(**inputs).waveform
        
        scipy.io.wavfile.write(
            output_file,
            rate=self.english_model.config.sampling_rate,
            data=output.squeeze().numpy()
        )
        
        print(f"✓ English audio saved to {output_file} ({time.time()-start:.2f}s)")
    
    def generate_arabic(self, text, output_file):
        """Generate Arabic speech using Facebook MMS"""
        print(f"\nGenerating Arabic speech...")
        start = time.time()
        
        inputs = self.arabic_tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = self.arabic_model(**inputs).waveform
        
        scipy.io.wavfile.write(
            output_file,
            rate=self.arabic_model.config.sampling_rate,
            data=output.squeeze().numpy()
        )
        
        print(f"✓ Arabic audio saved to {output_file} ({time.time()-start:.2f}s)")
    
    def generate_urdu(self, text, output_file):
        """Generate Urdu speech using Facebook MMS"""
        print(f"\nGenerating Urdu speech...")
        start = time.time()
        
        inputs = self.urdu_tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = self.urdu_model(**inputs).waveform
        
        scipy.io.wavfile.write(
            output_file,
            rate=self.urdu_model.config.sampling_rate,
            data=output.squeeze().numpy()
        )
        
        print(f"✓ Urdu audio saved to {output_file} ({time.time()-start:.2f}s)")

# Usage
tts = MultilingualTTS()

# English
english_text = """Welcome to our course on Project Management. This course is based on PMI's 
project management body of knowledge. Also known as PMBOK."""

tts.generate_english(english_text, "output_english.wav")

# Arabic
arabic_text = "مرحبا بكم في دورة إدارة المشاريع. هذه الدورة مبنية على مجموعة المعرفة."

tts.generate_arabic(arabic_text, "output_arabic.wav")

# Urdu
urdu_text = "آج کا موسم بہت اچھا ہے۔ پاکستان زندہ باد۔"

tts.generate_urdu(urdu_text, "output_urdu.wav")

print("\n" + "="*60)
print("✓ All audio files generated successfully!")
print("="*60)