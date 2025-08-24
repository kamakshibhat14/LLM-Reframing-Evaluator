from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print("Downloading T5-base model...")

# This will download and cache the model/tokenizer
AutoTokenizer.from_pretrained("t5-base")
AutoModelForSeq2SeqLM.from_pretrained("t5-base")

print("Download complete!")
