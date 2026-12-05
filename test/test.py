"""Test directo del modelo local sin RAG"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

MODEL_PATH = "models/gpt2medium-finetuned"

print("🔍 Test 1: Cargar modelo")
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
model.eval()

print("✅ Modelo cargado\n")

print("🔍 Test 2: Generación simple")
prompt = """Eres un experto en Deep Learning. Responde:

¿Qué es ResNet?

RESPUESTA:"""

inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.8,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"Prompt: {prompt}")
print(f"Respuesta: {response}")
print(f"Longitud generada: {len(response) - len(prompt)} chars")

if len(response) <= len(prompt) + 10:
    print("\n❌ PROBLEMA: El modelo casi no genera texto")
    print("Posibles causas:")
    print("1. Modelo fine-tuneado incorrectamente")
    print("2. EOS token generado inmediatamente")
    print("3. Modelo colapsó durante training")
else:
    print("\n✅ Modelo genera texto correctamente")