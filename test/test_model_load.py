"""
Test 1: Verificar si el modelo LoRA carga correctamente
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import PeftModel

MODEL_PATH = "models/gpt2-lora/final"

print("="*60)
print("TEST 1: CARGA DE MODELO LORA")
print("="*60)

print(f"\n📁 Verificando path: {MODEL_PATH}")

from pathlib import Path
if not Path(MODEL_PATH).exists():
    print(f"❌ Path no existe: {MODEL_PATH}")
    exit(1)

print("✅ Path existe")

# Intentar cargar base model
print("\n🤖 Cargando modelo base GPT-2...")
try:
    base_model = GPT2LMHeadModel.from_pretrained("gpt2")
    print("✅ Modelo base cargado")
except Exception as e:
    print(f"❌ Error: {e}")
    exit(1)

# Intentar cargar LoRA
print("\n🔧 Cargando adaptadores LoRA...")
try:
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    print("✅ LoRA cargado")
except Exception as e:
    print(f"❌ Error: {e}")
    exit(1)

# Cargar tokenizer
print("\n🔤 Cargando tokenizer...")
try:
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
    tokenizer.pad_token = tokenizer.eos_token
    print("✅ Tokenizer cargado")
except Exception as e:
    print(f"❌ Error: {e}")
    exit(1)

print("\n" + "="*60)
print("✅ MODELO CARGA CORRECTAMENTE")
print("="*60)

# Info del modelo
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"\nParámetros entrenables: {trainable:,}")
print(f"Parámetros totales: {total:,}")