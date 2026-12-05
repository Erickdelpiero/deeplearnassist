"""
Test 2: Generación directa sin RAG
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import PeftModel

MODEL_PATH = "models/gpt2-lora/final"

print("="*60)
print("TEST 2: GENERACIÓN SIMPLE")
print("="*60)

# Cargar modelo
base_model = GPT2LMHeadModel.from_pretrained("gpt2")
model = PeftModel.from_pretrained(base_model, MODEL_PATH)
model.eval()

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token

# Prompt simple
prompt = "ResNet es una arquitectura"

print(f"\n📝 Prompt: '{prompt}'")
print("\n" + "─"*60)

# Tokenizar
inputs = tokenizer(prompt, return_tensors="pt")

print(f"✅ Tokens del prompt: {inputs['input_ids'].shape[1]}")

# Generar
print("\n🔄 Generando...")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.8,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

# Decodificar
full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
generated = full_text[len(prompt):].strip()

print("─"*60)
print("\n💬 RESPUESTA COMPLETA:")
print(full_text)

print("\n" + "─"*60)
print("\n✂️  SOLO TEXTO GENERADO:")
print(generated)

print("\n" + "─"*60)
print(f"\n📊 Longitud respuesta: {len(generated)} caracteres")
print(f"📊 Tokens generados: {outputs.shape[1] - inputs['input_ids'].shape[1]}")

if len(generated) < 10:
    print("\n⚠️  PROBLEMA: Genera muy poco texto")
elif "No se pudo generar" in generated:
    print("\n⚠️  PROBLEMA: Mensaje de error en generación")
else:
    print("\n✅ Genera texto correctamente")