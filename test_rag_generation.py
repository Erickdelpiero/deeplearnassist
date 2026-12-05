"""
Test: Ver qué genera el modelo con prompt RAG completo
"""
from src.llm.rag_pipeline import RAGPipeline

print("="*70)
print("TEST: GENERACIÓN CON RAG")
print("="*70)

# Cargar pipeline
pipeline = RAGPipeline(model_type='local', model_name='gpt2-lora/final')

# Query
query = "Explica ResNet"

print(f"\n❓ Query: {query}")

# Recuperar docs
retrieved = pipeline.retrieve(query)
print(f"✅ Docs recuperados: {len(retrieved)}")

# Construir prompt
context = pipeline._format_context(retrieved)
prompt = pipeline._build_prompt(query, context)

print(f"\n📝 Prompt construido:")
print(f"   Longitud: {len(prompt)} caracteres")
print(f"   Primeros 300 chars:\n{prompt[:300]}...")

# Generar DIRECTAMENTE con llm (sin pipeline.query)
print("\n🔄 Generando con LLM directamente...")

# TEMPORAL: Modificar para ver texto ANTES de limpieza
import torch

inputs = pipeline.llm.tokenizer(
    prompt, 
    return_tensors="pt", 
    truncation=True,
    max_length=512
).to(pipeline.llm.device)

print(f"   Tokens del prompt: {inputs['input_ids'].shape[1]}")

with torch.no_grad():
    outputs = pipeline.llm.model.generate(
        **inputs,
        max_new_tokens=400,
        temperature=0.7,
        do_sample=True,
        top_p=0.9,
        top_k=50,
        pad_token_id=pipeline.llm.tokenizer.eos_token_id,
        eos_token_id=pipeline.llm.tokenizer.eos_token_id,
        no_repeat_ngram_size=3,
        repetition_penalty=1.2
    )

# Decodificar TODO
full_text = pipeline.llm.tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\n" + "="*70)
print("📄 TEXTO COMPLETO GENERADO (con prompt):")
print("="*70)
print(full_text)
print("="*70)

# Extraer respuesta (después del prompt)
response = full_text[len(prompt):].strip()

print("\n" + "="*70)
print("✂️ SOLO RESPUESTA (sin prompt):")
print("="*70)
print(response)
print("="*70)

print(f"\n📊 Longitud respuesta: {len(response)} caracteres")

if len(response) < 20:
    print("\n⚠️ PROBLEMA: Respuesta muy corta (<20 chars)")
    print("   El modelo no está generando suficiente texto")
else:
    print("\n✅ Respuesta tiene longitud razonable")