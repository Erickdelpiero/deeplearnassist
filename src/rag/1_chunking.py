# src/rag/dia2_1_chunking.py
"""
OBJETIVO: Dividir papers en fragmentos pequeños pero coherentes
¿POR QUÉ?: Los LLMs tienen límite de tokens. Necesitamos chunks manejables.
"""

from pathlib import Path
import json

def chunk_text(text, chunk_size=500, overlap=50):
    """
    Divide texto en fragmentos con overlap para mantener contexto
    
    chunk_size: palabras por fragmento
    overlap: palabras que se repiten entre chunks (para contexto)
    """
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if len(chunk.split()) > 50:  # Solo chunks con >50 palabras
            chunks.append(chunk)
    
    return chunks

# Directorios
processed_dir = Path('data/processed')
output_file = Path('data/chunks.json')

all_chunks = []

print("📝 Chunking papers...\n")

# Procesar cada paper
for txt_file in processed_dir.glob('*.txt'):
    print(f"📄 {txt_file.stem}...")
    
    # Leer texto
    with open(txt_file, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Dividir en chunks
    chunks = chunk_text(text)
    
    # Guardar con metadata
    for i, chunk in enumerate(chunks):
        all_chunks.append({
            'paper': txt_file.stem,
            'chunk_id': i,
            'text': chunk,
            'category': txt_file.stem.split('_')[0]  # CNNs, GANs, etc.
        })
    
    print(f"  ✅ {len(chunks)} chunks")

# Guardar todo
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(all_chunks, f, indent=2, ensure_ascii=False)

print(f"\n✅ Total: {len(all_chunks)} chunks")
print(f"💾 Guardado en: {output_file}")