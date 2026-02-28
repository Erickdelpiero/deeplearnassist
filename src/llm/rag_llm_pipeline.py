# src/llm/3_rag_llm_pipeline.py
"""
OBJETIVO: Unir TODO - RAG + Claude API
¿QUÉ HACE?: 
  1. Recibe pregunta del usuario
  2. Busca en papers con RAG (Día 2)
  3. Envía contexto + pregunta a Claude
  4. Devuelve respuesta completa

ESTE ES EL CORAZÓN DEL SISTEMA
"""

import os
import json
import numpy as np
import faiss
from pathlib import Path
from dotenv import load_dotenv
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

# Importar prompts del script anterior
import sys
sys.path.append(str(Path(__file__).parent))
from prompt_templates import get_system_prompt, get_complete_prompt

# Cargar variables de entorno
load_dotenv()


class DeepLearnRAG:
    """
    Clase principal que encapsula todo el sistema RAG + LLM
    """
    
    def __init__(self):
        """
        Inicializa todos los componentes:
        - Modelo de embeddings (para convertir queries)
        - Índice FAISS (para búsqueda)
        - Metadata (para recuperar textos)
        - Cliente Claude (para generar respuestas)
        """
        print("🚀 Inicializando DeepLearnRAG...\n")
        
        # 1. Cargar modelo de embeddings
        print("📥 Cargando modelo de embeddings...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_model = self.embedding_model.to('cpu')
        print("✅ Modelo cargado\n")
        
        # 2. Cargar índice FAISS
        print("📂 Cargando índice FAISS...")
        index_file = Path('data/embeddings/faiss.index')
        self.index = faiss.read_index(str(index_file))
        print(f"✅ {self.index.ntotal} vectores cargados\n")
        
        # 3. Cargar metadata
        print("📂 Cargando metadata...")
        metadata_file = Path('data/embeddings/metadata.json')
        with open(metadata_file, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        print(f"✅ {len(self.metadata)} chunks cargados\n")
        
        # 4. Inicializar cliente Claude
        print("🔌 Conectando con Claude API...")
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("❌ ANTHROPIC_API_KEY no encontrada en .env")
        self.client = Anthropic(api_key=api_key)
        print("✅ Claude conectado\n")
        
        print("=" * 60)
        print("✅ SISTEMA LISTO")
        print("=" * 60)
        print()
    
    
    def retrieve(self, query, top_k=5):
        """
        PASO 1: Recuperar fragmentos relevantes (RAG)
        
        Args:
            query: Pregunta del usuario
            top_k: Cuántos fragmentos devolver
        
        Returns:
            Lista de chunks relevantes con metadata
        """
        # Convertir query a embedding
        query_embedding = self.embedding_model.encode(
            [query], 
            convert_to_numpy=True
        )
        
        # Buscar en FAISS
        distances, indices = self.index.search(
            query_embedding.astype('float32'), 
            top_k
        )
        
        # Recuperar chunks
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            chunk = self.metadata[idx]
            results.append({
                'paper': chunk['paper'],
                'category': chunk['category'],
                'text': chunk['text'],
                'distance': float(dist)
            })
        
        return results
    
    
    def generate(self, query, context_chunks):
        """
        PASO 2: Generar respuesta con Claude
        
        Args:
            query: Pregunta del usuario
            context_chunks: Fragmentos del RAG
        
        Returns:
            Respuesta completa de Claude
        """
        # Crear prompt usando la plantilla
        user_prompt = get_complete_prompt(query, context_chunks)
        system_prompt = get_system_prompt()
        
        # Llamar a Claude
        message = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            #model="claude-3-5-haiku-20241022",
            max_tokens=2000,  # Más tokens para explicación + código
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ]
        )
        
        # Extraer respuesta
        response = message.content[0].text
        
        return response
    
    
    def ask(self, query, top_k=5, verbose=True):
        """
        FUNCIÓN PRINCIPAL: Pregunta → Respuesta completa
        
        Combina retrieve + generate
        
        Args:
            query: Tu pregunta
            top_k: Cuántos papers buscar
            verbose: Mostrar proceso paso a paso
        
        Returns:
            Dict con respuesta + metadata
        """
        if verbose:
            print("=" * 60)
            print(f"❓ PREGUNTA: {query}")
            print("=" * 60)
            print()
        
        # PASO 1: Retrieve
        if verbose:
            print("🔍 Buscando en papers...")
        
        chunks = self.retrieve(query, top_k)
        
        if verbose:
            print(f"✅ Encontrados {len(chunks)} fragmentos relevantes:")
            for i, chunk in enumerate(chunks[:3], 1):
                print(f"   {i}. {chunk['paper']} (distancia: {chunk['distance']:.2f})")
            print()
        
        # PASO 2: Generate
        if verbose:
            print("🤖 Generando respuesta con Claude...")
            print()
        
        response = self.generate(query, chunks)
        
        if verbose:
            print("=" * 60)
            print("📝 RESPUESTA:")
            print("=" * 60)
            print(response)
            print()
        
        # Retornar todo
        return {
            'query': query,
            'chunks': chunks,
            'response': response
        }


# Testing del sistema completo
if __name__ == "__main__":
    
    # Crear instancia del sistema
    rag = DeepLearnRAG()
    
    # Pregunta de prueba
    print("\n" + "=" * 60)
    print("🧪 TEST DEL SISTEMA COMPLETO")
    print("=" * 60)
    print()
    
    # Test: ResNet
    result = rag.ask(
        query="Explica qué es ResNet y por qué usa skip connections. Dame código PyTorch básico.",
        top_k=3
    )
    
    print("\n" + "=" * 60)
    print("✅ TEST COMPLETADO")
    print("=" * 60)
    print(f"\n💰 Costo aproximado: ~$0.03")