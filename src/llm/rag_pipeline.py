"""
Pipeline RAG Unificado para DeepLearnAssist
Soporta:
- Modelos locales (Quantized, LoRA, Fine-tuned)
- Claude API
- Sistema de retrieval con FAISS
"""

import os
import faiss
import pickle
from pathlib import Path
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer
import anthropic
from dotenv import load_dotenv
import logging
import torch ### CAMBIO ###: Importar torch

# ### CAMBIO ###: Importar nuestro NUEVO cargador de modelos
from .local_model import load_model_and_tokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Cargar variables de entorno
load_dotenv()


class RAGPipeline:
    """
    Pipeline RAG que funciona con múltiples backends:
    - Modelos locales (Mistral, Llama, GPT-2, etc.)
    - Claude API
    """
    
    def __init__(
        self,
        model_type: str = "local",  # 'local' o 'claude'
        model_name: str = "mistral-7b", # Clave del MODEL_CONFIG en local_model.py
        vectorstore_path: str = "data/vectorstore",
        top_k: int = 3
    ):
        """
        Inicializa el pipeline RAG.
        
        Args:
            model_type: Tipo de modelo ('local' o 'claude')
            model_name: Clave del modelo (ej. 'mistral-7b' o 'gpt2-lora')
            vectorstore_path: Ruta al vectorstore FAISS
            top_k: Número de documentos a recuperar
        """
        self.model_type = model_type
        self.model_name = model_name
        self.top_k = top_k
        
        logger.info(f"🔧 Inicializando RAG Pipeline...")
        logger.info(f"   Tipo: {model_type}")
        logger.info(f"   Modelo: {model_name}")
        
        # 1. Cargar vectorstore (FAISS + metadata)
        self._load_vectorstore(vectorstore_path)
        
        # 2. Cargar embedding model
        logger.info(f"📊 Cargando modelo de embeddings...")
        self.embedding_model = SentenceTransformer('BAAI/bge-large-en-v1.5')
        
        # 3. Inicializar el modelo de generación
        if model_type == "local":
            logger.info(f"🤖 Cargando modelo local: {model_name}")
            
            # ### CAMBIO ###: Usar nuestro nuevo cargador
            self.llm, self.tokenizer = load_model_and_tokenizer(model_name)
            if self.llm is None or self.tokenizer is None:
                raise RuntimeError(f"No se pudo cargar el modelo local: {model_name}")
            
            self.client = None
            
        elif model_type == "claude":
            logger.info(f"🤖 Configurando Claude API...")
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("❌ ANTHROPIC_API_KEY no encontrada en .env")
            self.client = anthropic.Anthropic(api_key=api_key)
            self.llm = None
            self.tokenizer = None
        else:
            raise ValueError(f"model_type inválido: {model_type}. Usa 'local' o 'claude'")
        
        logger.info(f"✅ Pipeline inicializado correctamente\n")
    
    def _load_vectorstore(self, vectorstore_path: str):
        """Carga el índice FAISS y metadata"""
        index_path = Path(vectorstore_path) / "faiss_index" / "index.faiss"
        metadata_path = Path(vectorstore_path) / "metadata.pkl"
        
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"❌ Vectorstore no encontrado en {vectorstore_path}\n"
                f"   Ejecuta primero: python run.py setup"
            )
        
        # Cargar índice FAISS
        self.index = faiss.read_index(str(index_path))
        
        # Cargar metadata (textos de los chunks)
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        
        logger.info(f"✅ Vectorstore cargado: {len(self.metadata)} chunks")
    
    def retrieve(self, query: str) -> List[Dict]:
        """
        Recupera los chunks más relevantes del vectorstore.
        """
        # Generar embedding de la query
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        
        # Buscar en FAISS
        distances, indices = self.index.search(query_embedding, self.top_k)
        
        # Construir resultados
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.metadata):
                chunk_data = self.metadata[idx]
                results.append({
                    "text": chunk_data.get("text", ""),
                    "source": chunk_data.get("source", "Unknown"),
                    "distance": float(distance)
                })
        
        return results
    
    def _format_context(self, retrieved_docs: List[Dict]) -> str:
        """Formatea los documentos recuperados como contexto"""
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            context_parts.append(
                f"[Documento {i} - {doc['source']}]\n{doc['text']}\n"
            )
        return "\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Construye el prompt mejorado para el modelo"""
        
        # Nota: Este prompt tan complejo funcionará bien en Claude y Mistral,
        # pero podría ser demasiado para GPT2.
        prompt = f"""Eres un experto en Deep Learning y PyTorch. Tu trabajo es responder preguntas técnicas sobre arquitecturas de Deep Learning basándote ÚNICAMENTE en los papers proporcionados.

FRAGMENTOS DE PAPERS:
{context}

PREGUNTA DEL USUARIO:
{query}

INSTRUCCIONES IMPORTANTES:
1. Responde SOLO con información de los papers proporcionados
2. Si la pregunta pide código, SIEMPRE incluye implementación completa en PyTorch
3. Usa este formato EXACTO:

---
## 📖 EXPLICACIÓN

[Explicación técnica clara basada en los papers. Menciona conceptos clave y el paper de origen]

## 💻 CÓDIGO PYTORCH
```python
import torch
import torch.nn as nn

class MiArquitectura(nn.Module):
    def __init__(self):
        super().__init__()
        # Implementación completa aquí
        
    def forward(self, x):
        # Forward pass
        return x

# Ejemplo de uso
model = MiArquitectura()
print(model)
```

## 📚 REFERENCIAS

- Paper usado: [Nombre del paper del cual obtuviste la información]
---

IMPORTANTE: 
- Si NO hay código en la pregunta, omite la sección de código
- Si NO tienes información suficiente en los papers, di claramente que no está disponible
- NUNCA inventes información que no esté en los papers

RESPUESTA:"""
        
        return prompt
    
    def query(self, user_query: str, return_sources: bool = True) -> Dict:
        """
        Ejecuta el pipeline RAG completo.
        """
        logger.info(f"🔍 Query: {user_query[:100]}...")
        
        # 1. Retrieve - buscar documentos relevantes
        retrieved_docs = self.retrieve(user_query)
        logger.info(f"📚 Recuperados {len(retrieved_docs)} documentos")
        
        # 2. Format context
        context = self._format_context(retrieved_docs)
        
        # 3. Build prompt
        prompt = self._build_prompt(user_query, context)
        
        # 4. Generate - usar el modelo para generar respuesta
        if self.model_type == "local":
            response = self._generate_local(prompt)
        else:  # claude
            response = self._generate_claude(prompt)
        
        # 5. Construir resultado
        result = {
            "response": response,
            "model_type": self.model_type,
            "model_name": self.model_name
        }
        
        if return_sources:
            result["sources"] = retrieved_docs
        
        return result
    
    # ### CAMBIO ###: Lógica de generación local actualizada
    def _generate_local(self, prompt: str) -> str:
        """Genera respuesta con modelo local (usando transformers)"""
        logger.info(f"🤖 Generando con {self.model_name}...")
        device = self.llm.device
        
        # 1. Tokenizar el prompt completo
        # Truncamos para asegurarnos que quepa en el contexto del modelo
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=2048 # Longitud de contexto segura
        ).to(device)
        
        # 2. Generar
        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs,
                max_new_tokens=512,  # Número de tokens a generar
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # 3. Decodificar SÓLO los tokens nuevos
        input_length = inputs.input_ids.shape[1]
        response = self.tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
        
        return response
    
    def _generate_claude(self, prompt: str) -> str:
        """Genera respuesta con Claude API"""
        logger.info(f"🤖 Generando con Claude API...")
        
        try:
            message = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2000,
                temperature=0.7,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return message.content[0].text
            
        except Exception as e:
            logger.error(f"❌ Error con Claude API: {e}")
            return f"Error: {str(e)}"
    
    def get_pipeline_info(self) -> Dict:
        """Información del pipeline"""
        info = {
            "model_type": self.model_type,
            "vectorstore_chunks": len(self.metadata),
            "top_k": self.top_k
        }
        
        if self.model_type == "local":
            # ### CAMBIO ###: Info simple del modelo
            info["model_name"] = self.model_name
            try:
                info["parameters"] = f"{self.llm.num_parameters() / 1e6:.1f}M"
            except:
                info["parameters"] = "N/A"
        else:
            info["model_name"] = "Claude Sonnet 4"
            info["api_configured"] = self.client is not None
        
        return info


# Para testing rápido
if __name__ == "__main__":
    print("🧪 Testing RAG Pipeline...\n")
    
    # ### CAMBIO ###: Probar con mistral-7b por defecto
    print("=" * 70)
    print("TEST 1: Modelo Local (Mistral-7B)")
    print("=" * 70)
    
    rag_local = RAGPipeline(
        model_type="local",
        model_name="mistral-7b" # <--- ¡Probando con el modelo que funciona!
    )
    
    query = "Explica qué es ResNet y sus skip connections"
    result = rag_local.query(query)
    
    print(f"\n💬 Query: {query}")
    print(f"\n🤖 Modelo: {result['model_name']}")
    print(f"\n📝 Respuesta:\n{result['response']}")
    print(f"\n📚 Fuentes usadas:")
    for i, source in enumerate(result['sources'], 1):
        print(f"   {i}. {source['source']} (Dist: {source['distance']:.2f})")
    
    print("\n" + "=" * 70)
    print("✅ Test completado")