"""
Utilidades para generación de dataset
"""

import os
import json
import time
import random
from typing import Dict, List, Optional
from anthropic import Anthropic
import google.generativeai as genai
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

class APIClient:
    """Cliente unificado para Claude y Gemini"""
    
    def __init__(self, api_type: str, config: Dict):
        """
        Inicializa el cliente de API
        
        Args:
            api_type: 'claude' o 'gemini'
            config: configuración de la API
        """
        self.api_type = api_type
        self.config = config
        self.rate_limit = config['rate_limit']
        self.last_request_time = 0
        
        if api_type == 'claude':
            api_key = os.getenv('ANTHROPIC_API_KEY')
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY no encontrada")
            self.client = Anthropic(api_key=api_key)
            
        elif api_type == 'gemini':
            api_key = os.getenv('GEMINI_API_KEY')
            if not api_key:
                raise ValueError("GEMINI_API_KEY no encontrada")
            genai.configure(api_key=api_key)
            self.client = genai.GenerativeModel(config['model'])
        
        else:
            raise ValueError(f"API type no soportado: {api_type}")
    
    def _wait_for_rate_limit(self):
        """Espera el tiempo necesario para respetar rate limit"""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self.last_request_time = time.time()
    
    def generate(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """
        Genera respuesta usando la API
        
        Args:
            prompt: prompt para la API
            max_retries: intentos máximos
            
        Returns:
            str: respuesta de la API o None si falla
        """
        for attempt in range(max_retries):
            try:
                self._wait_for_rate_limit()
                
                if self.api_type == 'claude':
                    response = self._generate_claude(prompt)
                else:
                    response = self._generate_gemini(prompt)
                
                return response
                
            except Exception as e:
                print(f"  ⚠️  Intento {attempt + 1}/{max_retries} falló: {str(e)}")
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) + random.uniform(0, 1)  # Exponential backoff
                    print(f"  ⏳ Esperando {wait_time:.1f}s antes de reintentar...")
                    time.sleep(wait_time)
                else:
                    print(f"  ❌ Falló después de {max_retries} intentos")
                    return None
        
        return None
    
    def _generate_claude(self, prompt: str) -> str:
        """Genera con Claude API"""
        message = self.client.messages.create(
            model=self.config['model'],
            max_tokens=self.config['max_tokens'],
            temperature=self.config['temperature'],
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text
    
    def _generate_gemini(self, prompt: str) -> str:
        """Genera con Gemini API"""
        response = self.client.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=self.config['max_tokens'],
                temperature=self.config['temperature'],
            )
        )
        return response.text

class ResponseParser:
    """Parser para respuestas de APIs"""
    
    @staticmethod
    def extract_json(text: str) -> Optional[Dict]:
        """
        Extrae JSON de una respuesta, manejando markdown y otros formatos
        
        Args:
            text: texto que puede contener JSON
            
        Returns:
            dict o None si no se puede parsear
        """
        # Limpiar markdown
        text = text.strip()
        
        # Remover bloques markdown
        if text.startswith('```json'):
            text = text[7:]
        if text.startswith('```'):
            text = text[3:]
        if text.endswith('```'):
            text = text[:-3]
        
        text = text.strip()
        
        # Intentar parsear directamente
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        
        # Buscar JSON en el texto
        import re
        # Buscar desde { hasta }
        start = text.find('{')
        end = text.rfind('}')
        
        if start != -1 and end != -1 and start < end:
            json_text = text[start:end+1]
            try:
                return json.loads(json_text)
            except json.JSONDecodeError:
                pass
        
        return None
    
    @staticmethod
    def validate_json_structure(data: Dict) -> bool:
        """Valida que el JSON tenga la estructura esperada"""
        required_fields = ['query', 'context', 'response', 'metadata']
        return all(field in data for field in required_fields)

class DatasetSaver:
    """Maneja el guardado incremental del dataset"""
    
    def __init__(self, output_file: str):
        self.output_file = output_file
        self.examples = []
        self.load_existing()
    
    def load_existing(self):
        """Carga ejemplos existentes si el archivo existe"""
        if os.path.exists(self.output_file):
            try:
                with open(self.output_file, 'r', encoding='utf-8') as f:
                    self.examples = json.load(f)
                print(f"  📂 Cargados {len(self.examples)} ejemplos existentes")
            except Exception as e:
                print(f"  ⚠️  Error cargando archivo existente: {e}")
                self.examples = []
    
    def add_example(self, example: Dict):
        """Añade un ejemplo"""
        self.examples.append(example)
    
    def save(self):
        """Guarda todos los ejemplos"""
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(self.examples, f, indent=2, ensure_ascii=False)
    
    def save_incremental(self, interval: int = 10):
        """Guarda si se alcanzó el intervalo"""
        if len(self.examples) % interval == 0:
            self.save()
            print(f"  💾 Guardado incremental: {len(self.examples)} ejemplos")
    
    def get_count(self) -> int:
        """Retorna el número de ejemplos"""
        return len(self.examples)

class ProgressTracker:
    """Rastrea el progreso de generación"""
    
    def __init__(self, total_examples: int, papers: List[str]):
        self.total_examples = total_examples
        self.papers = papers
        self.completed = 0
        self.failed = 0
        self.by_paper = {paper: 0 for paper in papers}
        self.by_type = {}
        self.start_time = time.time()
    
    def update(self, paper: str, question_type: str, success: bool):
        """Actualiza el progreso"""
        if success:
            self.completed += 1
            self.by_paper[paper] += 1
            self.by_type[question_type] = self.by_type.get(question_type, 0) + 1
        else:
            self.failed += 1
    
    def get_stats(self) -> Dict:
        """Retorna estadísticas actuales"""
        elapsed = time.time() - self.start_time
        rate = self.completed / elapsed if elapsed > 0 else 0
        remaining = self.total_examples - self.completed
        eta = remaining / rate if rate > 0 else 0
        
        return {
            'completed': self.completed,
            'failed': self.failed,
            'total': self.total_examples,
            'progress_pct': (self.completed / self.total_examples * 100) if self.total_examples > 0 else 0,
            'elapsed_time': elapsed,
            'rate_per_min': rate * 60,
            'eta_minutes': eta / 60,
            'by_paper': self.by_paper,
            'by_type': self.by_type
        }
    
    def print_progress(self):
        """Imprime barra de progreso"""
        stats = self.get_stats()
        progress_pct = stats['progress_pct']
        completed = stats['completed']
        total = stats['total']
        
        # Barra de progreso
        bar_length = 40
        filled = int(bar_length * progress_pct / 100)
        bar = '█' * filled + '░' * (bar_length - filled)
        
        print(f"\n  [{bar}] {progress_pct:.1f}%")
        print(f"  ✅ Completados: {completed}/{total}")
        print(f"  ❌ Fallidos: {stats['failed']}")
        print(f"  ⏱️  Tiempo: {stats['elapsed_time']/60:.1f} min")
        print(f"  🚀 Velocidad: {stats['rate_per_min']:.1f} ejemplos/min")
        if stats['eta_minutes'] > 0 and stats['eta_minutes'] < 1000:
            print(f"  ⏳ ETA: {stats['eta_minutes']:.1f} min")

def load_rag_context(paper_name: str, vectorstore_path: str, top_k: int = 3) -> str:
    """
    Carga contexto relevante del RAG para un paper
    
    VERSIÓN SIMPLIFICADA que no depende del vectorstore si falla
    
    Args:
        paper_name: nombre del paper
        vectorstore_path: ruta al vectorstore
        top_k: número de chunks a recuperar
        
    Returns:
        str: contexto concatenado o texto genérico si falla
    """
    try:
        # Intentar cargar desde el vectorstore
        import pickle
        import faiss
        from pathlib import Path
        
        # Verificar que existen los archivos
        index_path = Path(vectorstore_path) / "faiss_index" / "index.faiss"
        metadata_path = Path(vectorstore_path) / "metadata.pkl"
        
        if not index_path.exists() or not metadata_path.exists():
            print(f"    ⚠️  Vectorstore no encontrado, usando contexto genérico")
            return _get_generic_context(paper_name)
        
        # Cargar vectorstore
        index = faiss.read_index(str(index_path))
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        # Filtrar chunks del paper específico
        paper_chunks = [
            chunk for chunk in metadata
            if paper_name.lower() in chunk.get('source', '').lower()
        ]
        
        if not paper_chunks:
            print(f"    ⚠️  No se encontraron chunks para {paper_name}, usando contexto genérico")
            return _get_generic_context(paper_name)
        
        # Seleccionar chunks aleatorios del paper
        import random
        selected = random.sample(paper_chunks, min(top_k, len(paper_chunks)))
        
        context_parts = []
        for i, chunk in enumerate(selected, 1):
            text = chunk.get('text', '')
            context_parts.append(f"[Fragment {i} from {paper_name}]:\n{text}")
        
        return "\n\n".join(context_parts)
        
    except Exception as e:
        print(f"    ⚠️  Error cargando contexto RAG: {e}")
        print(f"    ℹ️  Usando contexto genérico para {paper_name}")
        return _get_generic_context(paper_name)

def _get_generic_context(paper_name: str) -> str:
    """
    Retorna contexto genérico cuando el RAG no está disponible
    
    Args:
        paper_name: nombre del paper
        
    Returns:
        str: contexto genérico sobre el paper
    """
    # Contextos genéricos basados en conocimiento común
    generic_contexts = {
        'ResNet': """ResNet (Deep Residual Learning for Image Recognition) introduces skip connections that allow training very deep neural networks. The key innovation is the residual block that learns residual functions with reference to the layer inputs. This architecture won ImageNet 2015 and enables training of networks with hundreds of layers.""",
        
        'UNet': """U-Net is an encoder-decoder architecture for biomedical image segmentation. It features a contracting path to capture context and a symmetric expanding path for precise localization. Skip connections between encoder and decoder layers help preserve spatial information.""",
        
        'Attention': """The Attention mechanism allows models to focus on relevant parts of the input. In 'Attention Is All You Need', self-attention computes representations by relating different positions of a sequence. Multi-head attention runs multiple attention operations in parallel.""",
        
        'GAN': """Generative Adversarial Networks consist of two neural networks - a generator and a discriminator - competing in a zero-sum game. The generator creates fake samples while the discriminator tries to distinguish real from fake. This adversarial training leads to realistic generated samples.""",
        
        'VAE': """Variational Autoencoders are probabilistic generative models. The encoder maps inputs to a latent distribution, and the decoder generates samples from this distribution. The reparameterization trick enables backpropagation through the stochastic sampling process.""",
        
        'BERT': """BERT (Bidirectional Encoder Representations from Transformers) uses bidirectional training of Transformers. It's pre-trained on masked language modeling and next sentence prediction, then fine-tuned for downstream tasks. This approach achieved state-of-the-art results on many NLP benchmarks.""",
        
        'Transformer': """Transformers rely entirely on self-attention mechanisms, dispensing with recurrence. The architecture includes multi-head attention, position-wise feed-forward networks, and positional encodings. This enables parallelization and captures long-range dependencies effectively.""",
        
        'YOLO': """YOLO (You Only Look Once) is a real-time object detection system. It frames detection as a regression problem, predicting bounding boxes and class probabilities directly from images in a single evaluation. This makes it extremely fast while maintaining good accuracy.""",
    }
    
    # Retornar contexto específico o genérico
    if paper_name in generic_contexts:
        return f"[Context about {paper_name}]:\n{generic_contexts[paper_name]}"
    else:
        return f"[Context about {paper_name}]:\nThis is a foundational paper in deep learning that introduces important architectural innovations and training techniques. The paper has had significant impact on the field and is widely cited in subsequent research."

if __name__ == "__main__":
    print("Utilidades de dataset cargadas")
    
    # Test de parser
    test_json = '''```json
    {
        "query": "test",
        "context": "test",
        "response": "test",
        "metadata": {"paper": "test"}
    }
    ```'''
    
    result = ResponseParser.extract_json(test_json)
    print(f"Parser test: {'✅' if result else '❌'}")