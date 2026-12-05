"""
Configuración para generación de dataset
OPTIMIZADO PARA CLAUDE API ÚNICAMENTE
"""

import os
from pathlib import Path

# Rutas del proyecto
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAINING_DATA_DIR = DATA_DIR / "training"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"

# Crear directorios si no existen
(TRAINING_DATA_DIR / "raw").mkdir(parents=True, exist_ok=True)
(TRAINING_DATA_DIR / "processed").mkdir(parents=True, exist_ok=True)

# Configuración de APIs
API_CONFIG = {
    'claude': {
        'model': 'claude-sonnet-4-20250514',
        'max_tokens': 2500,
        'temperature': 0.3,
        'rate_limit': 0.5,   # Segundos entre requests
    },
    'gemini': {
        'model': 'gemini-2.5-pro',
        'max_tokens': 2000,
        'temperature': 0.5,
        'rate_limit': 1,
    }
}

# Papers disponibles en el vectorstore
PAPERS = [
    'VGG',
    'ViT',
    'YOLO',
    'VAE'
]

# Tipos de preguntas y su distribución
# MODIFICADO: TODO con Claude API
QUESTION_TYPES = {
    # Claude API - Genera TODOS los tipos de preguntas
    'claude': [
        {
            'type': 'code_implementation',
            'count': 6,  # 6 por paper
            'description': 'Implementación completa en PyTorch'
        },
        {
            'type': 'technical_comparison',
            'count': 6,  # 6 por paper
            'description': 'Comparación técnica con otras arquitecturas'
        },
        {
            'type': 'conceptual_explanation',
            'count': 6,  # 6 por paper
            'description': 'Explicación detallada de conceptos'
        },
        {
            'type': 'practical_application',
            'count': 6,  # 6 por paper
            'description': 'Casos de uso y aplicaciones prácticas'
        }
    ],
    
    # Gemini API - Deshabilitado (problemas con rate limits y safety filters)
    'gemini': []
}

# Total esperado: 16 papers × 24 ejemplos = 384 ejemplos
TOTAL_EXAMPLES_TARGET = len(PAPERS) * sum(
    q['count'] for api in QUESTION_TYPES.values() for q in api
)

# Configuración de generación
GENERATION_CONFIG = {
    'examples_per_paper': 24,  # Reducido de 32 a 24 (más manejable)
    'parallel_execution': False,  # Secuencial para mejor control
    'save_intermediate': True,  # Guardar cada 10 ejemplos
    'retry_failed': True,
    'max_retries': 3,
    'validation_enabled': True,
}

# Criterios de validación
VALIDATION_CRITERIA = {
    'min_query_length': 20,
    'min_response_length': 150,
    'min_code_lines': 10,  # Para preguntas de código
    'required_imports': ['import torch', 'import torch.nn'],  # Para código
    'max_response_length': 10000,
    'check_pytorch_syntax': True,
    'check_paper_citation': True,
}

# Split de dataset
DATASET_SPLIT = {
    'train': 0.8,
    'validation': 0.2,
    'seed': 42,  # Para reproducibilidad
}

# Configuración de logging
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': TRAINING_DATA_DIR / 'dataset_generation.log'
}

# Archivos de salida
OUTPUT_FILES = {
    'claude_raw': TRAINING_DATA_DIR / 'raw' / 'claude_examples.json',
    'gemini_raw': TRAINING_DATA_DIR / 'raw' / 'gemini_examples.json',
    'combined_raw': TRAINING_DATA_DIR / 'raw' / 'combined_raw.json',
    'train': TRAINING_DATA_DIR / 'processed' / 'dataset_train.json',
    'validation': TRAINING_DATA_DIR / 'processed' / 'dataset_val.json',
    'stats': TRAINING_DATA_DIR / 'processed' / 'dataset_stats.json',
    'test_queries': TRAINING_DATA_DIR / 'test_queries.json',
}

# Configuración completa exportada
TRAINING_CONFIG = {
    'apis': API_CONFIG,
    'papers': PAPERS,
    'question_types': QUESTION_TYPES,
    'generation': GENERATION_CONFIG,
    'validation': VALIDATION_CRITERIA,
    'split': DATASET_SPLIT,
    'output': OUTPUT_FILES,
    'target_size': TOTAL_EXAMPLES_TARGET,
}

if __name__ == "__main__":
    print("="*60)
    print("CONFIGURACIÓN DE GENERACIÓN DE DATASET")
    print("="*60)
    print(f"\n📊 Total de papers: {len(PAPERS)}")
    print(f"📝 Ejemplos por paper: {GENERATION_CONFIG['examples_per_paper']}")
    print(f"🎯 Total objetivo: {TOTAL_EXAMPLES_TARGET} ejemplos")
    print(f"\n📂 Directorios:")
    print(f"  - Training data: {TRAINING_DATA_DIR}")
    print(f"  - Vectorstore: {VECTORSTORE_DIR}")
    print(f"\n🤖 API configurada:")
    print(f"  - Claude: {API_CONFIG['claude']['model']}")
    print(f"    • code_implementation: 6/paper")
    print(f"    • technical_comparison: 6/paper")
    print(f"    • conceptual_explanation: 6/paper")
    print(f"    • practical_application: 6/paper")
    print(f"\n✅ Configuración cargada correctamente")