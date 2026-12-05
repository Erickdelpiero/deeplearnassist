"""
Adaptive RAG: Ajusta parámetros según tipo de query
"""

import re
from typing import Dict, List
from .rag_pipeline import RAGPipeline
from ..rag.hybrid_retriever import HybridRetriever

class AdaptiveRAG:
    """RAG adaptativo con clasificación de queries"""
    
    QUERY_TYPES = {
        'code': ['código', 'implementa', 'pytorch', 'código', 'class', 'def', 'ejemplo'],
        'comparison': ['compara', 'diferencia', 'vs', 'versus', 'mejor', 'cuál'],
        'explanation': ['explica', 'qué es', 'cómo funciona', 'describe', 'detalla'],
        'application': ['cuándo', 'usar', 'aplicar', 'caso de uso', 'práctica']
    }
    
    def __init__(self, model_type: str = "claude", model_name: str = None):
        self.retriever = HybridRetriever()
        self.pipeline = RAGPipeline(model_type=model_type, model_name=model_name)
    
    def classify_query(self, query: str) -> str:
        """Clasifica el tipo de pregunta"""
        query_lower = query.lower()
        
        scores = {qtype: 0 for qtype in self.QUERY_TYPES}
        
        for qtype, keywords in self.QUERY_TYPES.items():
            for keyword in keywords:
                if keyword in query_lower:
                    scores[qtype] += 1
        
        # Tipo con mayor score
        query_type = max(scores, key=scores.get)
        
        # Default si no hay match
        if scores[query_type] == 0:
            query_type = 'explanation'
        
        return query_type
    
    def get_adaptive_top_k(self, query_type: str, query_length: int) -> int:
        """Determina top_k según tipo y complejidad"""
        base_k = {
            'code': 3,          # Código necesita menos contexto
            'comparison': 7,    # Comparaciones necesitan más papers
            'explanation': 5,   # Explicaciones balanceadas
            'application': 4    # Aplicaciones específicas
        }
        
        k = base_k.get(query_type, 5)
        
        # Ajustar por longitud de query
        if query_length > 100:
            k += 2  # Query compleja necesita más contexto
        
        return min(k, 10)  # Máximo 10
    
    def query(self, user_query: str) -> Dict:
        """Ejecuta query adaptativa"""
        
        # 1. Clasificar query
        query_type = self.classify_query(user_query)
        
        # 2. Determinar top_k
        top_k = self.get_adaptive_top_k(query_type, len(user_query))
        
        # 3. Hybrid retrieval
        retrieved_docs = self.retriever.hybrid_search(user_query, top_k=top_k)
        
        # 4. Generar respuesta (usar pipeline existente)
        self.pipeline.top_k = top_k
        result = self.pipeline.query(user_query, return_sources=True)
        
        # 5. Añadir metadata
        result['query_type'] = query_type
        result['adaptive_top_k'] = top_k
        result['retrieval_method'] = 'hybrid'
        
        return result