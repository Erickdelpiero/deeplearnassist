"""
Validadores de calidad para dataset de training
"""

import re
import ast
import json
from typing import Dict, List, Tuple

class DatasetValidator:
    """Valida la calidad de los ejemplos generados"""
    
    def __init__(self, config):
        self.config = config
        self.validation_criteria = config['validation']
    
    def validate_example(self, example: Dict) -> Tuple[bool, List[str]]:
        """
        Valida un ejemplo completo
        
        Args:
            example: diccionario con query, context, response, metadata
            
        Returns:
            (is_valid, errors): tupla con validez y lista de errores
        """
        errors = []
        
        # Validar estructura
        required_fields = ['query', 'context', 'response', 'metadata']
        for field in required_fields:
            if field not in example:
                errors.append(f"Falta campo requerido: {field}")
        
        if errors:
            return False, errors
        
        # Validar query
        query_valid, query_errors = self._validate_query(example['query'])
        errors.extend(query_errors)
        
        # Validar context
        context_valid, context_errors = self._validate_context(example['context'])
        errors.extend(context_errors)
        
        # Validar response
        response_valid, response_errors = self._validate_response(
            example['response'], 
            example['metadata'].get('type')
        )
        errors.extend(response_errors)
        
        # Validar metadata
        metadata_valid, metadata_errors = self._validate_metadata(example['metadata'])
        errors.extend(metadata_errors)
        
        is_valid = len(errors) == 0
        return is_valid, errors
    
    def _validate_query(self, query: str) -> Tuple[bool, List[str]]:
        """Valida la query"""
        errors = []
        
        if not query or not isinstance(query, str):
            errors.append("Query vacía o no es string")
            return False, errors
        
        min_length = self.validation_criteria['min_query_length']
        if len(query) < min_length:
            errors.append(f"Query muy corta: {len(query)} < {min_length}")
        
        # Query debe terminar con signo de interrogación o ser imperativa
        if not (query.strip().endswith('?') or 
                any(query.lower().startswith(word) for word in ['dame', 'muestra', 'implementa', 'explica', 'compara'])):
            errors.append("Query no parece ser una pregunta válida")
        
        return len(errors) == 0, errors
    
    def _validate_context(self, context: str) -> Tuple[bool, List[str]]:
        """Valida el context"""
        errors = []
        
        if not context or not isinstance(context, str):
            errors.append("Context vacío o no es string")
            return False, errors
        
        # Context debe ser sustancial
        if len(context) < 100:
            errors.append(f"Context muy corto: {len(context)} caracteres")
        
        # Context debe parecer fragmento de paper (contener términos técnicos)
        technical_indicators = ['neural', 'network', 'layer', 'training', 'model', 
                               'architecture', 'learning', 'optimization']
        if not any(term in context.lower() for term in technical_indicators):
            errors.append("Context no parece técnico/académico")
        
        return len(errors) == 0, errors
    
    def _validate_response(self, response: str, question_type: str) -> Tuple[bool, List[str]]:
        """Valida la response según el tipo de pregunta"""
        errors = []
        
        if not response or not isinstance(response, str):
            errors.append("Response vacía o no es string")
            return False, errors
        
        min_length = self.validation_criteria['min_response_length']
        max_length = self.validation_criteria['max_response_length']
        
        if len(response) < min_length:
            errors.append(f"Response muy corta: {len(response)} < {min_length}")
        
        if len(response) > max_length:
            errors.append(f"Response muy larga: {len(response)} > {max_length}")
        
        # Validaciones específicas por tipo
        if question_type == 'code_implementation':
            code_valid, code_errors = self._validate_code_in_response(response)
            errors.extend(code_errors)
        
        # Response debe mencionar paper (excepto algunas comparaciones)
        if self.validation_criteria['check_paper_citation']:
            if not any(word in response.lower() for word in ['paper', 'et al', '20']):
                errors.append("Response no cita paper original")
        
        return len(errors) == 0, errors
    
    def _validate_code_in_response(self, response: str) -> Tuple[bool, List[str]]:
        """Valida el código PyTorch en la response"""
        errors = []
        
        # Debe contener bloque de código
        if '```python' not in response:
            errors.append("Falta bloque de código Python")
            return False, errors
        
        # Extraer código
        code_blocks = re.findall(r'```python\n(.*?)```', response, re.DOTALL)
        if not code_blocks:
            errors.append("No se pudo extraer código Python")
            return False, errors
        
        code = code_blocks[0]
        
        # Debe tener imports de PyTorch
        required_imports = self.validation_criteria['required_imports']
        for imp in required_imports:
            if imp not in code:
                errors.append(f"Falta import: {imp}")
        
        # Debe tener definición de clase
        if 'class ' not in code or '(nn.Module)' not in code:
            errors.append("Código no define clase nn.Module")
        
        # Debe tener método forward
        if 'def forward(' not in code:
            errors.append("Falta método forward")
        
        # Verificar número mínimo de líneas
        code_lines = [line for line in code.split('\n') if line.strip() and not line.strip().startswith('#')]
        min_lines = self.validation_criteria['min_code_lines']
        if len(code_lines) < min_lines:
            errors.append(f"Código muy corto: {len(code_lines)} líneas < {min_lines}")
        
        # Validar sintaxis Python básica
        if self.validation_criteria['check_pytorch_syntax']:
            try:
                ast.parse(code)
            except SyntaxError as e:
                errors.append(f"Error de sintaxis en código: {str(e)}")
        
        return len(errors) == 0, errors
    
    def _validate_metadata(self, metadata: Dict) -> Tuple[bool, List[str]]:
        """Valida el metadata"""
        errors = []
        
        required_meta_fields = ['paper', 'type', 'api']
        for field in required_meta_fields:
            if field not in metadata:
                errors.append(f"Falta campo en metadata: {field}")
        
        # API debe ser válida
        if metadata.get('api') not in ['claude', 'gemini']:
            errors.append(f"API inválida: {metadata.get('api')}")
        
        # Type debe ser válido
        valid_types = ['code_implementation', 'technical_comparison', 
                      'conceptual_explanation', 'practical_application']
        if metadata.get('type') not in valid_types:
            errors.append(f"Tipo inválido: {metadata.get('type')}")
        
        return len(errors) == 0, errors
    
    def validate_dataset(self, dataset: List[Dict]) -> Dict:
        """
        Valida un dataset completo
        
        Args:
            dataset: lista de ejemplos
            
        Returns:
            dict: estadísticas de validación
        """
        total = len(dataset)
        valid_count = 0
        invalid_examples = []
        error_summary = {}
        
        for i, example in enumerate(dataset):
            is_valid, errors = self.validate_example(example)
            
            if is_valid:
                valid_count += 1
            else:
                invalid_examples.append({
                    'index': i,
                    'paper': example.get('metadata', {}).get('paper', 'unknown'),
                    'errors': errors
                })
                
                # Acumular errores para resumen
                for error in errors:
                    error_type = error.split(':')[0]
                    error_summary[error_type] = error_summary.get(error_type, 0) + 1
        
        return {
            'total_examples': total,
            'valid_examples': valid_count,
            'invalid_examples': total - valid_count,
            'validation_rate': valid_count / total if total > 0 else 0,
            'invalid_details': invalid_examples,
            'error_summary': error_summary
        }
    
    def filter_valid_examples(self, dataset: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        Filtra dataset separando válidos e inválidos
        
        Returns:
            (valid_examples, invalid_examples)
        """
        valid = []
        invalid = []
        
        for example in dataset:
            is_valid, errors = self.validate_example(example)
            if is_valid:
                valid.append(example)
            else:
                example_copy = example.copy()
                example_copy['validation_errors'] = errors
                invalid.append(example_copy)
        
        return valid, invalid

class DatasetQualityAnalyzer:
    """Analiza la calidad general del dataset"""
    
    @staticmethod
    def analyze_distribution(dataset: List[Dict]) -> Dict:
        """Analiza la distribución de ejemplos"""
        distribution = {
            'by_paper': {},
            'by_type': {},
            'by_api': {},
            'avg_lengths': {
                'query': 0,
                'context': 0,
                'response': 0
            }
        }
        
        total_query_len = 0
        total_context_len = 0
        total_response_len = 0
        
        for example in dataset:
            metadata = example.get('metadata', {})
            
            # Por paper
            paper = metadata.get('paper', 'unknown')
            distribution['by_paper'][paper] = distribution['by_paper'].get(paper, 0) + 1
            
            # Por tipo
            qtype = metadata.get('type', 'unknown')
            distribution['by_type'][qtype] = distribution['by_type'].get(qtype, 0) + 1
            
            # Por API
            api = metadata.get('api', 'unknown')
            distribution['by_api'][api] = distribution['by_api'].get(api, 0) + 1
            
            # Longitudes
            total_query_len += len(example.get('query', ''))
            total_context_len += len(example.get('context', ''))
            total_response_len += len(example.get('response', ''))
        
        total = len(dataset)
        if total > 0:
            distribution['avg_lengths'] = {
                'query': total_query_len / total,
                'context': total_context_len / total,
                'response': total_response_len / total
            }
        
        return distribution
    
    @staticmethod
    def check_balance(dataset: List[Dict]) -> Dict:
        """Verifica el balance del dataset"""
        distribution = DatasetQualityAnalyzer.analyze_distribution(dataset)
        
        # Calcular desviación estándar de ejemplos por paper
        counts = list(distribution['by_paper'].values())
        if counts:
            avg = sum(counts) / len(counts)
            variance = sum((x - avg) ** 2 for x in counts) / len(counts)
            std_dev = variance ** 0.5
            
            return {
                'is_balanced': std_dev < (avg * 0.2),  # < 20% de desviación
                'avg_per_paper': avg,
                'std_deviation': std_dev,
                'min_examples': min(counts),
                'max_examples': max(counts),
                'distribution': distribution
            }
        
        return {'is_balanced': False, 'distribution': distribution}

if __name__ == "__main__":
    # Test del validador
    from config import TRAINING_CONFIG
    
    validator = DatasetValidator(TRAINING_CONFIG)
    
    # Ejemplo válido
    valid_example = {
        'query': '¿Cómo implementar ResNet en PyTorch?',
        'context': 'ResNet introduces residual connections that allow training of very deep neural networks...',
        'response': '''# ResNet Implementation
        
## Explicación
ResNet (He et al., 2015) introduce skip connections...

## Código PyTorch
```python
import torch
import torch.nn as nn

class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7)
    
    def forward(self, x):
        return self.conv1(x)
```''',
        'metadata': {
            'paper': 'ResNet',
            'type': 'code_implementation',
            'api': 'claude'
        }
    }
    
    is_valid, errors = validator.validate_example(valid_example)
    print(f"Ejemplo válido: {is_valid}")
    if errors:
        print(f"Errores: {errors}")