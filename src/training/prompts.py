"""
Prompts optimizados para generación de dataset con Claude y Gemini
VERSIÓN CORREGIDA - Llaves escapadas correctamente
"""

# =============================================================================
# PROMPTS PARA CLAUDE API (Código + Comparaciones Técnicas)
# =============================================================================

CLAUDE_CODE_PROMPT = """Genera UN ejemplo de pregunta-respuesta para fine-tuning de un modelo de Deep Learning. Evita ser redundante y usa la mínima cantidad de texto necesaria.

## CONTEXTO DEL PAPER:
Paper: {paper_name}
Arquitectura: {architecture_type}
Conceptos clave: {key_concepts}

## TIPO DE PREGUNTA: Implementación de código PyTorch

## REQUISITOS ESTRICTOS:

### 1. QUERY (Pregunta):
- Debe solicitar implementación completa en PyTorch
- Debe ser específica sobre la arquitectura
- Ejemplos: "Implementa {paper_name} en PyTorch", "Dame el código de [componente] de {paper_name}"

### 2. CONTEXT (Contexto RAG):
- Incluye fragmentos técnicos del paper
- Menciona ecuaciones o algoritmos clave
- 2-3 párrafos del paper original

### 3. RESPONSE (Respuesta):
Debe seguir EXACTAMENTE este formato:

```
# {{Architecture}} Implementation

## Explicación Técnica
[2-3 párrafos explicando la arquitectura basado en {paper_name}, mencionar autores y año]

## Componentes Clave
- Component 1: [descripción]
- Component 2: [descripción]

## Código PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class {{ClassName}}(nn.Module):
    \"\"\"
    Implementación de {paper_name} basada en el paper original.
    
    Paper: {paper_name} ({{authors}}, {{year}})
    
    Args:
        param1 (type): descripción
        param2 (type): descripción
    \"\"\"
    def __init__(self, param1, param2):
        super({{ClassName}}, self).__init__()
        
        # Definir capas
        self.layer1 = nn.Conv2d(...)
        self.layer2 = nn.BatchNorm2d(...)
        # ... más capas
        
    def forward(self, x):
        \"\"\"
        Forward pass.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            torch.Tensor: Output tensor
        \"\"\"
        # Implementación del forward pass
        out = self.layer1(x)
        out = F.relu(out)
        # ... más operaciones
        
        return out

# Ejemplo de uso
if __name__ == "__main__":
    model = {{ClassName}}(...)
    x = torch.randn(2, 3, 224, 224)  # Batch de ejemplo
    output = model(x)
    print(f"Input shape: {{{{x.shape}}}}")
    print(f"Output shape: {{{{output.shape}}}}")
    
    # Número de parámetros
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {{{{total_params:,}}}}")
```

## Referencias
- Paper: {paper_name}
- Conceptos clave implementados: [listar]
```

## FORMATO DE SALIDA (JSON):
{{{{
    "query": "pregunta específica sobre implementación",
    "context": "fragmentos relevantes del paper {paper_name} que serían recuperados por RAG",
    "response": "la respuesta completa en el formato de arriba",
    "metadata": {{{{
        "paper": "{paper_name}",
        "type": "code_implementation",
        "api": "claude",
        "architecture": "{architecture_type}",
        "difficulty": "intermediate"
    }}}}
}}}}

CRÍTICO: 
- El código DEBE ser funcional y completo
- DEBE incluir docstrings
- DEBE seguir PEP 8
- DEBE mencionar el paper original
- Responde SOLO con JSON válido, sin markdown ni texto adicional"""

CLAUDE_COMPARISON_PROMPT = """Genera UN ejemplo de pregunta-respuesta para fine-tuning de un modelo de Deep Learning. Evita ser redundante y usa la mínima cantidad de texto necesaria.

## CONTEXTO DEL PAPER:
Paper: {paper_name}
Arquitectura: {architecture_type}
Arquitectura a comparar: {comparison_architecture}

## TIPO DE PREGUNTA: Comparación técnica

## REQUISITOS ESTRICTOS:

### 1. QUERY: 
Solicita comparación técnica entre {paper_name} y {comparison_architecture}
Ejemplo: "Compara {paper_name} vs {comparison_architecture} para [tarea]"

### 2. CONTEXT:
Fragmentos de AMBOS papers que permitan la comparación

### 3. RESPONSE:
Formato estructurado con análisis técnico profundo:

```
# Comparación: {paper_name} vs {comparison_architecture}

## 1. Diferencias Arquitecturales

### {paper_name}
- Estructura: [descripción detallada]
- Componentes clave: [listar con detalles]
- Innovación principal: [explicar]

### {comparison_architecture}
- Estructura: [descripción detallada]
- Componentes clave: [listar con detalles]
- Innovación principal: [explicar]

### Tabla Comparativa
| Aspecto | {paper_name} | {comparison_architecture} |
|---------|--------------|---------------------------|
| Capas | ... | ... |
| Parámetros | ... | ... |
| Complejidad | ... | ... |

## 2. Casos de Uso

**{paper_name} es mejor para:**
- Caso 1: [explicar por qué]
- Caso 2: [explicar por qué]

**{comparison_architecture} es mejor para:**
- Caso 1: [explicar por qué]
- Caso 2: [explicar por qué]

## 3. Ventajas y Desventajas

**{paper_name}:**
✅ Ventajas:
- [ventaja 1 con justificación técnica]
- [ventaja 2 con justificación técnica]

❌ Desventajas:
- [desventaja 1 con justificación técnica]
- [desventaja 2 con justificación técnica]

**{comparison_architecture}:**
✅ Ventajas: [similar]
❌ Desventajas: [similar]

## 4. Performance Comparativa

[Si está en los papers, incluir métricas como accuracy, FLOPs, latencia]

## Referencias
- {paper_name}: [citar paper completo]
- {comparison_architecture}: [citar paper completo]
```

## FORMATO DE SALIDA (JSON):
{{{{
    "query": "pregunta de comparación técnica",
    "context": "fragmentos de ambos papers",
    "response": "análisis comparativo completo",
    "metadata": {{{{
        "paper": "{paper_name}",
        "type": "technical_comparison",
        "api": "claude",
        "compared_with": "{comparison_architecture}",
        "difficulty": "advanced"
    }}}}
}}}}

Responde SOLO con JSON válido."""

# =============================================================================
# PROMPTS PARA GEMINI API (Explicaciones + Aplicaciones)
# =============================================================================

GEMINI_EXPLANATION_PROMPT = """Genera UN ejemplo de pregunta-respuesta educativa sobre Deep Learning. Evita ser redundante y usa la mínima cantidad de texto necesaria.

## INFORMACIÓN DEL PAPER:
Paper: {paper_name}
Tipo: {architecture_type}
Año: {year}
Autores: {authors}

## TIPO: Explicación Conceptual Detallada

## ESTRUCTURA REQUERIDA:

### QUERY:
Pregunta que solicita explicación de conceptos fundamentales
Ejemplo: "Explica [concepto] en {paper_name}", "¿Cómo funciona [mecanismo]?"

### CONTEXT:
2-3 párrafos del paper que explican el concepto

### RESPONSE:
```
# Explicación: [concepto] en {paper_name}

## Introducción
[Contexto del problema que resuelve, 1 párrafo]

## Concepto Fundamental
[Explicación clara y detallada del concepto principal, 2-3 párrafos]

## ¿Cómo Funciona?

### Paso 1: [Nombre del paso]
[Explicación detallada]

### Paso 2: [Nombre del paso]
[Explicación detallada]

### Paso 3: [Nombre del paso]
[Explicación detallada]

## Intuición Matemática
[Ecuaciones clave con explicación, si aplica]

## Ejemplo Conceptual
[Analogía o ejemplo práctico para entender mejor]

## Impacto e Importancia
[Por qué es importante este concepto en DL]

## Aplicaciones
- Aplicación 1: [donde se usa]
- Aplicación 2: [donde se usa]

## Referencias
Paper: {paper_name} ({authors}, {year})
```

## FORMATO JSON:
{{{{
    "query": "pregunta conceptual",
    "context": "fragmentos explicativos del paper",
    "response": "explicación estructurada y educativa",
    "metadata": {{{{
        "paper": "{paper_name}",
        "type": "conceptual_explanation",
        "api": "gemini",
        "difficulty": "intermediate"
    }}}}
}}}}

IMPORTANTE: La explicación debe ser clara, educativa y accesible para estudiantes de maestría.
Responde SOLO con JSON válido."""

GEMINI_APPLICATION_PROMPT = """Genera UN ejemplo sobre aplicaciones prácticas de Deep Learning. Evita ser redundante y usa la mínima cantidad de texto necesaria.

## PAPER:
Nombre: {paper_name}
Arquitectura: {architecture_type}
Dominio: {domain}

## TIPO: Casos de Uso Prácticos

## ESTRUCTURA:

### QUERY:
Pregunta sobre cuándo/cómo usar la arquitectura
Ejemplo: "¿Cuándo usar {paper_name}?", "Aplicaciones reales de {paper_name}"

### CONTEXT:
Fragmentos del paper sobre aplicaciones, resultados, experimentos

### RESPONSE:
```
# Aplicaciones Prácticas de {paper_name}

## Casos de Uso Principales

### 1. {{Aplicación 1}}
**Descripción:** [Qué problema resuelve]
**Por qué {paper_name}:** [Ventajas específicas]
**Ejemplo real:** [Caso de uso concreto]
**Datasets:** [Datasets típicos]

### 2. {{Aplicación 2}}
[Similar]

### 3. {{Aplicación 3}}
[Similar]

## Consideraciones de Implementación

### Hardware Requerido
- GPU: [Especificaciones recomendadas]
- RAM: [Cantidad necesaria]
- Tiempo de entrenamiento: [Estimación]

### Datos de Entrenamiento
- Tamaño mínimo del dataset: [cantidad]
- Preprocesamiento necesario: [pasos]
- Data augmentation: [técnicas recomendadas]

## Comparación con Alternativas

**Usar {paper_name} cuando:**
- [Condición 1]
- [Condición 2]

**Usar otra arquitectura cuando:**
- [Condición alternativa]

## Ejemplo de Pipeline Completo

```python
# Pipeline típico usando {paper_name}

# 1. Preparación de datos
# ...

# 2. Definición del modelo
# ...

# 3. Entrenamiento
# ...

# 4. Evaluación
# ...

# 5. Deploy
# ...
```

## Industrias que lo Usan
- Industria 1: [uso específico]
- Industria 2: [uso específico]

## Referencias y Recursos
- Paper: {paper_name}
- Implementaciones: [links a repos populares si aplica]
```

## FORMATO JSON:
{{{{
    "query": "pregunta sobre aplicaciones prácticas",
    "context": "fragmentos sobre experimentos y aplicaciones",
    "response": "guía práctica completa",
    "metadata": {{{{
        "paper": "{paper_name}",
        "type": "practical_application",
        "api": "gemini",
        "difficulty": "beginner"
    }}}}
}}}}

La respuesta debe ser práctica, accionable y orientada a implementación real.
Responde SOLO con JSON válido."""

# =============================================================================
# MAPEO DE PROMPTS
# =============================================================================

PROMPT_TEMPLATES = {
    'claude': {
        'code_implementation': CLAUDE_CODE_PROMPT,
        'technical_comparison': CLAUDE_COMPARISON_PROMPT,
        'conceptual_explanation': GEMINI_EXPLANATION_PROMPT,
        'practical_application': GEMINI_APPLICATION_PROMPT,
    },
    'gemini': {
        
    }
}

# Información adicional de papers para los prompts
PAPER_INFO = {
    'ResNet': {
        'architecture_type': 'CNN',
        'year': 2015,
        'authors': 'He et al.',
        'key_concepts': 'residual connections, skip connections, deep networks',
        'domain': 'Computer Vision'
    },
    'UNet': {
        'architecture_type': 'Encoder-Decoder CNN',
        'year': 2015,
        'authors': 'Ronneberger et al.',
        'key_concepts': 'encoder-decoder, skip connections, segmentation',
        'domain': 'Medical Imaging'
    },
    'Attention': {
        'architecture_type': 'Attention Mechanism',
        'year': 2017,
        'authors': 'Vaswani et al.',
        'key_concepts': 'self-attention, multi-head attention, transformers',
        'domain': 'NLP'
    },
    'GAN': {
        'architecture_type': 'Generative Model',
        'year': 2014,
        'authors': 'Goodfellow et al.',
        'key_concepts': 'generator, discriminator, adversarial training',
        'domain': 'Generative AI'
    },
    'VAE': {
        'architecture_type': 'Generative Model',
        'year': 2013,
        'authors': 'Kingma & Welling',
        'key_concepts': 'encoder, decoder, latent space, reparameterization',
        'domain': 'Generative AI'
    },
    'BERT': {
        'architecture_type': 'Transformer',
        'year': 2018,
        'authors': 'Devlin et al.',
        'key_concepts': 'bidirectional, masked language model, pretraining',
        'domain': 'NLP'
    },
    'YOLO': {
        'architecture_type': 'Object Detection CNN',
        'year': 2015,
        'authors': 'Redmon et al.',
        'key_concepts': 'single-stage detection, real-time, grid-based',
        'domain': 'Computer Vision'
    },
    'AlexNet': {
        'architecture_type': 'CNN',
        'year': 2012,
        'authors': 'Krizhevsky et al.',
        'key_concepts': 'ReLU, dropout, GPU training',
        'domain': 'Computer Vision'
    },
    'VGG': {
        'architecture_type': 'CNN',
        'year': 2014,
        'authors': 'Simonyan & Zisserman',
        'key_concepts': 'small filters, deep networks, simplicity',
        'domain': 'Computer Vision'
    },
    'GoogLeNet': {
        'architecture_type': 'CNN',
        'year': 2014,
        'authors': 'Szegedy et al.',
        'key_concepts': 'inception modules, 1x1 convolutions, efficiency',
        'domain': 'Computer Vision'
    },
    'ViT': {
        'architecture_type': 'Transformer',
        'year': 2020,
        'authors': 'Dosovitskiy et al.',
        'key_concepts': 'vision transformer, patch embeddings, attention',
        'domain': 'Computer Vision'
    },
    'LSTM': {
        'architecture_type': 'RNN',
        'year': 1997,
        'authors': 'Hochreiter & Schmidhuber',
        'key_concepts': 'long-term dependencies, gates, memory cells',
        'domain': 'Sequential Data'
    },
    'StyleGAN': {
        'architecture_type': 'Generative Model',
        'year': 2018,
        'authors': 'Karras et al.',
        'key_concepts': 'style-based generation, progressive growing, latent manipulation',
        'domain': 'Generative AI'
    },
    'DDPM': {
        'architecture_type': 'Diffusion Model',
        'year': 2020,
        'authors': 'Ho et al.',
        'key_concepts': 'denoising, diffusion process, score matching',
        'domain': 'Generative AI'
    },
    'LLaMA': {
        'architecture_type': 'Large Language Model',
        'year': 2023,
        'authors': 'Touvron et al.',
        'key_concepts': 'transformer decoder, efficient training, open weights',
        'domain': 'NLP'
    },
    'RAG': {
        'architecture_type': 'Retrieval-Augmented Generation',
        'year': 2020,
        'authors': 'Lewis et al.',
        'key_concepts': 'retrieval, generation, knowledge integration',
        'domain': 'NLP'
    },
}

def get_prompt(api, question_type, paper_name, **kwargs):
    """
    Obtiene el prompt apropiado y lo formatea con la información del paper
    
    Args:
        api: 'claude' o 'gemini'
        question_type: tipo de pregunta
        paper_name: nombre del paper
        **kwargs: argumentos adicionales
        
    Returns:
        str: prompt formateado
    """
    template = PROMPT_TEMPLATES[api][question_type]
    paper_info = PAPER_INFO.get(paper_name, {})
    
    # Merge paper info con kwargs
    format_dict = {**paper_info, 'paper_name': paper_name, **kwargs}
    
    return template.format(**format_dict)

if __name__ == "__main__":
    # Test
    prompt = get_prompt('claude', 'code_implementation', 'ResNet')
    print("✅ Prompt generado correctamente")
    print(f"Longitud: {len(prompt)} caracteres")
    print(f"\n📋 Primeros 200 caracteres:")
    print(prompt[:200])