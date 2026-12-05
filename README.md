# 🧠 DeepLearnAssist

## Sistema RAG para Análisis y Generación de Código de Arquitecturas de Deep Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Descripción

**DeepLearnAssist** es un sistema inteligente basado en RAG (Retrieval-Augmented Generation) que permite a estudiantes e investigadores de Deep Learning:

- ✅ Hacer preguntas sobre arquitecturas de redes neuronales
- ✅ Recibir explicaciones contextualizadas con referencias a papers
- ✅ Obtener código PyTorch funcional generado automáticamente
- ✅ Comparar múltiples arquitecturas del curso

### Ejemplo de uso:

```
Usuario: "Explica ResNet y dame código PyTorch"

Sistema:
→ RAG busca paper original de ResNet
→ Genera explicación de skip connections
→ Genera código PyTorch funcional
→ Cita paper He et al. 2015
```

---

## 🏗️ Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────┐
│                    USUARIO (Gradio UI)                   │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                   QUERY PROCESSOR                        │
│  • Parsing de preguntas                                  │
│  • Clasificación de intención                            │
└────────────────────┬────────────────────────────────────┘
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
┌──────────────┐         ┌──────────────┐
│  RETRIEVER   │         │  LLM ENGINE  │
│              │         │              │
│ • Embeddings │◄────────┤ • Claude API │
│ • FAISS      │         │ • o GPT-4    │
│ • Top-k docs │         │ • o Gemini   │
└──────┬───────┘         └──────┬───────┘
       │                        │
       │      ┌─────────────────┘
       │      │
       ▼      ▼
┌─────────────────────────────────────────────────────────┐
│              RESPONSE GENERATOR                          │
│  • Explicación + Código + Referencias                    │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  OUTPUT (Usuario)                        │
└─────────────────────────────────────────────────────────┘
```

---

## 🚀 Instalación Rápida

### Pre-requisitos
- Python 3.10+
- pip
- (Opcional) GPU con CUDA para modelos locales

### Paso 1: Clonar repositorio

```bash
git clone https://github.com/tu-usuario/deeplearnassist.git
cd deeplearnassist
```

### Paso 2: Crear entorno virtual

```bash
# Linux/Mac
python -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### Paso 3: Instalar dependencias

```bash
pip install -r requirements.txt
```

### Paso 4: Configurar API Key

```bash
# Copiar archivo de ejemplo
cp .env.example .env

# Editar con tu editor favorito
nano .env  # o vim, code, etc.
```

Agrega tu API key:
```env
ANTHROPIC_API_KEY=tu_api_key_aqui
```

### Paso 5: Ejecutar setup

```bash
# Abrir notebook de setup
jupyter notebook dia1_setup_deeplearnassist.ipynb

# O ejecutar script de descarga
python download_papers_manual.py
```

---

## 📁 Estructura del Proyecto

```
deeplearnassist/
│
├── data/
│   ├── papers/           # PDFs descargados
│   ├── processed/        # Texto extraído de PDFs
│   └── embeddings/       # Vectores FAISS
│
├── models/               # Modelos descargados
│
├── src/
│   ├── rag_pipeline.py   # Pipeline RAG principal
│   ├── retriever.py      # Búsqueda en vector DB
│   ├── generator.py      # Generación de respuestas
│   └── ui.py            # Interfaz Gradio
│
├── notebooks/
│   ├── dia1_setup_deeplearnassist.ipynb
│   ├── dia2_rag_pipeline.ipynb
│   ├── dia3_llm_integration.ipynb
│   └── ...
│
├── outputs/              # Código generado
├── logs/                # Logs del sistema
│
├── requirements.txt     # Dependencias
├── .env                 # API keys (NO SUBIR A GIT)
├── .gitignore
└── README.md           # Este archivo
```

---

## 📚 Roadmap - 7 Días

### ✅ Día 1: Setup + Data Collection (COMPLETADO)
- [x] Instalación de dependencias
- [x] Configuración de API
- [x] Descarga de 100+ papers
- [x] Extracción de texto

### 🔄 Día 2: RAG Pipeline (EN PROGRESO)
- [ ] Chunking semántico
- [ ] Generación de embeddings
- [ ] Indexación en FAISS
- [ ] Testing de retrieval

### ⏳ Día 3: LLM Integration
- [ ] Configuración de LLM
- [ ] LangChain chain completo
- [ ] Prompt engineering
- [ ] Testing end-to-end

### ⏳ Día 4: Code Generation
- [ ] Mejora de prompts para código
- [ ] Validación de sintaxis
- [ ] Testing de arquitecturas

### ⏳ Día 5: Gradio UI + Features
- [ ] Interfaz Gradio
- [ ] Comparación de arquitecturas
- [ ] Export de código

### ⏳ Día 6: Evaluación
- [ ] Experimento 1: Retrieval accuracy
- [ ] Experimento 2: Code validity
- [ ] Experimento 3: User study

### ⏳ Día 7: Paper + Presentación
- [ ] Paper IEEE (5-6 páginas)
- [ ] Slides presentación
- [ ] Demo en vivo

---

## 🎯 Arquitecturas Soportadas

Basadas en el syllabus del curso:

### CNNs (Semanas 4-8)
- ✅ LeNet-5
- ✅ AlexNet
- ✅ VGG
- ✅ GoogLeNet/Inception
- ✅ **ResNet** (enfoque principal)
- ✅ U-Net
- ✅ YOLO

### Redes Generativas (Semanas 9-11)
- ✅ GANs (Original, DCGAN, StyleGAN)
- ✅ VAE
- ✅ Diffusion Models

### Secuenciales (Semana 12)
- ✅ RNN
- ✅ LSTM
- ✅ GRU

### Transformers (Semana 13)
- ✅ Transformer Original
- ✅ BERT
- ✅ GPT
- ✅ ViT
- ✅ LLaMA

---

## 💻 Uso del Sistema

### Método 1: Jupyter Notebook

```python
from src.rag_pipeline import DeepLearnAssist

# Inicializar sistema
assistant = DeepLearnAssist()

# Hacer pregunta
response = assistant.ask("Explica ResNet y dame código PyTorch")

print(response['explanation'])
print(response['code'])
print(response['references'])
```

### Método 2: Interfaz Gradio (UI)

```bash
# Ejecutar interfaz web
python src/ui.py

# Abrir en navegador
# http://localhost:7860
```

### Método 3: API REST (Opcional, Día 5)

```python
import requests

response = requests.post(
    'http://localhost:8000/ask',
    json={'query': 'Explica ResNet'}
)
```

---

## 🔧 Configuración Avanzada

### Opción 1: Usar Claude API (Recomendado)

```python
# .env
ANTHROPIC_API_KEY=tu_key_aqui

# Código
from langchain.llms import Anthropic
llm = Anthropic(model="claude-3-sonnet")
```

**Costo:** ~$5 para proyecto completo

### Opción 2: Usar OpenAI GPT-4

```python
# .env
OPENAI_API_KEY=tu_key_aqui

# Código
from langchain.llms import OpenAI
llm = OpenAI(model="gpt-4")
```

**Costo:** ~$10-20 para proyecto completo

### Opción 3: LLaMA Local (GRATIS)

```python
from langchain.llms import LlamaCpp

llm = LlamaCpp(
    model_path="models/llama-2-7b.gguf",
    n_ctx=2048
)
```

**Requisito:** GPU con 16GB+ VRAM

---

## 📊 Métricas de Evaluación

### Retrieval Accuracy
```python
# Top-5 accuracy en 20 queries predefinidas
accuracy = correct_retrievals / total_queries
# Target: >80%
```

### Code Validity
```python
# Sintaxis correcta
import ast
ast.parse(generated_code)
# Target: >90%
```

### User Study
- 5-10 usuarios prueban el sistema
- Encuesta: utilidad, claridad, código funcional
- Target: Satisfacción >4/5

---

## 🐛 Troubleshooting

### Error: "API key not configured"
```bash
# Verificar que .env existe y tiene la key
cat .env

# Recargar entorno
source .env
```

### Error: "CUDA out of memory"
```python
# Usar embeddings más pequeños
model_name = "all-MiniLM-L6-v2"  # En vez de large

# O usar CPU
device = "cpu"
```

### Error: "Paper not found on ArXiv"
```bash
# Usar script de descarga manual
python download_papers_manual.py

# O descargar manualmente desde:
# - https://paperswithcode.com/
# - Google Scholar
```

---

## 📖 Recursos Adicionales

### Documentación del Proyecto
- [Guía de Analogías](guia_analogias_deeplearning.md) - Explicaciones simples de cada arquitectura
- [Notebooks del curso](notebooks/) - Implementaciones paso a paso

### Papers Esenciales
- [ResNet Paper](https://arxiv.org/abs/1512.03385)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [U-Net Paper](https://arxiv.org/abs/1505.04597)

### Recursos Externos
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [LangChain Docs](https://python.langchain.com/)
- [Papers With Code](https://paperswithcode.com/)

---

## 🤝 Contribuciones

Este es un proyecto académico para el curso de Redes Neuronales y Aprendizaje Profundo (UNI).

---

## 📄 Licencia

MIT License - ver archivo LICENSE

---

## 👤 Autor

**Proyecto Final - Maestría en Inteligencia Artificial**
- Universidad: Universidad Nacional de Ingeniería (UNI)
- Curso: MIA-203 - Redes Neuronales y Aprendizaje Profundo
- Profesor: Aldo Camargo Fernández-Baca

---

## 🙏 Agradecimientos

- Papers originales de los autores
- Comunidad de PyTorch y LangChain
- Anthropic por Claude API

---

## 📞 Contacto

¿Preguntas sobre el proyecto?
- Email: erickdelpieroai@gmail.com / erickdelpieroai@outlook.com
- GitHub Issues: [[link](https://github.com/Erickdelpiero/)]

---
## Versión con entrenamiento de modelos

La versión de desarrollo con fine-tuning de GPT-2 (FFT y LoRA), Mistral local, generación del dataset y la interfaz Gradio está en la rama [`version-entrenamiento-nov2025`](../../tree/version-entrenamiento-nov2025).
