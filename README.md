# 🤖 DeepLearnAssist

Sistema RAG (Retrieval-Augmented Generation) con comparativa de modelos para análisis de arquitecturas de Deep Learning.

**Proyecto Final** - Redes Neuronales y Aprendizaje Profundo  
**Universidad:** UNI FIIS | **Profesor:** Aldo Camargo | **Fecha:** Noviembre 2025

---

## 🎯 Descripción del Proyecto

DeepLearnAssist es un sistema de preguntas y respuestas sobre Deep Learning que implementa:

- **Sistema RAG** para búsqueda en papers científicos (FAISS vectorstore)
- **Modelos LoRA fine-tuned** (GPT-2 y GPT-2 Medium) entrenados con 308 ejemplos
- **Claude API** (Sonnet 4) para comparación con modelos comerciales
- **Interfaz Gradio** unificada con selector de modelos
- **Framework de evaluación** con métricas automáticas

### 🔬 Contribución Académica

Este proyecto demuestra:
1. Implementación de LoRA (Low-Rank Adaptation) para fine-tuning eficiente
2. Sistema RAG funcional con 16 papers de Deep Learning indexados
3. Comparativa empírica entre modelos locales pequeños vs APIs comerciales
4. Evidencia de que datasets pequeños (<500 ejemplos) son insuficientes para tareas complejas

---

## 📊 Estado Actual del Sistema

### ✅ Componentes Funcionales

| Componente | Estado | Detalles |
|------------|--------|----------|
| **RAG Pipeline** | ✅ Funcional | FAISS con 312 chunks, 16 papers |
| **Claude API** | ✅ Producción | Genera respuestas de alta calidad |
| **LoRA Training** | ✅ Completado | GPT-2 (12.9 perplexity), GPT-2 Medium (7.0 perplexity) |
| **Interfaz Gradio** | ✅ Operativa | Selector de 5 modelos disponibles |
| **Evaluación** | ✅ Implementada | 20 queries de testing |

### ⚠️ Limitaciones Conocidas

**Modelos Locales (GPT-2/GPT-2 Medium LoRA):**
- **Dataset limitado:** 308 ejemplos (insuficiente para aprendizaje robusto)
- **Calidad de respuestas:** Genera texto incoherente o fragmentado
- **Perplexity alto:** 7.0-13.0 (óptimo sería <5.0)
- **Uso recomendado:** Solo para demostración académica

**Claude API:**
- ✅ Genera respuestas coherentes y técnicamente correctas
- ✅ Incluye código PyTorch funcional
- ✅ Cita fuentes apropiadamente

---

## 🧪 Modelos Disponibles

### 1. 🔥 GPT-2 LoRA (124M parámetros)
- **Training:** LoRA (r=8, alpha=32)
- **Dataset:** 308 ejemplos
- **Perplexity:** 12.93
- **Status:** ⚠️ Experimental

### 2. 🔥 GPT-2 Medium LoRA (355M parámetros)
- **Training:** LoRA (r=8, alpha=32)
- **Dataset:** 308 ejemplos
- **Perplexity:** 7.0
- **Status:** ⚠️ Experimental (mejor que GPT-2 base)

### 3. 🤖 GPT-2 Fine-tuned (Legacy)
- **Training:** Full fine-tuning, 25 épocas
- **Status:** ⚠️ Baseline de comparación

### 4. 🤖 GPT-2 Fine-tuned V0 (Legacy)
- **Training:** Full fine-tuning, 3 épocas
- **Status:** ⚠️ Baseline de comparación

### 5. 🌟 Claude API (Sonnet 4)
- **Tipo:** Modelo comercial (API)
- **Status:** ✅ Producción - Recomendado para uso real

---

## 📋 Requisitos

### Hardware
- Windows 11 con WSL2 o Ubuntu nativo
- 8GB RAM mínimo (16GB recomendado)
- GPU NVIDIA con 8GB VRAM (opcional, para training)
- 5GB espacio en disco

### Software
- Python 3.10+
- CUDA 12.x (si usas GPU)
- API Key de Anthropic (Claude)

---

## 🚀 Instalación

### 1. Clonar Repositorio
```bash
git clone <tu-repo>
cd deeplearnassist
```

### 2. Crear Entorno Virtual
```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

### 3. Instalar Dependencias
```bash
pip install -r requirements.txt
```

**Contenido de `requirements.txt`:**
```
anthropic>=0.7.0
python-dotenv>=1.0.0
sentence-transformers>=2.2.0
faiss-cpu>=1.7.4
PyPDF2>=3.0.0
gradio>=5.0.0
torch>=2.0.0
transformers>=4.35.0
peft>=0.7.1
datasets>=2.14.0
accelerate>=0.24.0
numpy>=1.24.0
tqdm>=4.65.0
```

### 4. Configurar API Key
```bash
echo "ANTHROPIC_API_KEY=tu_api_key_aqui" > .env
```

### 5. Setup Inicial
```bash
# Procesar PDFs y construir vectorstore
python run.py setup
```

---

## ▶️ Uso

### Lanzar Aplicación
```bash
# Activar entorno
source venv/bin/activate

# Lanzar interfaz Gradio
python run.py app
```

Abre tu navegador en: **http://localhost:7860**

### Comandos Disponibles
```bash
python run.py setup      # Procesar PDFs y construir vectorstore
python run.py update     # Actualizar vectorstore con nuevos papers
python run.py test       # Testing interactivo de modelos
python run.py app        # Lanzar interfaz Gradio
python run.py full       # Setup + lanzar app
python run.py help       # Mostrar ayuda
```

---

## 🧪 Testing y Evaluación

### Testing Interactivo
```bash
python run.py test
```

Permite:
- Seleccionar modelo a probar
- Ejecutar queries predefinidas
- Modo interactivo con queries personalizadas

### Evaluación Automática
```bash
python evaluate.py
```

Genera:
- Métricas de accuracy, tiempo y costo
- Resultados por categoría de query
- Archivo JSON con resultados detallados

---

## 📁 Estructura del Proyecto
```
deeplearnassist/
├── data/
│   ├── papers/              # 16 PDFs de papers DL
│   ├── processed/           # Textos extraídos (.txt)
│   ├── training/            # Datasets de entrenamiento
│   │   ├── raw/             # claude_examples.json (308 ejemplos)
│   │   └── processed/       # dataset_train.json, dataset_val.json
│   └── vectorstore/         # FAISS index (312 chunks)
├── models/                  # Modelos entrenados
│   ├── gpt2-lora/
│   │   └── final/           # Modelo LoRA GPT-2
│   ├── gpt2medium-lora/
│   │   └── final/           # Modelo LoRA GPT-2 Medium
│   ├── gpt2-finetuned/      # Modelo legacy
│   └── gpt2-finetunedV0/    # Modelo legacy
├── src/
│   ├── data/                # Procesamiento de PDFs
│   ├── rag/                 # Sistema RAG (FAISS)
│   ├── llm/                 # Pipelines y modelos
│   │   ├── local_model.py   # Cargador unificado (LoRA + Fine-tuned)
│   │   └── rag_pipeline.py  # Pipeline RAG completo
│   └── ui/                  # Interfaz Gradio
├── scripts/
│   ├── train_lora.py        # Script de entrenamiento LoRA
│   └── ...
├── .env                     # API keys
├── run.py                   # Script principal
└── README.md
```

---

## 🔬 Metodología

### Dataset de Entrenamiento

**Fuente:** Generado semi-automáticamente con Claude API  
**Tamaño:** 308 ejemplos  
**Formato:**
```json
{
  "query": "Pregunta técnica sobre DL",
  "context": "Fragmento del paper relevante",
  "response": "Respuesta + código PyTorch",
  "metadata": {
    "paper": "ResNet",
    "type": "code_implementation",
    "difficulty": "intermediate"
  }
}
```

**Distribución:**
- Implementaciones de código: 35%
- Comparaciones técnicas: 25%
- Explicaciones conceptuales: 25%
- Aplicaciones prácticas: 15%

### Entrenamiento LoRA

**Configuración:**
```python
LoraConfig(
    r=8,                    # Rank de matrices LoRA
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["c_attn", "c_proj"]
)

TrainingArguments(
    num_train_epochs=20,    # Con early stopping
    per_device_train_batch_size=4 (GPT-2) / 2 (Medium),
    learning_rate=3e-4,
    fp16=True,
    early_stopping_patience=3
)
```

**Hardware:** RTX 4050 8GB  
**Tiempo:** ~30 min (GPT-2), ~60 min (GPT-2 Medium)

### Sistema RAG

**Vectorstore:**
- Modelo de embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Dimensión: 384
- Índice: FAISS (L2 distance)
- Chunks: 312 (tamaño ~500 caracteres, overlap 50)

**Pipeline:**
1. Query del usuario
2. Retrieval de top-3 chunks más relevantes
3. Construcción de prompt con contexto
4. Generación con modelo seleccionado
5. Post-procesamiento y presentación

---

## 📈 Resultados

### Métricas de Entrenamiento

| Modelo | Parámetros Entrenables | Perplexity | Tiempo Training |
|--------|----------------------|------------|-----------------|
| GPT-2 LoRA | 294K (0.24%) | 12.93 | 30 min |
| GPT-2 Medium LoRA | 589K (0.17%) | 7.00 | 60 min |

### Comparativa de Performance

| Métrica | GPT-2 LoRA | GPT-2 Medium LoRA | Claude API |
|---------|------------|-------------------|------------|
| Coherencia | ⚠️ Baja | ⚠️ Media-Baja | ✅ Alta |
| Código funcional | ❌ No | ❌ No | ✅ Sí |
| Tiempo respuesta | 2-3s | 3-4s | 3-5s |
| Costo por query | $0 | $0 | ~$0.05 |

### Conclusiones

1. **LoRA es eficiente:** Entrena solo 0.2% de parámetros en 30-60 min
2. **Dataset insuficiente:** 308 ejemplos no bastan para tareas complejas
3. **Scaling matters:** GPT-2 Medium (7.0 perplexity) >> GPT-2 (12.9)
4. **Producción requiere escala:** APIs comerciales superan modelos pequeños significativamente

---

## 🎓 Para el Paper

### Estructura Sugerida (IEEE)

1. **Abstract:** Sistema RAG + comparativa modelos locales vs API
2. **Introduction:** Problema de aprendizaje de DL, solución RAG
3. **Related Work:** RAG systems, LoRA, LLMs para educación
4. **Methodology:**
   - Arquitectura del sistema
   - Dataset de entrenamiento
   - Configuración LoRA
   - Métricas de evaluación
5. **Experiments:** Setup, 20 queries de test, resultados
6. **Results & Discussion:**
   - Comparativa de modelos
   - Análisis de limitaciones
   - Trade-offs costo/calidad
7. **Conclusion:** LoRA viable pero requiere más datos
8. **References:** Papers de arquitecturas + LoRA paper

### Métricas a Reportar
```bash
# Generar métricas
python evaluate.py > results.txt

# Info del sistema
python -c "from src.llm.rag_pipeline import RAGPipeline; p=RAGPipeline(); print(p.get_pipeline_info())"
```

---

## 💡 Mejoras Futuras

### Técnicas
- [ ] Aumentar dataset a 1000+ ejemplos
- [ ] Implementar hybrid retrieval (BM25 + FAISS)
- [ ] Re-ranking con cross-encoders
- [ ] Fine-tuning de embedding model
- [ ] Quantization (4-bit) para modelos más grandes

### Funcionalidades
- [ ] Multi-turn conversations con memoria
- [ ] Exportar respuestas a PDF/Markdown
- [ ] Cache de respuestas frecuentes
- [ ] Modo batch para evaluación masiva
- [ ] Integración con Gemini/GPT-4 para comparativa

---

## 🐛 Troubleshooting

### Modelos locales no generan bien

**Esperado:** Los modelos locales tienen limitaciones por dataset pequeño.  
**Solución:** Usar Claude API para respuestas de producción.

### Error: "Vectorstore no encontrado"
```bash
python run.py setup
```

### Error: "CUDA out of memory"

Reducir batch size en `scripts/train_lora.py`:
```python
BATCH_SIZE = 2  # o 1
```

### Papers no se indexan

Verificar que sean PDFs válidos:
```bash
ls -lh data/papers/
python -c "import PyPDF2; PyPDF2.PdfReader('data/papers/ResNet.pdf')"
```

---

## 📞 Contacto y Presentación

**Estudiantes:** Candia, Callao, Gonzalles, Trejo y Vega.  
**Email:** grupo1amia201a@gmail.com  
**Curso:** MIA-203 Redes Neuronales y Aprendizaje Profundo  
**Universidad:** UNI - Facultad de Ingeniería Industrial y de Sistemas  
**Fecha Presentación:** 08/11/2025

---

## 📚 Referencias Principales

1. **LoRA:** Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
2. **RAG:** Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020)
3. **Papers Indexados:** AlexNet, ResNet, UNet, YOLO, Attention, BERT, ViT, LLaMA, GAN, VAE, DDPM, etc.

---

## ✅ Checklist Entrega

- [x] Sistema RAG funcional
- [x] 2 modelos LoRA entrenados
- [x] Claude API integrado
- [x] Interfaz Gradio operativa
- [x] Framework de evaluación
- [x] Código documentado
- [ ] Paper IEEE redactado
- [ ] Presentación preparada (slides)
- [ ] Video demo (2-3 min)

---

## 📄 Licencia

Proyecto Académico - UNI FIIS 2025  
Código disponible para fines educativos.

---

**Nota:** Este proyecto demuestra la implementación práctica de técnicas modernas de NLP (RAG + LoRA) y documenta honestamente las limitaciones de modelos pequeños con datos limitados, contribuyendo al entendimiento de requisitos de escala en sistemas de IA educativos.