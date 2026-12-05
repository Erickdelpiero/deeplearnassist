"""
Script para RE-PROCESAR dataset completo desde claude_examples.json
Limpia archivos obsoletos y genera train/val correctos
"""

import json
import random
from pathlib import Path
import shutil

# Configuración
TRAINING_DIR = Path('data/training')
RAW_DIR = TRAINING_DIR / 'raw'
PROCESSED_DIR = TRAINING_DIR / 'processed'
BACKUP_DIR = TRAINING_DIR / 'backup_safe'

# Archivos
MASTER_FILE = RAW_DIR / 'claude_examples.json'
TRAIN_FILE = PROCESSED_DIR / 'dataset_train.json'
VAL_FILE = PROCESSED_DIR / 'dataset_val.json'
STATS_FILE = PROCESSED_DIR / 'dataset_stats.json'

print("="*70)
print("🔄 RE-PROCESAMIENTO COMPLETO DEL DATASET")
print("="*70)

# ============================================================================
# PASO 1: BACKUP DEL ARCHIVO MAESTRO
# ============================================================================
print("\n📦 PASO 1: Backup del archivo maestro...")

BACKUP_DIR.mkdir(parents=True, exist_ok=True)
backup_file = BACKUP_DIR / 'claude_examples_SAFE_BACKUP.json'

shutil.copy2(MASTER_FILE, backup_file)
print(f"  ✅ Backup guardado: {backup_file}")

# ============================================================================
# PASO 2: CARGAR TODOS LOS EJEMPLOS
# ============================================================================
print("\n📂 PASO 2: Cargando ejemplos...")

with open(MASTER_FILE, 'r', encoding='utf-8') as f:
    all_examples = json.load(f)

print(f"  ✅ Cargados: {len(all_examples)} ejemplos")

# ============================================================================
# PASO 3: VALIDACIÓN SIMPLE (sin perder ejemplos)
# ============================================================================
print("\n🔍 PASO 3: Validación rápida...")

def validate_example_simple(ex):
    """Validación más permisiva - solo estructura básica"""
    try:
        # Verificar campos requeridos
        if not all(k in ex for k in ['query', 'context', 'response', 'metadata']):
            return False
        
        # Verificar que no estén vacíos
        if not ex['query'] or not ex['context'] or not ex['response']:
            return False
        
        # Verificar longitudes mínimas razonables
        if len(ex['query']) < 15:  # Más permisivo (antes 20)
            return False
        
        if len(ex['response']) < 100:  # Más permisivo (antes 150)
            return False
        
        # Verificar metadata básica
        if 'paper' not in ex['metadata'] or 'type' not in ex['metadata']:
            return False
        
        return True
    except:
        return False

valid_examples = [ex for ex in all_examples if validate_example_simple(ex)]
invalid_examples = [ex for ex in all_examples if not validate_example_simple(ex)]

print(f"  ✅ Válidos: {len(valid_examples)}")
print(f"  ❌ Inválidos: {len(invalid_examples)}")

if len(invalid_examples) > 0:
    print(f"\n  ⚠️  Se descartarán {len(invalid_examples)} ejemplos con problemas estructurales")

# ============================================================================
# PASO 4: ANÁLISIS DE DISTRIBUCIÓN
# ============================================================================
print("\n📊 PASO 4: Análisis de distribución...")

by_paper = {}
by_type = {}

for ex in valid_examples:
    paper = ex['metadata']['paper']
    qtype = ex['metadata']['type']
    
    by_paper[paper] = by_paper.get(paper, 0) + 1
    by_type[qtype] = by_type.get(qtype, 0) + 1

print(f"\n  📚 Por paper:")
for paper in sorted(by_paper.keys()):
    print(f"     {paper}: {by_paper[paper]}")

print(f"\n  📝 Por tipo:")
for qtype, count in by_type.items():
    print(f"     {qtype}: {count}")

# ============================================================================
# PASO 5: SPLIT ESTRATIFICADO TRAIN/VAL (80/20)
# ============================================================================
print("\n✂️  PASO 5: Dividiendo en train/val...")

random.seed(42)

# Agrupar por paper y tipo para split estratificado
grouped = {}
for ex in valid_examples:
    paper = ex['metadata']['paper']
    qtype = ex['metadata']['type']
    key = f"{paper}_{qtype}"
    
    if key not in grouped:
        grouped[key] = []
    grouped[key].append(ex)

train_data = []
val_data = []

# Split cada grupo 80/20
for group_examples in grouped.values():
    random.shuffle(group_examples)
    split_idx = int(len(group_examples) * 0.8)
    
    train_data.extend(group_examples[:split_idx])
    val_data.extend(group_examples[split_idx:])

# Shuffle final
random.shuffle(train_data)
random.shuffle(val_data)

print(f"  ✅ Train: {len(train_data)} ejemplos ({len(train_data)/len(valid_examples)*100:.1f}%)")
print(f"  ✅ Val: {len(val_data)} ejemplos ({len(val_data)/len(valid_examples)*100:.1f}%)")

# ============================================================================
# PASO 6: FORMATEAR PARA GPT-2
# ============================================================================
print("\n🔄 PASO 6: Formateando para GPT-2...")

def format_for_gpt2(examples):
    """Formato optimizado para fine-tuning de GPT-2"""
    formatted = []
    
    for ex in examples:
        # Formato simple y claro
        text = f"""### Query: {ex['query']}

### Context: {ex['context']}

### Response: {ex['response']}"""
        
        formatted.append({
            'text': text,
            'metadata': ex['metadata']
        })
    
    return formatted

train_formatted = format_for_gpt2(train_data)
val_formatted = format_for_gpt2(val_data)

print(f"  ✅ Train formateado: {len(train_formatted)} ejemplos")
print(f"  ✅ Val formateado: {len(val_formatted)} ejemplos")

# ============================================================================
# PASO 7: GUARDAR DATASETS
# ============================================================================
print("\n💾 PASO 7: Guardando datasets...")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Guardar train
with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
    json.dump(train_formatted, f, indent=2, ensure_ascii=False)
print(f"  ✅ Train guardado: {TRAIN_FILE}")

# Guardar val
with open(VAL_FILE, 'w', encoding='utf-8') as f:
    json.dump(val_formatted, f, indent=2, ensure_ascii=False)
print(f"  ✅ Val guardado: {VAL_FILE}")

# Guardar stats
stats = {
    'total_raw': len(all_examples),
    'valid': len(valid_examples),
    'invalid': len(invalid_examples),
    'train_size': len(train_data),
    'val_size': len(val_data),
    'validation_rate': len(valid_examples) / len(all_examples),
    'distribution': {
        'by_paper': by_paper,
        'by_type': by_type
    }
}

with open(STATS_FILE, 'w', encoding='utf-8') as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
print(f"  ✅ Stats guardado: {STATS_FILE}")

# ============================================================================
# PASO 8: LIMPIAR ARCHIVOS OBSOLETOS
# ============================================================================
print("\n🗑️  PASO 8: Limpiando archivos obsoletos...")

# Archivos a eliminar (obsoletos o duplicados)
to_delete = [
    RAW_DIR / 'gemini_examples.json',
    RAW_DIR / 'combined_raw.json',
    TRAINING_DIR / 'generation_report.json',
    TRAINING_DIR / 'test_queries.json'
]

for file in to_delete:
    if file.exists():
        file.unlink()
        print(f"  🗑️  Eliminado: {file.name}")

print("\n  ✅ Archivos obsoletos eliminados")

# ============================================================================
# RESUMEN FINAL
# ============================================================================
print("\n" + "="*70)
print("✅ RE-PROCESAMIENTO COMPLETADO")
print("="*70)

print(f"\n📊 RESUMEN:")
print(f"  Total raw: {len(all_examples)}")
print(f"  Válidos: {len(valid_examples)} ({len(valid_examples)/len(all_examples)*100:.1f}%)")
print(f"  Train: {len(train_data)}")
print(f"  Val: {len(val_data)}")

print(f"\n📁 ARCHIVOS FINALES:")
print(f"  🎯 MAESTRO: {MASTER_FILE}")
print(f"  📝 TRAIN: {TRAIN_FILE}")
print(f"  📝 VAL: {VAL_FILE}")
print(f"  📊 STATS: {STATS_FILE}")
print(f"  💾 BACKUP: {backup_file}")

print("\n" + "="*70)
print("🚀 DATASET LISTO PARA FINE-TUNING")
print("="*70)

print(f"\n✅ Estructura final:")
print(f"data/training/")
print(f"├── backup_safe/")
print(f"│   └── claude_examples_SAFE_BACKUP.json  ← BACKUP SEGURO")
print(f"├── raw/")
print(f"│   └── claude_examples.json              ← ARCHIVO MAESTRO")
print(f"└── processed/")
print(f"    ├── dataset_train.json                ← PARA ENTRENAR")
print(f"    ├── dataset_val.json                  ← PARA VALIDAR")
print(f"    └── dataset_stats.json                ← ESTADÍSTICAS")

print("\n🎯 SIGUIENTE PASO:")
print("   python3 scripts/2_train_model.py")