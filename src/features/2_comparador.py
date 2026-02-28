# src/features/dia4_2_comparador.py
"""
OBJETIVO: Comparar dos arquitecturas de Deep Learning
¿QUÉ HACE?: 
  1. Recibe dos arquitecturas (ej: "ResNet vs VGG")
  2. Busca info de ambas en papers
  3. Claude genera comparación técnica
  4. Muestra diferencias clave + cuándo usar cada una
¿POR QUÉ?: Ayudar a elegir arquitectura correcta para un problema
"""

import sys
from pathlib import Path

# Importar RAG
sys.path.append(str(Path(__file__).parent.parent / 'llm'))
from rag_llm_pipeline import DeepLearnRAG


class ArchitectureComparator:
    """
    Compara arquitecturas de redes neuronales
    """
    
    def __init__(self):
        self.rag = DeepLearnRAG()
    
    
    def get_comparison_prompt(self, arch1_chunks, arch2_chunks, arch1_name, arch2_name):
        """
        Crea prompt especializado para comparación
        
        Args:
            arch1_chunks: Fragmentos del paper de arquitectura 1
            arch2_chunks: Fragmentos del paper de arquitectura 2
            arch1_name: Nombre de arquitectura 1
            arch2_name: Nombre de arquitectura 2
        
        Returns:
            Prompt completo para Claude
        """
        
        # Formatear contexto de arquitectura 1
        context1 = "\n".join([
            f"{chunk['text'][:400]}..." 
            for chunk in arch1_chunks[:3]
        ])
        
        # Formatear contexto de arquitectura 2
        context2 = "\n".join([
            f"{chunk['text'][:400]}..." 
            for chunk in arch2_chunks[:3]
        ])
        
        prompt = f"""Compara las siguientes dos arquitecturas de Deep Learning basándote en los fragmentos de sus papers originales.

ARQUITECTURA 1: {arch1_name}
{context1}

ARQUITECTURA 2: {arch2_name}
{context2}

Proporciona una comparación técnica con el siguiente formato:

## DIFERENCIAS CLAVE

1. **Arquitectura**
   - {arch1_name}: [descripción breve]
   - {arch2_name}: [descripción breve]

2. **Innovación Principal**
   - {arch1_name}: [qué introduce]
   - {arch2_name}: [qué introduce]

3. **Complejidad**
   - {arch1_name}: [parámetros, profundidad]
   - {arch2_name}: [parámetros, profundidad]

## CUÁNDO USAR CADA UNA

- **Usa {arch1_name} cuando**: [casos de uso]
- **Usa {arch2_name} cuando**: [casos de uso]

## VENTAJAS Y DESVENTAJAS

**{arch1_name}:**
- ✅ Ventajas: [lista]
- ❌ Desventajas: [lista]

**{arch2_name}:**
- ✅ Ventajas: [lista]
- ❌ Desventajas: [lista]

Sé conciso y técnicamente preciso.
"""
        
        return prompt
    
    
    def compare(self, arch1_name, arch2_name):
        """
        Compara dos arquitecturas
        
        Args:
            arch1_name: Nombre de primera arquitectura (ej: "ResNet")
            arch2_name: Nombre de segunda arquitectura (ej: "VGG")
        
        Returns:
            Dict con comparación completa
        """
        print("=" * 70)
        print(f"⚖️  COMPARANDO: {arch1_name} vs {arch2_name}")
        print("=" * 70)
        print()
        
        # Buscar info de arquitectura 1
        print(f"🔍 Buscando información de {arch1_name}...")
        arch1_chunks = self.rag.retrieve(arch1_name, top_k=3)
        print(f"✅ Encontrados {len(arch1_chunks)} fragmentos")
        for chunk in arch1_chunks:
            print(f"   - {chunk['paper']}")
        print()
        
        # Buscar info de arquitectura 2
        print(f"🔍 Buscando información de {arch2_name}...")
        arch2_chunks = self.rag.retrieve(arch2_name, top_k=3)
        print(f"✅ Encontrados {len(arch2_chunks)} fragmentos")
        for chunk in arch2_chunks:
            print(f"   - {chunk['paper']}")
        print()
        
        # Crear prompt de comparación
        prompt = self.get_comparison_prompt(
            arch1_chunks, arch2_chunks, 
            arch1_name, arch2_name
        )
        
        # Generar comparación con Claude
        print("🤖 Generando comparación con Claude...")
        comparison = self.rag.generate(
            f"Compara {arch1_name} vs {arch2_name}",
            arch1_chunks + arch2_chunks
        )
        print()
        
        return {
            'arch1': arch1_name,
            'arch2': arch2_name,
            'arch1_papers': [c['paper'] for c in arch1_chunks],
            'arch2_papers': [c['paper'] for c in arch2_chunks],
            'comparison': comparison
        }


def test_comparisons():
    """
    Testing con múltiples comparaciones
    """
    print("=" * 70)
    print("🧪 TEST DE COMPARADOR DE ARQUITECTURAS")
    print("=" * 70)
    print()
    
    # Inicializar comparador
    comparator = ArchitectureComparator()
    
    # Test cases
    comparisons = [
        ("ResNet", "VGG"),
        ("U-Net", "ResNet"),
        ("GAN", "VAE")
    ]
    
    results = []
    
    for arch1, arch2 in comparisons:
        print("\n" + "=" * 70)
        print(f"TEST: {arch1} vs {arch2}")
        print("=" * 70)
        print()
        
        result = comparator.compare(arch1, arch2)
        
        # Mostrar comparación
        print("=" * 70)
        print("📊 COMPARACIÓN")
        print("=" * 70)
        print(result['comparison'])
        print()
        
        results.append(result)
        
        print(f"💰 Costo: ~$0.04")
        print()
        
        # Pausa entre comparaciones
        if (arch1, arch2) != comparisons[-1]:
            print("⏸️  Esperando 2 segundos...")
            import time
            time.sleep(2)
    
    # Resumen
    print("\n" + "=" * 70)
    print("📊 RESUMEN")
    print("=" * 70)
    print(f"\n✅ Comparaciones realizadas: {len(results)}")
    print(f"💰 Costo total: ~${len(results) * 0.04:.2f}")
    print()
    
    print("🎯 CASOS DE USO:")
    print("   - Elegir arquitectura para proyecto")
    print("   - Entender trade-offs")
    print("   - Preparar presentaciones")
    print()


if __name__ == "__main__":
    test_comparisons()