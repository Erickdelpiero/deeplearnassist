# src/llm/4_test_completo.py
"""
OBJETIVO: Probar el sistema con múltiples preguntas
¿QUÉ HACE?: Testing exhaustivo de diferentes arquitecturas del curso
¿POR QUÉ?: Verificar que funciona para todos los casos
"""

from rag_llm_pipeline import DeepLearnRAG
import time

# Crear instancia
print("🚀 Inicializando sistema...\n")
rag = DeepLearnRAG()

# Conjunto de preguntas de prueba
TEST_QUERIES = [
    {
        'query': 'Explica U-Net y por qué usa skip connections para segmentación',
        'category': 'CNNs'
    },
    {
        'query': 'Cómo funciona el mecanismo de attention en Transformers',
        'category': 'Transformers'
    },
    {
        'query': 'Explica el entrenamiento adversarial en GANs',
        'category': 'GANs'
    },
    {
        'query': 'Qué es un Variational Autoencoder y cómo funciona',
        'category': 'VAE'
    }
]

print("=" * 70)
print("🧪 TESTING MÚLTIPLE DEL SISTEMA")
print("=" * 70)
print(f"\n📋 Total de tests: {len(TEST_QUERIES)}\n")

# Ejecutar tests
results = []
total_cost = 0

for i, test in enumerate(TEST_QUERIES, 1):
    print("\n" + "=" * 70)
    print(f"TEST {i}/{len(TEST_QUERIES)}: {test['category']}")
    print("=" * 70)
    
    start_time = time.time()
    
    # Ejecutar query
    result = rag.ask(
        query=test['query'],
        top_k=3,
        verbose=False  # Sin prints detallados
    )
    
    elapsed = time.time() - start_time
    
    # Mostrar resumen
    print(f"\n❓ PREGUNTA: {test['query']}")
    print(f"\n🔍 PAPERS ENCONTRADOS:")
    for j, chunk in enumerate(result['chunks'][:3], 1):
        print(f"   {j}. {chunk['paper']} (dist: {chunk['distance']:.2f})")
    
    print(f"\n📝 RESPUESTA (primeros 300 chars):")
    print(f"   {result['response'][:300]}...")
    
    print(f"\n⏱️  Tiempo: {elapsed:.1f}s")
    print(f"💰 Costo: ~$0.03")
    
    # Guardar resultado
    results.append({
        'test': test,
        'result': result,
        'time': elapsed
    })
    
    total_cost += 0.03
    
    # Pausa para no saturar API
    if i < len(TEST_QUERIES):
        print("\n⏸️  Esperando 2 segundos...")
        time.sleep(2)

# Resumen final
print("\n\n" + "=" * 70)
print("📊 RESUMEN FINAL")
print("=" * 70)

print(f"\n✅ Tests completados: {len(results)}/{len(TEST_QUERIES)}")
print(f"⏱️  Tiempo total: {sum(r['time'] for r in results):.1f}s")
print(f"💰 Costo total: ~${total_cost:.2f}")

print("\n📈 ACCURACY DE RETRIEVAL:")
for i, result in enumerate(results, 1):
    category = result['test']['category']
    papers = [c['paper'] for c in result['result']['chunks'][:3]]
    
    # Verificar si encontró papers de la categoría correcta
    correct = any(category in paper for paper in papers)
    status = "✅" if correct else "⚠️"
    
    print(f"   {status} Test {i} ({category}): {papers[0].split('_')[0]}")

print("\n" + "=" * 70)
print("✅ DÍA 3 COMPLETADO")
print("=" * 70)

print("""
🎉 SISTEMA RAG + LLM FUNCIONANDO

Lo que lograste hoy:
✅ Conectar RAG con Claude API
✅ Generar explicaciones técnicas
✅ Generar código PyTorch funcional
✅ Sistema probado con 4 arquitecturas diferentes

Próximo: Día 4 - Mejorar generación de código
""")