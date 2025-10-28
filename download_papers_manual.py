"""
📥 Script de Descarga Manual de Papers
=====================================

Usa este script si ArXiv no encuentra algunos papers importantes.
Incluye URLs directas a papers clásicos de Deep Learning.

Autor: DeepLearnAssist Project
Día: 1 - Data Collection
"""

import requests
from pathlib import Path
import time

# URLs directas a papers importantes (respaldo)
MANUAL_PAPERS = {
    'CNNs': {
        'LeNet': 'http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf',
        'AlexNet': 'https://papers.nips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf',
        'ResNet': 'https://arxiv.org/pdf/1512.03385.pdf',
        'U-Net': 'https://arxiv.org/pdf/1505.04597.pdf',
        'YOLO': 'https://arxiv.org/pdf/1506.02640.pdf',
    },
    'Transformers': {
        'Attention_Is_All_You_Need': 'https://arxiv.org/pdf/1706.03762.pdf',
        'BERT': 'https://arxiv.org/pdf/1810.04805.pdf',
        'ViT': 'https://arxiv.org/pdf/2010.11929.pdf',
        'LLaMA': 'https://arxiv.org/pdf/2302.13971.pdf',
    },
    'GANs': {
        'Original_GAN': 'https://arxiv.org/pdf/1406.2661.pdf',
        'DCGAN': 'https://arxiv.org/pdf/1511.06434.pdf',
        'StyleGAN': 'https://arxiv.org/pdf/1812.04948.pdf',
    },
    'VAE': {
        'Original_VAE': 'https://arxiv.org/pdf/1312.6114.pdf',
    },
    'Diffusion': {
        'DDPM': 'https://arxiv.org/pdf/2006.11239.pdf',
        'Stable_Diffusion': 'https://arxiv.org/pdf/2112.10752.pdf',
    }
}

def download_paper(url, category, paper_name, output_dir='data/papers'):
    """
    Descarga un paper desde una URL directa
    
    Args:
        url: URL del PDF
        category: Categoría (CNN, GAN, etc.)
        paper_name: Nombre del paper
        output_dir: Directorio de salida
    
    Returns:
        bool: True si se descargó correctamente
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    filename = f"{category}_{paper_name}.pdf"
    filepath = output_path / filename
    
    # Si ya existe, skip
    if filepath.exists():
        print(f"⏭️  Ya existe: {filename}")
        return True
    
    try:
        print(f"📥 Descargando: {paper_name}...", end=" ")
        
        # Descargar con requests
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        # Guardar PDF
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"✅ Completado ({filepath.stat().st_size // 1024} KB)")
        return True
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        # Eliminar archivo parcial si existe
        if filepath.exists():
            filepath.unlink()
        return False

def download_all_manual_papers():
    """
    Descarga todos los papers de la lista manual
    """
    print("=" * 70)
    print("📚 DESCARGA MANUAL DE PAPERS ESENCIALES")
    print("=" * 70)
    
    total = sum(len(papers) for papers in MANUAL_PAPERS.values())
    downloaded = 0
    failed = []
    
    for category, papers in MANUAL_PAPERS.items():
        print(f"\n📂 Categoría: {category}")
        print("-" * 70)
        
        for paper_name, url in papers.items():
            success = download_paper(url, category, paper_name)
            
            if success:
                downloaded += 1
            else:
                failed.append((category, paper_name, url))
            
            # Pausa para no sobrecargar servidores
            time.sleep(2)
    
    # Resumen
    print("\n" + "=" * 70)
    print("📊 RESUMEN DE DESCARGAS")
    print("=" * 70)
    print(f"✅ Exitosas: {downloaded}/{total}")
    print(f"❌ Fallidas: {len(failed)}")
    
    if failed:
        print("\n⚠️  Papers que fallaron (descarga manualmente):")
        for cat, name, url in failed:
            print(f"  • [{cat}] {name}")
            print(f"    URL: {url}")
    
    print("\n💡 TIP: Si algún paper falló, descárgalo manualmente desde la URL")
    print("    y colócalo en la carpeta 'data/papers/'")
    print("=" * 70)

def add_custom_paper(url, category, paper_name):
    """
    Función helper para agregar un paper personalizado
    
    Ejemplo de uso:
        add_custom_paper(
            url='https://arxiv.org/pdf/XXXX.XXXXX.pdf',
            category='CNNs',
            paper_name='Mi_Paper_Personalizado'
        )
    """
    return download_paper(url, category, paper_name)

if __name__ == "__main__":
    # Ejecutar descarga de todos los papers
    download_all_manual_papers()
    
    print("\n🎯 SIGUIENTE PASO:")
    print("   1. Verifica que los PDFs se descargaron en 'data/papers/'")
    print("   2. Ejecuta el notebook para procesar los textos")
    print("   3. Continúa con el Día 2: RAG Pipeline")
