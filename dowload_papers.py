"""
dowload_papers.py
Descargar Papers fundamentales de Deep Learning desde URLs predefinidas.
"""
import urllib.request
import os

PAPERS = {
    # CNNs Clásicas (Semanas 4-5)
    "AlexNet": "https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf",
    "VGG": "https://arxiv.org/pdf/1409.1556.pdf",
    "GoogLeNet": "https://arxiv.org/pdf/1409.4842.pdf",
    
    # CNNs Modernas (Semanas 6-8)
    "ResNet": "https://arxiv.org/pdf/1512.03385.pdf",
    "UNet": "https://arxiv.org/pdf/1505.04597.pdf",
    "YOLO": "https://arxiv.org/pdf/1506.02640.pdf",
    
    # Transformers (Semanas 12-13)
    "Attention": "https://arxiv.org/pdf/1706.03762.pdf",
    "BERT": "https://arxiv.org/pdf/1810.04805.pdf",
    "ViT": "https://arxiv.org/pdf/2010.11929.pdf",
    
    # Generativos (Semanas 9-11)
    "GAN": "https://arxiv.org/pdf/1406.2661.pdf",
    "VAE": "https://arxiv.org/pdf/1312.6114.pdf",
    "DDPM": "https://arxiv.org/pdf/2006.11239.pdf",

    # Otros fundamentales
    "LSTM": "https://www.bioinf.jku.at/publications/older/2604.pdf",  # Semana 12
    "StyleGAN": "https://arxiv.org/pdf/1812.04948.pdf",  # Variante GAN
    "LLaMA": "https://arxiv.org/pdf/2302.13971.pdf",  # LLM (Semana 13)
    "RAG": "https://arxiv.org/pdf/2005.11401.pdf",  # RAG (Semana 14)
}

def download_papers():
    os.makedirs("data/papers", exist_ok=True)
    
    print("📥 Descargando papers fundamentales...\n")
    
    for name, url in PAPERS.items():
        filename = f"data/papers/{name}.pdf"
        if os.path.exists(filename):
            print(f"✅ {name} - Ya existe")
            continue
        
        try:
            print(f"⏳ Descargando {name}...", end=" ")
            urllib.request.urlretrieve(url, filename)
            print("✅")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print(f"\n✅ Papers descargados en: data/papers/")

if __name__ == "__main__":
    download_papers()
