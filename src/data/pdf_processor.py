"""
src/data/pdf_processor.py
Extrae y limpia texto de PDFs usando PyMuPDF (fitz) para mayor precisión.
"""

import fitz  # PyMuPDF
import re
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFProcessor:
    def __init__(self, papers_dir="data/papers", output_dir="data/processed"):
        self.papers_dir = Path(papers_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def clean_text(self, text: str) -> str:
        """Limpia texto extraído de PDF"""
        
        # 1. Corregir ligaduras comunes (que PyMuPDF puede preservar)
        text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
        
        # 2. Remover saltos de línea en medio de palabras (tu regex original)
        text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)
        
        # 3. Reemplazar saltos de línea únicos (dentro de párrafos) con un espacio
        # Esto une las líneas de un mismo párrafo.
        # Se asume que los párrafos reales están separados por MÁS de un \n.
        text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
        
        # 4. Normalizar espacios múltiples a uno solo
        text = re.sub(r'\s+', ' ', text)
        
        # 5. (Opcional) Eliminar líneas muy cortas que pueden ser ruido,
        # pero con cuidado de no eliminar subtítulos.
        # Por ahora, confiamos en que PyMuPDF es más limpio.
        
        return text.strip()
    
    def extract_text(self, pdf_path: Path) -> str:
        """Extrae y limpia texto de un PDF usando PyMuPDF (fitz)"""
        try:
            text = []
            # Abrir el PDF con fitz
            with fitz.open(pdf_path) as doc:
                logger.info(f"Leyendo {doc.page_count} páginas de {pdf_path.name}")
                # Iterar sobre cada página
                for page in doc:
                    # page.get_text() es mucho más robusto que PyPDF2
                    page_text = page.get_text()
                    if page_text:
                        text.append(page_text)
            
            # Unir y limpiar
            full_text = "\n\n".join(text) # Unir páginas con doble salto de línea
            clean_text = self.clean_text(full_text)
            
            return clean_text
            
        except Exception as e:
            logger.error(f"❌ Error en {pdf_path.name} con PyMuPDF: {e}")
            return None
    
    def process_all(self):
        """Procesa todos los PDFs"""
        pdf_files = list(self.papers_dir.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning("⚠️ No se encontraron PDFs en data/papers/")
            return
        
        logger.info(f"📄 Procesando {len(pdf_files)} PDFs con PyMuPDF...")
        
        for pdf_path in pdf_files:
            logger.info(f"⏳ {pdf_path.name}...")
            
            text = self.extract_text(pdf_path)
            
            if text and len(text) > 100:
                output_file = self.output_dir / f"{pdf_path.stem}.txt"
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(text)
                logger.info(f"✅ Texto limpio guardado ({len(text)} chars)")
            else:
                logger.warning(f"❌ (texto vacío o muy corto) en {pdf_path.name}")
        
        logger.info(f"\n✅ Textos guardados en: {self.output_dir}")


if __name__ == "__main__":
    processor = PDFProcessor()
    processor.process_all()