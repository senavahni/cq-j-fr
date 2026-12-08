import os
import pickle
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

from .logger import get_logger

load_dotenv()

logger = get_logger(__name__)

# OVMS embedding lokal (dinyalakan dari project jessi_eval, proses terpisah di port 8389).
OVMS_EMBEDDING_URL = os.getenv("OVMS_EMBEDDING_URL", "http://127.0.0.1:8389/v3")


class PDFVectorDB:

    def __init__(
        self,
        base_url=OVMS_EMBEDDING_URL,
        embedding_model="qwen3-embedding",
        dimension=1024
    ):
        # OVMS tidak memeriksa API key, tapi client OpenAI wajib diisi.
        self.client = OpenAI(base_url=base_url, api_key="ovms")

        self.embedding_model = embedding_model
        self.dimension = dimension

        self.index = faiss.IndexFlatL2(dimension)

        self.documents = []

        logger.info(
            "PDFVectorDB diinisialisasi (OVMS=%s, model=%s, dimension=%s).",
            base_url,
            embedding_model,
            dimension,
        )


    # ---------------------------------------------------------
    # 1. EXTRACT PDF
    # ---------------------------------------------------------

    def extract_text(self, pdf_path):
        """
        Membaca seluruh text dari PDF.
        """

        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            logger.error("PDF tidak ditemukan: %s", pdf_path)
            raise FileNotFoundError(
                f"PDF tidak ditemukan: {pdf_path}"
            )

        reader = PdfReader(str(pdf_path))

        pages = []

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text()

            if text:
                pages.append({
                    "page": page_number + 1,
                    "text": text
                })

        return pages


    # ---------------------------------------------------------
    # 2. CHUNKING
    # ---------------------------------------------------------

    def create_chunks(
        self,
        pages,
        chunk_size=1000,
        chunk_overlap=200
    ):
        """
        Membagi text menjadi beberapa chunk.
        """

        chunks = []

        for page in pages:

            text = page["text"].strip()

            if not text:
                continue

            start = 0

            while start < len(text):

                end = start + chunk_size

                chunk_text = text[start:end]

                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

                start += chunk_size - chunk_overlap

        return chunks


    # ---------------------------------------------------------
    # 3. EMBEDDING
    # ---------------------------------------------------------

    def create_embeddings_batched(
        self,
        chunks,
        max_tokens_per_batch=250_000,
        max_texts_per_batch=32,
    ):
        """
        Mengubah chunk menjadi embedding dalam batch yang dibatasi ukurannya.

        Jumlah byte UTF-8 dipakai sebagai batas atas konservatif untuk jumlah
        token, sehingga total token per request tetap di bawah batas.
        """
        if max_tokens_per_batch <= 0:
            raise ValueError("max_tokens_per_batch harus lebih besar dari 0.")

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        if not texts:
            raise ValueError("Tidak ada teks untuk dibuatkan embedding.")

        batches = []
        current_batch = []
        current_size = 0

        for text in texts:
            text_size = len(text.encode("utf-8"))

            if text_size > max_tokens_per_batch:
                raise ValueError(
                    "Ukuran satu chunk melebihi max_tokens_per_batch "
                    f"({text_size} > {max_tokens_per_batch}). "
                    "Perkecil chunk_size saat memanggil build()."
                )

            if current_batch and (
                current_size + text_size > max_tokens_per_batch
                or len(current_batch) >= max_texts_per_batch
            ):
                batches.append(current_batch)
                current_batch = []
                current_size = 0

            current_batch.append(text)
            current_size += text_size

        if current_batch:
            batches.append(current_batch)

        embeddings = []
        for batch_number, batch in enumerate(batches, start=1):
            logger.info(
                "Membuat embedding batch %d/%d (%d teks).",
                batch_number,
                len(batches),
                len(batch),
            )
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=batch,
            )
            batch_results = sorted(response.data, key=lambda item: item.index)

            if len(batch_results) != len(batch):
                raise RuntimeError(
                    "Jumlah embedding yang diterima tidak sesuai dengan "
                    f"jumlah teks pada batch {batch_number}: "
                    f"{len(batch_results)}/{len(batch)}."
                )

            embeddings.extend(item.embedding for item in batch_results)

        return np.array(
            embeddings,
            dtype="float32"
        )

    def create_embeddings(self, chunks):
        """Buat embedding secara batch dengan batas default yang aman."""
        return self.create_embeddings_batched(chunks)


    # ---------------------------------------------------------
    # 4. BUILD VECTOR DB
    # ---------------------------------------------------------

    def build(
        self,
        pdf_paths,
        chunk_size=1000,
        chunk_overlap=200
    ):
        """
        Pipeline:

        PDF
        ↓
        Extract text
        ↓
        Chunk
        ↓
        Embedding
        ↓
        FAISS
        """
        all_chunks=[]
        for pdf_path in pdf_paths:
            logger.info("1. Membaca PDF: %s ...", pdf_path)
            pages = self.extract_text(pdf_path)
            logger.info("   %d halaman berhasil dibaca.", len(pages))
            logger.info("2. Membuat chunks...")
            chunks = self.create_chunks(
                pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            for chunk in chunks:
                chunk["source"] = pdf_path
            all_chunks.extend(chunks)
        
        logger.info("   %d chunks dibuat.", len(all_chunks))
        logger.info("3. Membuat embeddings...")
        embeddings = self.create_embeddings(all_chunks)
        logger.info("   Embedding shape: %s", embeddings.shape)
        logger.info("4. Membuat FAISS index...")

        self.index = faiss.IndexFlatL2(
            embeddings.shape[1]
        )

        self.index.add(embeddings)

        self.documents = all_chunks

        logger.info("   %d vectors tersimpan.", self.index.ntotal)
        return self


    # ---------------------------------------------------------
    # 5. SEARCH
    # ---------------------------------------------------------

    def search(
        self,
        query,
        top_k=5
    ):
        """
        Mencari chunk yang paling relevan
        terhadap query.
        """

        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=query
        )

        query_embedding = np.array(
            [response.data[0].embedding],
            dtype="float32"
        )

        distances, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for distance, index in zip(
            distances[0],
            indices[0]
        ):

            if index == -1:
                continue

            document = self.documents[index]

            results.append({
                "text": document["text"],
                "page": document["page"],
                "source": document.get("source"),
                "distance": float(distance)
            })

        return results


    # ---------------------------------------------------------
    # 6. SAVE
    # ---------------------------------------------------------

    def save(self, directory="vector_db"):

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(directory / "index.faiss")
        )

        with open(
            directory / "documents.pkl",
            "wb"
        ) as f:

            pickle.dump(
                self.documents,
                f
            )

        metadata = {
            "embedding_model": self.embedding_model,
            "dimension": self.dimension
        }

        with open(
            directory / "metadata.pkl",
            "wb"
        ) as f:

            pickle.dump(
                metadata,
                f
            )

        logger.info("Vector DB disimpan di: %s", directory)


    # ---------------------------------------------------------
    # 7. LOAD
    # ---------------------------------------------------------

    def load(self, directory="vector_db"):

        directory = Path(directory)

        self.index = faiss.read_index(
            str(directory / "index.faiss")
        )

        with open(
            directory / "documents.pkl",
            "rb"
        ) as f:

            self.documents = pickle.load(f)

        with open(
            directory / "metadata.pkl",
            "rb"
        ) as f:

            metadata = pickle.load(f)

        self.embedding_model = metadata[
            "embedding_model"
        ]

        self.dimension = metadata[
            "dimension"
        ]

        logger.info(
            "Vector DB berhasil dimuat. Total vector: %d",
            self.index.ntotal,
        )