"""
Service untuk membuat bank pertanyaan (question bank) evaluasi LLM.

Class `QuestionBankGenerator` menghasilkan N pertanyaan (default 30) untuk
setiap kategori pertanyaan (8 kategori) dari 1 produk, dengan context yang
diambil dari vector DB (`PDFVectorDB`) yang sudah dibangun sebelumnya, lalu
memakai `AgentOpenAI.create_questions_batch` untuk membuat pertanyaannya.
"""

import os
import re
from pathlib import Path
from typing import Optional

import pandas as pd

from .agent import AgentOpenAI
from .chunking import PDFVectorDB
from .logger import get_logger

logger = get_logger(__name__)


class QuestionBankGenerator:

    # 8 kategori pertanyaan, sama seperti yang dipakai di AgentOpenAI.
    CATEGORIES = [
        "Direct Fact",
        "Multi Field",
        "Missing Data",
        "Comparison",
        "False Premise",
        "Ambiguous",
        "Recommendation",
        "Pricing",
    ]

    def __init__(
        self,
        agent: Optional[AgentOpenAI] = None,
        vector_db: Optional[PDFVectorDB] = None,
        vector_db_dir: str = "vector_db",
        top_k: int = 8,
    ):
        self.agent = agent or AgentOpenAI()

        if vector_db is not None:
            self.vector_db = vector_db
        else:
            self.vector_db = PDFVectorDB()
            self.vector_db.load(vector_db_dir)

        self.top_k = top_k

        logger.info(
            "QuestionBankGenerator siap. Total dokumen di vector DB: %d",
            len(self.vector_db.documents),
        )

    # ---------------------------------------------------------
    # Helper: normalisasi teks untuk pencocokan nama produk
    # ---------------------------------------------------------

    @staticmethod
    def _normalize(text: str) -> str:
        text = Path(text).stem if "/" in text or "\\" in text else text
        text = text.replace("PRODUCT_SEC_", "", 1) if text.startswith("PRODUCT_SEC_") else text
        text = re.sub(r"[^a-zA-Z0-9]+", " ", text).strip().lower()
        return text

    def _matches_product(self, source: Optional[str], product: str) -> bool:
        if not source:
            return False
        return self._normalize(source) == self._normalize(product) or \
            self._normalize(product) in self._normalize(source)

    # ---------------------------------------------------------
    # Ambil context (product knowledge) dari vector DB
    # ---------------------------------------------------------

    def _get_context(self, product: str, category: str) -> str:
        query = f"{product} {category}"
        results = self.vector_db.search(query, top_k=self.top_k * 3)

        filtered = [r for r in results if self._matches_product(r.get("source"), product)]
        used = filtered[: self.top_k] if filtered else results[: self.top_k]

        if not used:
            logger.warning(
                "Tidak ada context yang ditemukan di vector DB untuk produk '%s'.", product
            )

        context = "\n\n".join(item["text"] for item in used)
        return context

    # ---------------------------------------------------------
    # Generate untuk 1 produk (semua kategori)
    # ---------------------------------------------------------

    def generate_for_product(
        self,
        product: str,
        questions_per_category: int = 30,
        categories: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """
        Membuat `questions_per_category` pertanyaan untuk masing-masing
        dari 8 kategori, khusus untuk 1 produk.

        Returns:
            DataFrame dengan kolom: No, Pertanyaan, Product, Jenis Pertanyaan
        """
        logger.info(
            "Mulai generate question bank untuk produk '%s' (%d pertanyaan/kategori).",
            product, questions_per_category,
        )

        rows = []
        if categories is None:
            categories = self.CATEGORIES

        for category in categories:
            context = self._get_context(product, category)

            questions = self.agent.create_questions_batch(
                category=category,
                product=product,
                context=context,
                count=questions_per_category,
            )

            if len(questions) < questions_per_category:
                logger.warning(
                    "Kategori '%s' hanya menghasilkan %d/%d pertanyaan. Meminta tambahan...",
                    category, len(questions), questions_per_category,
                )
                missing = questions_per_category - len(questions)
                extra = self.agent.create_questions_batch(
                    category=category,
                    product=product,
                    context=context,
                    count=missing,
                )
                questions.extend(extra)

            # Pastikan jumlah pertanyaan tidak melebihi target.
            questions = questions[:questions_per_category]

            for question in questions:
                rows.append({
                    "Pertanyaan": question,
                    "Product": product,
                    "Jenis Pertanyaan": category,
                })

        df = pd.DataFrame(rows)
        df.insert(0, "No", range(1, len(df) + 1))

        logger.info(
            "Selesai generate question bank untuk produk '%s'. Total pertanyaan: %d",
            product, len(df),
        )
        return df

    # ---------------------------------------------------------
    # Generate untuk beberapa produk sekaligus
    # ---------------------------------------------------------

    def generate_for_products(
        self,
        products: list,
        questions_per_category: int = 30,
        categories: Optional[list[str]] = None
    ) -> pd.DataFrame:
        frames = [
            self.generate_for_product(product, questions_per_category, categories)
            for product in products
        ]
        df = pd.concat(frames, ignore_index=True)
        df["No"] = range(1, len(df) + 1)
        return df

    # ---------------------------------------------------------
    # Generate lalu simpan ke Excel
    # ---------------------------------------------------------

    def generate_and_save(
        self,
        product: str,
        output_path: str,
        questions_per_category: int = 30,
        sheet_name: str = "detail",
    ) -> pd.DataFrame:
        os.makedirs(output_path.split("/")[0], exist_ok=True)
        df = self.generate_for_product(product, questions_per_category)
        df.to_excel(output_path, sheet_name=sheet_name, index=False)
        logger.info("Question bank disimpan ke: %s", output_path)
        return df
