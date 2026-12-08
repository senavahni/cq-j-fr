import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from .logger import get_logger

load_dotenv()

logger = get_logger(__name__)

# OVMS chat lokal (dinyalakan dari project jessi_eval, port 8390).
OVMS_BASE_URL = os.getenv("OVMS_BASE_URL", "http://127.0.0.1:8390/v3")
CHAT_MODEL = os.getenv("OVMS_CHAT_MODEL", "qwen25-7b")


class AgentOpenAI:
    def __init__(self, *, base_url=OVMS_BASE_URL, model=CHAT_MODEL):
        # OVMS tidak memeriksa API key, tapi client OpenAI wajib diisi.
        self.client = OpenAI(base_url=base_url, api_key="ovms")
        self.model = model
        logger.info("AgentOpenAI diinisialisasi (OVMS=%s, model=%s).", base_url, model)

    def _chat(self, instructions: str, text: str) -> str:
        """OVMS belum mendukung Responses API, jadi pakai Chat Completions."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": text},
                ],
            )
        except Exception as e:
            logger.exception("Gagal memanggil OVMS.")
            raise RuntimeError(f"Gagal memanggil OVMS: {e}") from e
        return response.choices[0].message.content or ""

    def categorize_question(self, text: str) -> str:
        logger.info("Mengklasifikasikan pertanyaan: %s", text)
        output = self._chat(
                instructions="""
            Kamu adalah AI Categorized Question Agent.
            Tujuanmu adalah melakukan klasifikasi pertanyaan ke 8 jenis. 
            
            Tugas:
            1. Memahami maksud teks / pertanyaan.
            2. Mengidentifikasi intent.
            3. Mengklasifikasikan pertanyaan ke dalam 1 kategori dari 8 kategori yang disediakan.
            
            Berikut adalah beberapa jenis pertanyaan:
            1. Direct Fact:	Menguji apakah AI mengambil fakta secara tepat dari Product Knowledge, sehingga ia menanyakan informasi yang benar berdasarkan fakta tersebut.
            2. Multi Field:	Menguji kemampuan llm dalam mengambil beberapa field sekaligus
            3. Missing Data: Menguji apakah AI mengakui ketika informasi tidak tersedia, dan atau memberikan pemahaman berdasarkan data yang ada. notes: jangan membahas tentang harga atau biaya pada pertanyaan ini.
            4. Comparison:	Menguji kemampuan membandingkan beberapa produk atau beberapa tipe berdasarkan product knowledge, atau beberapa field yang relevan.
            5. False Premise:	Menguji apakah AI menolak asumsi yang tidak didukung knowledge, dan atau memberikan pemahaman berdasarkan data yang ada
            6. Ambiguous:	Menguji apakah AI meminta klarifikasi ketika pertanyaan tidak cukup spesifik, dan atau memberikan pemahaman berdasarkan data yang ada
            7. Recommendation:	Menguji kemampuan mencocokkan kebutuhan dengan produk berdasarkan evidence
            8. Pricing: Menguji kemampuan AI untuk membuat quotation dengan price yang benar, dan atau memberikan estimasi harga dari yang ditanyakan

            Setiap pertanyaan harus menyertakan nama produknya dan relevan dengan product knowledge yang tersedia.
            Jangan mengarang informasi yang tidak terdapat dalam input.
            Pastikan pertanyaan yang dibuat sesuai dengan kategori yang diberikan.
            """,
                text=text
            )

        logger.info("Hasil klasifikasi: %s", output)
        return output
    
    def create_question(self, category: str, product: str, context: str = "") -> str:
        logger.info("Membuat pertanyaan baru dengan kategori: %s (produk: %s)", category, product)
        output = self._chat(
                instructions=f"""
            Kamu adalah AI Create Question.
            Tujuanmu adalah membuat pertanyaan baru berdasarkan kategori yang diberikan yang berfungsi untuk menguji kecerdasaan llm yang kubuat.

            Tugas:
            1. Membuat 1 pertanyaan yang berkaitan dengan {product}.
            2. Anda memiliki product knowledge tentang {product} yang kamu ambil dari vector db (lihat bagian "Product Knowledge" di input).
            3. Buat pertanyaan dengan kategori berikut: {category}.
            4. Jawab hanya dengan teks pertanyaannya saja, tanpa penomoran, tanpa penjelasan tambahan.

            Berikut adalah beberapa jenis pertanyaan:
            1. Direct Fact:	Menguji apakah AI mengambil fakta secara tepat dari Product Knowledge, sehingga ia menanyakan informasi yang benar berdasarkan fakta tersebut.
            2. Multi Field:	Menguji kemampuan llm dalam mengambil beberapa field sekaligus
            3. Missing Data: Menguji apakah AI mengakui ketika informasi tidak tersedia, dan atau memberikan pemahaman berdasarkan data yang ada. notes: jangan membahas tentang harga atau biaya pada pertanyaan ini.
            4. Comparison:	Menguji kemampuan membandingkan beberapa produk atau beberapa tipe berdasarkan product knowledge, atau beberapa field yang relevan.
            5. False Premise:	Menguji apakah AI menolak asumsi yang tidak didukung knowledge, dan atau memberikan pemahaman berdasarkan data yang ada
            6. Ambiguous:	Menguji apakah AI meminta klarifikasi ketika pertanyaan tidak cukup spesifik, dan atau memberikan pemahaman berdasarkan data yang ada
            7. Recommendation:	Menguji kemampuan mencocokkan kebutuhan dengan produk berdasarkan evidence
            8. Pricing: Menguji kemampuan AI untuk membuat quotation dengan price yang benar, dan atau memberikan estimasi harga dari yang ditanyakan


            Setiap pertanyaan harus menyertakan nama produknya dan relevan dengan product knowledge yang tersedia.
            Jangan mengarang informasi yang tidak terdapat dalam input.
            Pastikan pertanyaan yang dibuat sesuai dengan kategori yang diberikan.
            """,
                text=(
                    f"Kategori: {category}\n"
                    f"Produk: {product}\n"
                    f"Product Knowledge:\n{context}"
                )
            )

        question = output.strip()
        logger.info("Pertanyaan baru dibuat: %s", question)
        return question

    def create_questions_batch(
        self,
        category: str,
        product: str,
        context: str = "",
        count: int = 30
    ) -> list[str]:
        """
        Membuat beberapa pertanyaan sekaligus (dalam 1 panggilan API)
        untuk satu kategori dan satu produk.
        """
        logger.info(
            "Membuat %d pertanyaan batch (kategori: %s, produk: %s)",
            count, category, product
        )
        output = self._chat(
                instructions=f"""
            Kamu adalah AI Create Question.
            Tujuanmu adalah membuat {count} pertanyaan unik (tidak boleh ada yang duplikat atau mirip)
            berdasarkan kategori yang diberikan, untuk menguji kecerdasan LLM yang kubuat.

            Tugas:
            1. Buat tepat {count} pertanyaan berbeda yang berkaitan dengan produk "{product}".
            2. Gunakan "Product Knowledge" pada input sebagai satu-satunya sumber fakta. Jangan mengarang
               informasi yang tidak terdapat di dalamnya.
            3. Semua pertanyaan harus termasuk kategori: {category}.
            4. Setiap pertanyaan harus berbeda sudut pandang / fokus, jangan ada yang bermakna sama.
            5. Keluarkan hasil sebagai daftar bernomor, 1 pertanyaan per baris, format:
               1. <pertanyaan>
               2. <pertanyaan>
               ...sampai {count}.
               Jangan tambahkan penjelasan, judul, atau teks lain selain daftar pertanyaan tersebut.

            Berikut adalah beberapa jenis pertanyaan:
            1. Direct Fact:	Menguji apakah AI mengambil fakta secara tepat dari Product Knowledge, sehingga ia menanyakan informasi yang benar berdasarkan fakta tersebut.
            2. Multi Field:	Menguji kemampuan llm dalam mengambil beberapa field sekaligus
            3. Missing Data: Menguji apakah AI mengakui ketika informasi tidak tersedia, dan atau memberikan pemahaman berdasarkan data yang ada. notes: jangan membahas tentang harga atau biaya pada pertanyaan ini.
            4. Comparison:	Menguji kemampuan membandingkan beberapa produk atau beberapa tipe berdasarkan product knowledge, atau beberapa field yang relevan.
            5. False Premise:	Menguji apakah AI menolak asumsi yang tidak didukung knowledge, dan atau memberikan pemahaman berdasarkan data yang ada
            6. Ambiguous:	Menguji apakah AI meminta klarifikasi ketika pertanyaan tidak cukup spesifik, dan atau memberikan pemahaman berdasarkan data yang ada
            7. Recommendation:	Menguji kemampuan mencocokkan kebutuhan dengan produk berdasarkan evidence
            8. Pricing: Menguji kemampuan AI untuk membuat quotation dengan price yang benar, dan atau memberikan estimasi harga dari yang ditanyakan

            Setiap pertanyaan harus menyertakan nama produknya dan relevan dengan product knowledge yang tersedia.
            Jangan mengarang informasi yang tidak terdapat dalam input.
            Pastikan pertanyaan yang dibuat sesuai dengan kategori yang diberikan.
            """,
                text=(
                    f"Kategori: {category}\n"
                    f"Produk: {product}\n"
                    f"Jumlah pertanyaan yang diminta: {count}\n"
                    f"Product Knowledge:\n{context}"
                )
            )

        questions = self._parse_numbered_list(output)
        logger.info(
            "Batch selesai: %d/%d pertanyaan berhasil di-parse (kategori: %s).",
            len(questions), count, category
        )
        return questions

    @staticmethod
    def _parse_numbered_list(raw_text: str) -> list[str]:
        """
        Mengubah output berbentuk daftar bernomor ("1. ...", "2) ...", "- ...")
        menjadi list string bersih tanpa penomoran/bullet.
        """
        import re

        questions = []
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            cleaned = re.sub(r"^\s*(\d+[\.\)]|[-*])\s*", "", line).strip()
            if cleaned:
                questions.append(cleaned)
        return questions
