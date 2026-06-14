from django.db import models
from django.conf import settings
import os

class Document(models.Model):
    DOC_TYPES = [
        ("pdf", "PDF"),
        ("docx", "DOCX"),
        ("txt", "Plain text"),
        ("other", "Other"),
    ]

    title = models.CharField(max_length=255)
    file = models.FileField(upload_to="documents/", blank=True, null=True)
    doc_type = models.CharField(max_length=10, choices=DOC_TYPES, default="pdf")
    full_text = models.TextField(blank=True)
    is_indexed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.id} - {self.title}"

    def extract_text(self):
        """
        Extract text from the uploaded file using PyPDF2 for PDFs.
        """
        if not self.file:
            return ""

        file_path = self.file.path
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Uploaded file not found: {file_path}")
        ext = os.path.splitext(file_path)[1].lower()

        if ext == '.txt':
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()

        elif ext == '.pdf':
            try:
                from pypdf import PdfReader
                reader = PdfReader(file_path)
                text = []
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text.append(page_text)
                return "\n".join(text)
            except Exception as e:
                raise RuntimeError(f"Failed to extract PDF text: {e}")

        elif ext == '.docx':
            from docx import Document as DocxDocument
            doc = DocxDocument(file_path)
            return "\n".join(para.text for para in doc.paragraphs)

        else:
            # Unsupported file type – return empty string
            return ""

    def save(self, *args, **kwargs):
        super().save(*args, **kwargs)
        if self.file and os.path.exists(self.file.path):
            try:
                text = self.extract_text()
                Document.objects.filter(pk=self.pk).update(full_text=text)
            except Exception as e:
                # Store the error so you can debug later
                import logging
                logger = logging.getLogger(__name__)
                logger.error(f"Extraction failed for doc {self.pk}: {e}")
       



class Question(models.Model):
    STATUS_CHOICES = [
        ("NEW", "New"),
        ("ANSWERED", "Answered"),
        ("ERROR", "Error"),
    ]
    question_text = models.TextField()
    top_k = models.IntegerField(default=4)
    retrieved_context = models.TextField(blank=True)
    answer_text = models.TextField(blank=True)
    citations = models.JSONField(default=list, blank=True)  # list of {document_id, title, chunk_index, score}
    model_name = models.CharField(max_length=255, blank=True)
    latency_ms = models.IntegerField(default=0)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="NEW")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Q{self.id}: {self.question_text[:60]}..."

# Create your models here.
