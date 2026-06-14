from django.contrib import admin
from .models import Document, Question
from .rag_engine import ingest_document, delete_document_chunks, answer_question


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("id", "title", "doc_type", "is_indexed", "created_at", "updated_at")
    list_filter = ("doc_type", "is_indexed", "created_at")
    search_fields = ("title", "full_text")
    actions = ["index_selected", "delete_from_index"]

    @admin.action(description="Index selected documents into vector store")
    def index_selected(self, request, queryset):
        count = 0
        for doc in queryset:
            ingest_document(doc)
            doc.is_indexed = True
            doc.save(update_fields=["is_indexed"])
            count += 1
        self.message_user(request, f"Indexed {count} documents.")

    @admin.action(description="Delete selected documents from vector store")
    def delete_from_index(self, request, queryset):
        count = 0
        for doc in queryset:
            delete_document_chunks(doc.id)
            doc.is_indexed = False
            doc.save(update_fields=["is_indexed"])
            count += 1
        self.message_user(request, f"Removed {count} documents from index.")


@admin.register(Question)
class QuestionAdmin(admin.ModelAdmin):
    list_display = ("id", "status", "top_k", "created_at", "model_name", "latency_ms")
    search_fields = ("question_text", "answer_text")
    actions = ["answer_selected"]

    @admin.action(description="Generate answers for selected questions")
    def answer_selected(self, request, queryset):
        answered = 0
        failed = 0
        for q in queryset:
            try:
                answer_question(q)
                answered += 1
            except Exception as e:
                q.status = "ERROR"
                q.answer_text = f"Error: {e}"
                q.save(update_fields=["status", "answer_text"])
                failed += 1
        self.message_user(request, f"Answered: {answered}, Failed: {failed}")
