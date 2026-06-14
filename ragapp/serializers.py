from rest_framework import serializers
from .models import Document, Question

class DocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Document
        fields = ["id", "title", "doc_type", "file", "full_text", "is_indexed", "created_at", "updated_at"]
        read_only_fields = ["id", "is_indexed", "created_at", "updated_at"]

class QuestionSerializer(serializers.ModelSerializer):
    class Meta:
        model = Question
        fields = ["id", "question_text", "top_k", "retrieved_context", "answer_text", "citations", "model_name", "latency_ms", "status", "created_at"]
        read_only_fields = ["id", "retrieved_context", "answer_text", "citations", "model_name", "latency_ms", "status", "created_at"]