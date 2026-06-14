from django.shortcuts import render
import time
from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response

from .models import Document, Question
from .serializers import DocumentSerializer, QuestionSerializer
from .utils import extract_text_from_file
from .rag_engine import ingest_document, delete_document_chunks, answer_question
"""
def perform_create(self, serializer):
        doc = serializer.save()
        # Extract text when a file is uploaded or doc_type == txt with full_text already provided
        if doc.file:
            text = extract_text_from_file(doc.file.path, doc.doc_type)
            doc.full_text = text
            doc.save(update_fields=["full_text"])

    def perform_update(self, serializer):
        doc = serializer.save()
        # Re-extract if file updated
        if doc.file:
            text = extract_text_from_file(doc.file.path, doc.doc_type)
            doc.full_text = text
            doc.save(update_fields=["full_text"])
"""
class DocumentViewSet(viewsets.ModelViewSet):
    queryset = Document.objects.all().order_by("-created_at")
    serializer_class = DocumentSerializer

    def perform_create(self, serializer):
        # save() now handles text extraction automatically
        serializer.save()

    def perform_update(self, serializer):
        serializer.save()

    def destroy(self, request, *args, **kwargs):
        doc = self.get_object()
        # Remove from vector store
        delete_document_chunks(doc.id)
        return super().destroy(request, *args, **kwargs)

    @action(detail=True, methods=["post"])
    def index(self, request, pk=None):
        doc = self.get_object()
        ingest_document(doc)
        doc.is_indexed = True
        doc.save(update_fields=["is_indexed"])
        return Response({"status": "indexed"}, status=status.HTTP_200_OK)

class QuestionViewSet(viewsets.ModelViewSet):
    queryset = Question.objects.all().order_by("-created_at")
    serializer_class = QuestionSerializer

    def create(self, request, *args, **kwargs):
        serializer = QuestionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        q = Question.objects.create(
            question_text=serializer.validated_data["question_text"],
            top_k=serializer.validated_data.get("top_k", 4),
        )
        t0 = time.time()
        answer_question(q)
        q.latency_ms = int((time.time() - t0) * 1000)
        q.save(update_fields=["latency_ms"])
        return Response(QuestionSerializer(q).data, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=["post"])
    def answer(self, request, pk=None):
        q = self.get_object()
        t0 = time.time()
        answer_question(q)
        q.latency_ms = int((time.time() - t0) * 1000)
        q.save(update_fields=["latency_ms"])
        return Response(QuestionSerializer(q).data, status=status.HTTP_200_OK)

