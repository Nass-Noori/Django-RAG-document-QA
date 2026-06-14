from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import DocumentViewSet, QuestionViewSet

router = DefaultRouter()
router.register(r"documents", DocumentViewSet, basename="document")
router.register(r"questions", QuestionViewSet, basename="question")

urlpatterns = [
    path("", include(router.urls)),
]