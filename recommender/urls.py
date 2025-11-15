from django.urls import path

from . import views

app_name = 'recommender'

urlpatterns = [
    path('', views.HomeView.as_view(), name='home'),
    path('recommendations/<int:pk>/', views.RecommendationView.as_view(), name='recommendations'),
    path('api/recommend/', views.RecommendationAPIView.as_view(), name='api-recommend'),
    path('careers/', views.CareerListView.as_view(), name='career-list'),
    path('accounts/signup/', views.SignupView.as_view(), name='signup'),
]

