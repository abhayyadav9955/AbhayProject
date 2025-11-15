from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.mixins import LoginRequiredMixin
from django.shortcuts import redirect
from django.urls import reverse, reverse_lazy
from django.views.generic import DetailView, FormView
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView
import re

from .forms import StudentProfileForm
from .models import Career, RecommendationResult, StudentProfile
from .serializers import RecommendationRequestSerializer, RecommendationResponseSerializer
from .services import generate_recommendation


class HomeView(FormView):
    template_name = 'recommender/home.html'
    form_class = StudentProfileForm

    def form_valid(self, form):
        if not self.request.user.is_authenticated:
            messages.info(self.request, 'Please log in to generate personalised recommendations.')
            return redirect('login')
        profile = form.save()
        result = generate_recommendation(profile)
        messages.success(self.request, 'Recommendation generated successfully.')
        return redirect(reverse('recommender:recommendations', kwargs={'pk': result.pk}))

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['show_form'] = self.request.user.is_authenticated
        context['featured_careers'] = Career.objects.order_by('title')[:6]
        return context


class RecommendationView(LoginRequiredMixin, DetailView):
    model = RecommendationResult
    template_name = 'recommender/result.html'
    context_object_name = 'recommendation'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['student'] = self.object.student
        context['alternatives'] = self.object.top_alternatives
        from .models import Career
        career = Career.objects.filter(title=self.object.recommended_career).first()
        context['career_obj'] = career
        if career:
            student_skills_raw = getattr(self.object.student, 'technical_skills', '')
            student_tokens = [s.strip().lower() for s in re.split(r"[;,/]", str(student_skills_raw)) if s.strip()]
            # derive career skills list
            if hasattr(career, 'skills_list') and callable(getattr(career, 'skills_list')):
                career_skills = [s.strip() for s in career.skills_list() if str(s).strip()]
            else:
                career_skills = [s.strip() for s in re.split(r"[;,/]", str(getattr(career, 'skills', ''))) if s.strip()]
            matched = [s for s in career_skills if s.lower() in student_tokens]
            total = len(career_skills) or 1
            fit = int(round(len(matched) * 100.0 / total))
            context['matched_skills'] = [s.lower() for s in matched]
            context['fit_score'] = fit
            # industries list
            if hasattr(career, 'industries_list') and callable(getattr(career, 'industries_list')):
                context['career_industries'] = career.industries_list()
            else:
                industries_raw = getattr(career, 'industries', '')
                context['career_industries'] = [s.strip() for s in re.split(r"[;,/]", str(industries_raw)) if s.strip()]
        return context


class RecommendationAPIView(APIView):
    def post(self, request, *args, **kwargs):
        serializer = RecommendationRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        profile = StudentProfile.objects.create(**data)
        recommendation = generate_recommendation(profile)

        response_data = RecommendationResponseSerializer(
            {
                'recommended_career': recommendation.recommended_career,
                'confidence': recommendation.confidence,
                'explanation': recommendation.explanation,
                'top_alternatives': recommendation.top_alternatives,
                'feature_snapshot': recommendation.feature_snapshot,
            }
        ).data

        return Response(response_data, status=status.HTTP_200_OK)


class SignupView(FormView):
    template_name = 'registration/signup.html'
    form_class = UserCreationForm
    success_url = reverse_lazy('recommender:home')

    def form_valid(self, form):
        user = form.save()
        login(self.request, user)
        messages.success(self.request, 'Welcome! Your account has been created.')
        return super().form_valid(form)


class CareerListView(FormView):
    template_name = 'recommender/careers.html'
    form_class = StudentProfileForm

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['careers'] = Career.objects.order_by('title')
        context['show_form'] = self.request.user.is_authenticated
        return context

    def post(self, request, *args, **kwargs):
        if not request.user.is_authenticated:
            messages.info(self.request, 'Please log in to generate personalised recommendations.')
            return redirect('login')

        form = self.get_form()
        if form.is_valid():
            profile = form.save()
            result = generate_recommendation(profile)
            messages.success(self.request, 'Recommendation generated successfully.')
            return redirect(reverse('recommender:recommendations', kwargs={'pk': result.pk}))
        else:
            return self.form_invalid(form)
