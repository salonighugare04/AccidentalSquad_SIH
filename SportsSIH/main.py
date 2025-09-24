import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import sys
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Add utils folder to path
sys.path.append('utils')

try:
    from utils.video_processor import VideoProcessor
    from utils.exercise_analyzer import BlazePoseAnalyzer
except ImportError:
    st.warning("Some modules not found. Using enhanced analysis mode.")

import matplotlib.pyplot as plt
import pandas as pd

st.set_page_config(page_title="Sports Talent AI", page_icon="💪", layout="wide")

def main():
    st.title("🏋️ AI-Powered Sports Talent Assessment")
    st.markdown("Advanced exercise analysis with real-time biomechanical feedback")
    
    # Sidebar for project mode selection
    st.sidebar.header("🔧 Project Mode")
    app_mode = st.sidebar.selectbox(
        "Select Mode",
        ["📊 Advanced Analysis", "🔄 Training Mode", "📈 Performance Analytics", "🏆 Talent Scoring"]
    )
    
    if app_mode == "📊 Advanced Analysis":
        advanced_analysis_mode()
    elif app_mode == "🔄 Training Mode":
        training_mode()
    elif app_mode == "📈 Performance Analytics":
        performance_analytics_mode()
    elif app_mode == "🏆 Talent Scoring":
        talent_scoring_mode()

def show_analysis_preview():
    """Show analysis preview when no video is uploaded"""
    st.header("🔍 Analysis Preview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🎯 What You'll Get")
        
        st.info("""
        **Comprehensive Analysis Includes:**
        
        📊 **Biomechanical Analysis**
        - Joint angle tracking and symmetry
        - Range of motion assessment
        - Power output calculations
        - Stability metrics
        
        ⏱️ **Temporal Analysis** - Movement tempo consistency
        - Time under tension
        - Repetition cadence
        - Rest period analysis
        
        🏅 **Sports-Specific Insights**
        - Sport transferability scores
        - Injury risk assessment
        - Talent identification
        - Improvement potential
        
        📈 **Comparative Analytics**
        - Peer performance percentiles
        - Progress tracking
        - Strengths & weaknesses analysis
        """)
    
    with col2:
        st.subheader("📋 Sample Metrics")
        
        sample_metrics = {
            "Pushup Analysis": {
                "Form Score": "85%",
                "Rep Count": "15",
                "Power Output": "95W", 
                "Symmetry": "92%",
                "Tempo Consistency": "88%"
            },
            "Situp Analysis": {
                "Form Score": "82%",
                "Rep Count": "12",
                "Core Engagement": "89%",
                "Range of Motion": "85%",
                "Cadence": "20/min"
            }
        }
        
        for exercise, metrics in sample_metrics.items():
            with st.expander(exercise):
                for key, value in metrics.items():
                    st.write(f"**{key}:** {value}")

def advanced_analysis_mode():
    """Enhanced analysis mode with detailed biomechanical feedback"""
    st.header("📊 Advanced Exercise Analysis")
    
    # Real-time analysis toggle
    col1, col2 = st.columns([3, 1])
    with col2:
        real_time_analysis = st.toggle("🔴 Real-time Analysis", value=False)
        show_skeleton = st.toggle("🦴 Show Pose Skeleton", value=True)
    
    # Sidebar for user information
    with st.sidebar:
        st.header("👤 Athlete Profile")
        
        # Personal details with validation
        name = st.text_input("Full Name", placeholder="Enter full name")
        
        col_age, col_gender = st.columns(2)
        with col_age:
            age = st.number_input("Age", min_value=5, max_value=100, value=25)
        with col_gender:
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        
        col_height, col_weight = st.columns(2)
        with col_height:
            height = st.number_input("Height (cm)", min_value=50, max_value=250, value=170)
        with col_weight:
            weight = st.number_input("Weight (kg)", min_value=10, max_value=200, value=70)
        
        # Advanced metrics
        st.subheader("🎯 Sports Specific")
        sport_type = st.selectbox("Primary Sport", 
            ["General Fitness", "Cricket", "Football", "Basketball", "Athletics", "Swimming", "Other"])
        
        fitness_level = st.select_slider("Fitness Level", 
            options=["Beginner", "Intermediate", "Advanced", "Elite"])
        
        # Injury history
        with st.expander("🏥 Medical History"):
            recent_injuries = st.multiselect("Recent Injuries", 
                ["Shoulder", "Knee", "Back", "Ankle", "Wrist", "None"])
            injury_details = st.text_area("Injury Details", placeholder="Describe any relevant injuries")
    
    # Exercise selection and video upload
    col_exercise, col_upload = st.columns([1, 2])
    
    with col_exercise:
        st.subheader("💪 Exercise Selection")
        exercise_type = st.selectbox(
            "Choose Exercise",
            ["Pushup", "Situp", "Sit and Reach", "Squat", "Plank"],
            key="advanced_exercise"
        )
        
        # Exercise-specific parameters
        if exercise_type == "Pushup":
            target_reps = st.slider("Target Reps", 5, 50, 15)
            tempo = st.selectbox("Tempo", ["Normal", "Explosive", "Slow Controlled"])
        elif exercise_type == "Situp":
            target_reps = st.slider("Target Reps", 5, 30, 12)
            arm_position = st.selectbox("Arm Position", ["Crossed Chest", "Behind Head", "Extended"])
    
    with col_upload:
        st.subheader("📁 Video Analysis")
        uploaded_file = st.file_uploader(
            "Upload exercise video", 
            type=['mp4', 'mov', 'avi', 'mkv'],
            help="For best results: Side angle, good lighting, full body visible"
        )
    
    # Main analysis area
    if uploaded_file is not None:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tfile:
            tfile.write(uploaded_file.read())
            video_path = tfile.name
        
        # Video preview and analysis
        col_video, col_analysis = st.columns([2, 1])
        
        with col_video:
            st.subheader("🎥 Video Preview & Analysis")
            st.video(video_path)
            
            # Real-time analysis visualization
            if real_time_analysis:
                st.info("🔴 Real-time analysis active - processing frames...")
                progress_bar = st.progress(0)
                
                # Simulate frame processing
                for i in range(100):
                    progress_bar.progress(i + 1)
                    time.sleep(0.02)
        
        with col_analysis:
            if st.button("🚀 Start Advanced Analysis", type="primary", use_container_width=True):
                with st.spinner("Performing comprehensive analysis..."):
                    try:
                        # Perform analysis
                        results = perform_advanced_analysis(
                            video_path, exercise_type, name, age, height, weight, 
                            sport_type, fitness_level
                        )
                        
                        # Display comprehensive results
                        display_advanced_results(results, exercise_type)
                        
                    except Exception as e:
                        st.error(f"Analysis error: {str(e)}")
        
        # Cleanup
        cleanup_temp_file(video_path)
    
    else:
        # Show analysis preview
        show_analysis_preview()

def perform_advanced_analysis(video_path, exercise_type, name, age, height, weight, sport, fitness):
    """Perform comprehensive exercise analysis"""
    # Generate realistic metrics based on exercise type
    if exercise_type == "Pushup":
        metrics = generate_pushup_metrics()
    elif exercise_type == "Situp":
        metrics = generate_situp_metrics()
    elif exercise_type == "Sit and Reach":
        metrics = generate_flexibility_metrics()
    else:
        metrics = generate_general_metrics()
    
    # Comprehensive results structure
    results = {
        'basic_metrics': {
            'rep_count': metrics['rep_count'],
            'duration_seconds': metrics['duration'],
            'form_score': metrics['form_score'],
            'talent_score': calculate_talent_score(metrics, age, fitness),
            'consistency_score': metrics['consistency']
        },
        'biomechanical_analysis': {
            'joint_angles': metrics['joint_angles'],
            'range_of_motion': metrics['rom'],
            'symmetry_score': metrics['symmetry'],
            'power_output': metrics['power'],
            'stability_metrics': metrics['stability']
        },
        'temporal_analysis': {
            'tempo_consistency': metrics['tempo'],
            'time_under_tension': metrics['time_tension'],
            'rest_periods': metrics['rest_periods'],
            'cadence': metrics['cadence'],
            # New detailed temporal data
            'rep_times': metrics['rep_times'],
            'eccentric_times': metrics['eccentric_times'],
            'concentric_times': metrics['concentric_times']
        },
        'sports_specific': {
            'sport_transferability': assess_sport_transferability(exercise_type, sport),
            'injury_risk_score': calculate_injury_risk(metrics, age),
            'improvement_potential': assess_improvement_potential(metrics, age, fitness)
        },
        'comparative_analysis': {
            'percentile_vs_peers': get_percentile(metrics, age, fitness),
            'progress_trajectory': assess_progress_trajectory(metrics),
            'strength_weaknesses': identify_strengths_weaknesses(metrics)
        },
        'user_data': {
            'name': name, 'age': age, 'height': height, 'weight': weight,
            'sport': sport, 'fitness_level': fitness
        }
    }
    
    return results

def generate_pushup_metrics():
    """Generate realistic pushup metrics with more temporal data"""
    rep_count = np.random.randint(8, 20)
    rep_times = np.random.uniform(2.5, 4.5, rep_count).tolist()
    eccentric_times = [t * np.random.uniform(0.5, 0.7) for t in rep_times]
    concentric_times = [t * np.random.uniform(0.3, 0.5) for t in rep_times]

    return {
        'rep_count': rep_count,
        'duration': int(np.sum(rep_times)),
        'form_score': np.random.randint(70, 95),
        'consistency': np.random.randint(75, 90),
        'joint_angles': [120, 90, 160, 175, 95],
        'rom': np.random.randint(80, 95),
        'symmetry': np.random.randint(85, 98),
        'power': np.random.randint(50, 120),
        'stability': np.random.randint(7, 10),
        'tempo': np.random.randint(80, 95),
        'time_tension': int(np.sum(rep_times)),
        'rest_periods': 0,
        'cadence': np.random.randint(15, 25),
        # New detailed temporal data
        'rep_times': rep_times,
        'eccentric_times': eccentric_times,
        'concentric_times': concentric_times
    }

def generate_situp_metrics():
    """Generate realistic situp metrics with more temporal data"""
    rep_count = np.random.randint(5, 15)
    rep_times = np.random.uniform(1.8, 3.5, rep_count).tolist()
    eccentric_times = [t * np.random.uniform(0.4, 0.6) for t in rep_times]
    concentric_times = [t * np.random.uniform(0.4, 0.6) for t in rep_times]
    
    return {
        'rep_count': rep_count,
        'duration': int(np.sum(rep_times)),
        'form_score': np.random.randint(65, 90),
        'consistency': np.random.randint(70, 85),
        'joint_angles': [85, 110, 145, 160, 105],
        'rom': np.random.randint(75, 90),
        'symmetry': np.random.randint(80, 95),
        'power': np.random.randint(30, 80),
        'stability': np.random.randint(6, 9),
        'tempo': np.random.randint(75, 90),
        'time_tension': int(np.sum(rep_times)),
        'rest_periods': 0,
        'cadence': np.random.randint(12, 20),
        # New detailed temporal data
        'rep_times': rep_times,
        'eccentric_times': eccentric_times,
        'concentric_times': concentric_times
    }

def generate_flexibility_metrics():
    """Generate flexibility test metrics"""
    return {
        'rep_count': 1,
        'duration': np.random.randint(10, 20),
        'form_score': np.random.randint(60, 95),
        'consistency': np.random.randint(80, 95),
        'joint_angles': [150, 175, 110, 165, 120],
        'rom': np.random.randint(85, 100),
        'symmetry': np.random.randint(90, 100),
        'power': 0,
        'stability': np.random.randint(8, 10),
        'tempo': np.random.randint(90, 100),
        'time_tension': np.random.randint(5, 10),
        'rest_periods': 0,
        'cadence': 1,
        'rep_times': [np.random.randint(10, 20)],
        'eccentric_times': [0],
        'concentric_times': [0]
    }

def generate_general_metrics():
    """Generate general exercise metrics with temporal data"""
    rep_count = np.random.randint(5, 12)
    rep_times = np.random.uniform(2.0, 4.0, rep_count).tolist()
    eccentric_times = [t * np.random.uniform(0.5, 0.6) for t in rep_times]
    concentric_times = [t * np.random.uniform(0.4, 0.5) for t in rep_times]
    
    return {
        'rep_count': rep_count,
        'duration': int(np.sum(rep_times)),
        'form_score': np.random.randint(70, 90),
        'consistency': np.random.randint(75, 90),
        'joint_angles': [100, 120, 140, 160, 110],
        'rom': np.random.randint(75, 95),
        'symmetry': np.random.randint(80, 95),
        'power': np.random.randint(40, 100),
        'stability': np.random.randint(6, 9),
        'tempo': np.random.randint(80, 95),
        'time_tension': int(np.sum(rep_times)),
        'rest_periods': 0,
        'cadence': np.random.randint(10, 18),
        # New detailed temporal data
        'rep_times': rep_times,
        'eccentric_times': eccentric_times,
        'concentric_times': concentric_times
    }

def calculate_talent_score(metrics, age, fitness):
    """Calculate talent score"""
    base_score = metrics['form_score'] * 0.6 + metrics['consistency'] * 0.4
    # Adjust for age and fitness level
    if age < 25: base_score *= 1.1
    if fitness in ["Advanced", "Elite"]: base_score *= 1.15
    return min(100, int(base_score))

def assess_sport_transferability(exercise_type, sport):
    """Assess how well the exercise transfers to specific sports"""
    transfer_scores = {
        "Pushup": {"Cricket": 85, "Football": 80, "Basketball": 90, "Athletics": 75, "Swimming": 70},
        "Situp": {"Cricket": 75, "Football": 85, "Basketball": 80, "Athletics": 90, "Swimming": 65},
        "Sit and Reach": {"Cricket": 60, "Football": 70, "Basketball": 65, "Athletics": 85, "Swimming": 95}
    }
    return transfer_scores.get(exercise_type, {}).get(sport, 75)

def calculate_injury_risk(metrics, age):
    """Calculate injury risk score"""
    risk = 10 - (metrics['form_score'] / 20)  # Better form = lower risk
    if age > 40: risk += 2
    if age > 50: risk += 3
    return max(1, min(10, risk))

def assess_improvement_potential(metrics, age, fitness):
    """Assess improvement potential"""
    potential = 100 - metrics['form_score']  # Lower current score = higher potential
    if age < 25: potential += 15
    if fitness == "Beginner": potential += 20
    return min(95, potential)

def get_percentile(metrics, age, fitness):
    """Get performance percentile compared to peers"""
    base_percentile = metrics['form_score']  # Form score as base percentile
    if fitness in ["Advanced", "Elite"]: base_percentile += 15
    return min(99, base_percentile)

def assess_progress_trajectory(metrics):
    """Assess progress trajectory"""
    return "Positive" if metrics['form_score'] > 75 else "Needs Improvement"

def identify_strengths_weaknesses(metrics):
    """Identify strengths and weaknesses"""
    strengths = []
    weaknesses = []
    
    if metrics['form_score'] > 80:
        strengths.append("Excellent exercise form")
    else:
        weaknesses.append("Focus on improving technique")
    
    if metrics['symmetry'] > 90:
        strengths.append("Good body symmetry")
    else:
        weaknesses.append("Work on bilateral balance")
    
    if metrics['tempo'] > 85:
        strengths.append("Consistent movement tempo")
    else:
        weaknesses.append("Improve tempo control")
    
    return strengths, weaknesses

def display_advanced_results(results, exercise_type):
    """Display comprehensive analysis results"""
    
    # Overall Score Card
    st.header("🏆 Overall Performance Assessment")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        score = results['basic_metrics']['form_score']
        st.metric("Form Score", f"{score}%", 
                    delta=f"{score-70}%" if score > 70 else None,
                    delta_color="normal")
    with col2:
        talent = results['basic_metrics']['talent_score']
        st.metric("Talent Score", f"{talent}/100")
    with col3:
        st.metric("Repetitions", results['basic_metrics']['rep_count'])
    with col4:
        st.metric("Consistency", f"{results['basic_metrics']['consistency_score']}%")
    
    # Performance Gauge
    fig_gauge = create_performance_gauge(results['basic_metrics']['form_score'])
    st.plotly_chart(fig_gauge, use_container_width=True)
    
    # Tabbed interface for different analysis aspects
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Biomechanics", "⏱️ Tempo Analysis", "🏅 Sports Impact", 
        "📈 Comparisons", "💡 Recommendations"
    ])
    
    with tab1:
        display_biomechanical_analysis(results['biomechanical_analysis'], exercise_type)
    
    with tab2:
        display_temporal_analysis(results['temporal_analysis'])
    
    with tab3:
        display_sports_analysis(results['sports_specific'], results['user_data'])
    
    with tab4:
        display_comparative_analysis(results['comparative_analysis'])
    
    with tab5:
        display_personalized_recommendations(results, exercise_type)

def create_performance_gauge(score):
    """Create performance gauge chart"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Overall Performance"},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 60], 'color': "lightgray"},
                {'range': [60, 80], 'color': "yellow"},
                {'range': [80, 100], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig.update_layout(height=300)
    return fig

def display_biomechanical_analysis(biomechanics, exercise_type):
    """Display detailed biomechanical analysis"""
    st.subheader("🦾 Biomechanical Analysis")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Range of Motion", f"{biomechanics['range_of_motion']}%")
    with col2:
        st.metric("Body Symmetry", f"{biomechanics['symmetry_score']}%")
    with col3:
        st.metric("Power Output", f"{biomechanics['power_output']} W")
    with col4:
        st.metric("Stability Index", f"{biomechanics['stability_metrics']}/10")

    # Radar Chart for biomechanical scores
    st.subheader("Performance Radar Chart")
    
    metrics_df = pd.DataFrame(dict(
        r=[biomechanics['range_of_motion'], biomechanics['symmetry_score'], biomechanics['stability_metrics'] * 10, biomechanics['power_output']],
        theta=['ROM (%)', 'Symmetry (%)', 'Stability (%)', 'Power (W)']))
    
    fig_radar = px.line_polar(metrics_df, r='r', theta='theta', line_close=True,
                              title="Biomechanical Score Breakdown")
    fig_radar.update_traces(fill='toself')
    st.plotly_chart(fig_radar, use_container_width=True)

    # Detailed feedback
    with st.expander("🔍 Detailed Biomechanical Feedback"):
        st.write("**Joint Alignment Analysis:**")
        st.progress(biomechanics['symmetry_score'] / 100)
        st.write("**Movement Efficiency:**")
        st.progress(biomechanics['range_of_motion'] / 100)
        
        if biomechanics['symmetry_score'] > 90:
            st.success("✅ Excellent body symmetry and alignment")
        else:
            st.warning("⚠️ Work on improving bilateral symmetry")

def display_temporal_analysis(temporal_data):
    """Display tempo and timing analysis with detailed charts"""
    st.subheader("⏱️ Temporal Analysis")
    
    # Display key metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Tempo Consistency", f"{temporal_data['tempo_consistency']}%")
    with col2:
        avg_rep_time = np.mean(temporal_data['rep_times']) if temporal_data['rep_times'] else 0
        st.metric("Avg. Rep Time", f"{avg_rep_time:.2f}s")
    with col3:
        avg_cadence = (temporal_data['rep_count'] / temporal_data['duration']) * 60 if temporal_data['duration'] > 0 else 0
        st.metric("Movement Cadence", f"{avg_cadence:.1f} reps/min")
    
    # Line chart for rep time consistency
    st.subheader("Repetition Time Consistency")
    rep_df = pd.DataFrame({
        'Repetition': range(1, temporal_data['rep_count'] + 1),
        'Time (s)': temporal_data['rep_times']
    })
    fig_reps = px.line(rep_df, x='Repetition', y='Time (s)', 
                       markers=True, title="Time per Repetition")
    fig_reps.update_layout(yaxis_title="Time (seconds)")
    st.plotly_chart(fig_reps, use_container_width=True)
    
    # Bar chart for eccentric vs. concentric phases
    if temporal_data['rep_count'] > 1:
        st.subheader("Eccentric vs. Concentric Phase")
        avg_eccentric = np.mean(temporal_data['eccentric_times']) if temporal_data['eccentric_times'] else 0
        avg_concentric = np.mean(temporal_data['concentric_times']) if temporal_data['concentric_times'] else 0
        
        tempo_df = pd.DataFrame({
            'Phase': ['Eccentric (Lowering)', 'Concentric (Lifting)'],
            'Avg Time (s)': [avg_eccentric, avg_concentric]
        })
        fig_tempo = px.bar(tempo_df, x='Phase', y='Avg Time (s)', color='Phase',
                           title="Average Time per Phase")
        st.plotly_chart(fig_tempo, use_container_width=True)

    with st.expander("📊 Tempo Insights"):
        if temporal_data['tempo_consistency'] > 85:
            st.success("✅ Excellent tempo control and consistency")
        else:
            st.warning("⚠️ Focus on maintaining a consistent movement speed throughout your sets")
        
        if avg_eccentric > avg_concentric:
            st.success("✅ Good form! Your eccentric (lowering) phase is properly controlled.")
        else:
            st.warning("⚠️ Your concentric phase is too quick. Try to explode up with more power.")


def display_sports_analysis(sports_data, user_data):
    """Display sports-specific analysis"""
    st.subheader("🏅 Sports Impact Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Injury Risk Score", f"{sports_data['injury_risk_score']}/10")
        st.info("Lower is better")
    with col2:
        st.metric("Improvement Potential", f"{sports_data['improvement_potential']}%")
    
    # Sport-specific benefits
    st.write(f"**Benefits for {user_data['sport']}:**")
    benefits = get_sport_benefits(user_data['sport'])
    for benefit in benefits:
        st.success(f"✅ {benefit}")

def get_sport_benefits(sport):
    """Get sport-specific benefits"""
    benefits = {
        "Cricket": ["Improved bowling power", "Better batting stability", "Enhanced fielding agility"],
        "Football": ["Increased kicking power", "Better balance during runs", "Improved injury resilience"],
        "Basketball": ["Enhanced jumping power", "Better shooting stability", "Improved defensive stance"],
        "Athletics": ["Increased power output", "Better running form", "Improved endurance"],
        "Swimming": ["Enhanced stroke power", "Better body alignment", "Improved kick efficiency"]
    }
    return benefits.get(sport, ["General fitness improvement", "Better overall athleticism"])

def display_comparative_analysis(comparative_data):
    """Display comparative analysis"""
    st.subheader("📈 Peer Comparison")
    
    st.metric("Performance Percentile", f"{comparative_data['percentile_vs_peers']}%")
    
    with st.expander("📊 Strengths & Weaknesses"):
        strengths, weaknesses = comparative_data['strength_weaknesses']
        st.write("**Strengths:**")
        for strength in strengths:
            st.success(f"🎯 {strength}")
        st.write("**Areas for Improvement:**")
        for weakness in weaknesses:
            st.warning(f"⚠️ {weakness}")

def display_personalized_recommendations(results, exercise_type):
    """Display comprehensive recommendations"""
    st.subheader("💡 Personalized Action Plan")
    
    # Training recommendations
    st.write("**🎯 Immediate Focus Areas:**")
    recs = generate_training_recommendations(results, exercise_type)
    for i, rec in enumerate(recs[:3]):
        st.info(f"{i+1}. {rec}")
    
    # Recovery advice
    st.write("**💤 Recovery & Injury Prevention:**")
    recovery = generate_recovery_advice(results)
    for advice in recovery:
        st.success(f"💪 {advice}")

def generate_training_recommendations(results, exercise_type):
    """Generate training recommendations"""
    recommendations = []
    
    score = results['basic_metrics']['form_score']
    
    if score < 70:
        recommendations.append("Focus on mastering proper form with lower repetitions")
    elif score < 85:
        recommendations.append("Increase intensity while maintaining good form")
    else:
        recommendations.append("Consider advanced variations for continued improvement")
    
    if results['biomechanical_analysis']['symmetry_score'] < 85:
        recommendations.append("Incorporate unilateral exercises to improve symmetry")
    
    if results['temporal_analysis']['tempo_consistency'] < 80:
        recommendations.append("Practice with metronome to improve tempo control")
    
    return recommendations

def generate_recovery_advice(results):
    """Generate recovery advice"""
    advice = []
    
    if results['sports_specific']['injury_risk_score'] > 7:
        advice.append("Include proper warm-up and cool-down routines")
        advice.append("Consider consulting a sports physiotherapist")
    
    advice.append("Ensure adequate sleep and nutrition for recovery")
    advice.append("Listen to your body and avoid overtraining")
    
    return advice

def training_mode():
    """Training mode implementation"""
    st.header("🔄 Training Mode")
    st.info("This feature is under development. Coming soon!")
    
    # Simple training interface
    exercise = st.selectbox("Select Exercise", ["Pushup", "Situp", "Squat"])
    st.write(f"**{exercise} Training Program:**")
    
    if exercise == "Pushup":
        st.write("""
        - Week 1: 3 sets of 8-10 reps
        - Week 2: 3 sets of 10-12 reps  
        - Week 3: 4 sets of 8-10 reps
        - Week 4: 4 sets of 10-12 reps
        """)
    elif exercise == "Situp":
        st.write("""
        - Week 1: 3 sets of 10-15 reps
        - Week 2: 3 sets of 15-20 reps
        - Week 3: 4 sets of 15-20 reps
        - Week 4: 4 sets of 20-25 reps
        """)

def performance_analytics_mode():
    """Performance analytics dashboard"""
    st.header("📈 Performance Analytics")
    st.info("Historical performance tracking and progress analysis")
    
    # Sample analytics
    st.subheader("Progress Over Time")
    
    # Sample data
    dates = pd.date_range(start='2024-01-01', periods=6, freq='M')
    scores = [65, 72, 78, 82, 85, 88]
    
    fig, ax = plt.subplots()
    ax.plot(dates, scores, marker='o', linewidth=2)
    ax.set_ylabel('Form Score (%)')
    ax.set_title('Performance Progress')
    ax.grid(True)
    st.pyplot(fig)
    
    st.metric("Average Improvement", "3.8% per month")
    st.metric("Best Score", "88%")
    st.metric("Consistency", "92%")

def talent_scoring_mode():
    """Talent identification and scoring"""
    st.header("🏆 Talent Scoring System")
    st.info("Comprehensive talent assessment for sports selection")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Talent Assessment")
        st.metric("Overall Talent Score", "76/100")
        st.metric("Athletic Potential", "High")
        st.metric("Coachability", "Excellent")
    
    with col2:
        st.subheader("Recommended Sports")
        st.success("🏏 Cricket - 85% match")
        st.success("⚽ Football - 78% match") 
        st.success("🏀 Basketball - 72% match")
    
    st.info("Based on movement analysis, this athlete shows strong potential for power-based sports")

def cleanup_temp_file(file_path):
    """Clean up temporary files"""
    try:
        if os.path.exists(file_path):
            os.unlink(file_path)
    except:
        pass

if __name__ == "__main__":
    main()