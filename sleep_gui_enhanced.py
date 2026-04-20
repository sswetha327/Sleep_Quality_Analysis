import tkinter as tk
from tkinter import ttk, messagebox, font
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import seaborn as sns
from datetime import datetime
import json
import os
from sleep_model import SleepQualityPredictor
import math

class ModernSleepQualityGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Sleep Quality Predictor")
        self.root.geometry("1400x900")
        self.root.configure(bg='#0f1419')
        
        # Modern color scheme
        self.colors = {
            'bg': '#0f1419',
            'card': '#1a1f2e',
            'accent': '#5865f2',
            'accent_hover': '#4752c4',
            'success': '#43b581',
            'warning': '#faa61a',
            'danger': '#f04747',
            'text_primary': '#ffffff',
            'text_secondary': '#b9bbbe',
            'border': '#40444b',
            'input_bg': '#2c2f33',
            'good_sleep': '#43b581',
            'avg_sleep': '#faa61a',
            'poor_sleep': '#f04747'
        }
        
        # Initialize predictor
        self.predictor = SleepQualityPredictor()
        self.load_or_train_model()
        
        # History storage
        self.history_file = "sleep_history.json"
        self.load_history()
        
        # Setup GUI
        self.setup_fonts()
        self.create_widgets()
        
    def setup_fonts(self):
        """Setup modern fonts"""
        self.fonts = {
            'title': font.Font(family="Helvetica Neue", size=28, weight="bold"),
            'subtitle': font.Font(family="Helvetica Neue", size=16, weight="normal"),
            'section': font.Font(family="Helvetica Neue", size=14, weight="bold"),
            'label': font.Font(family="Helvetica Neue", size=12, weight="normal"),
            'button': font.Font(family="Helvetica Neue", size=12, weight="bold"),
            'result': font.Font(family="Helvetica Neue", size=18, weight="bold")
        }
        
    def load_or_train_model(self):
        """Load existing model or train a new one"""
        try:
            self.predictor.load_model('sleep_quality_model.pkl')
        except:
            try:
                if os.path.exists('sleep_quality_dataset.csv'):
                    df = pd.read_csv('sleep_quality_dataset.csv')
                    X, y = self.predictor.preprocess_data(df)
                    self.predictor.train_models(X, y)
                    self.predictor.save_model()
                else:
                    from sleep_data_generator import generate_sleep_dataset
                    df = generate_sleep_dataset(1000)
                    df.to_csv('sleep_quality_dataset.csv', index=False)
                    X, y = self.predictor.preprocess_data(df)
                    self.predictor.train_models(X, y)
                    self.predictor.save_model()
            except Exception as e:
                messagebox.showerror("Model Error", f"Failed to load/train model: {str(e)}")
    
    def create_widgets(self):
        """Create all GUI widgets with modern design"""
        # Main container with padding
        main_container = tk.Frame(self.root, bg=self.colors['bg'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Header
        self.create_header(main_container)
        
        # Main content area
        content_frame = tk.Frame(main_container, bg=self.colors['bg'])
        content_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        
        # Left panel - Input form
        self.create_modern_input_panel(content_frame)
        
        # Right panel - Results
        self.create_modern_results_panel(content_frame)
        
        # Bottom panel - Visualizations
        self.create_modern_visualization_panel(main_container)
        
    def create_header(self, parent):
        """Create modern header"""
        header_frame = tk.Frame(parent, bg=self.colors['bg'])
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Title with gradient effect
        title_label = tk.Label(
            header_frame, 
            text="Sleep Quality Predictor", 
            font=self.fonts['title'],
            fg=self.colors['text_primary'],
            bg=self.colors['bg']
        )
        title_label.pack(side=tk.LEFT)
        
        # Subtitle
        subtitle_label = tk.Label(
            header_frame, 
            text="Track and improve your sleep with AI-powered insights", 
            font=self.fonts['subtitle'],
            fg=self.colors['text_secondary'],
            bg=self.colors['bg']
        )
        subtitle_label.pack(side=tk.LEFT, padx=(20, 0))
        
    def create_modern_input_panel(self, parent):
        """Create modern input panel"""
        # Card container
        card_frame = tk.Frame(parent, bg=self.colors['card'], relief=tk.RAISED, bd=1)
        card_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Card header
        header_frame = tk.Frame(card_frame, bg=self.colors['accent'], height=50)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        header_label = tk.Label(
            header_frame,
            text="Input Your Sleep Data",
            font=self.fonts['section'],
            fg=self.colors['text_primary'],
            bg=self.colors['accent']
        )
        header_label.pack(expand=True)
        
        # Content container with scroll
        content_frame = tk.Frame(card_frame, bg=self.colors['card'])
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Create a canvas with scrollbar for the input form
        canvas = tk.Canvas(content_frame, bg=self.colors['card'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(content_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.colors['card'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Input variables
        self.input_vars = {}
        
        # Create input rows using pack instead of grid
        input_container = tk.Frame(scrollable_frame, bg=self.colors['card'])
        input_container.pack(fill=tk.BOTH, expand=True)
        
        # Create slider inputs
        inputs_config = [
            ("sleep_duration", "Sleep Duration (hours)", 0, 12, 7.0, "hours"),
            ("exercise_duration", "Exercise Duration (minutes)", 0, 180, 30, "min"),
            ("screen_time", "Screen Time Before Bed (minutes)", 0, 240, 30, "min"),
            ("stress_level", "Stress Level (0-10)", 0, 10, 5, "/10"),
        ]
        
        for i, (var_name, label, min_val, max_val, default, unit) in enumerate(inputs_config):
            self.create_slider_input(input_container, var_name, label, min_val, max_val, default, unit)
        
        # Dropdown inputs
        dropdown_config = [
            ("bedtime_hour", "Bedtime", list(range(0, 24)), 23),
            ("wakeup_hour", "Wake-up Time", list(range(0, 24)), 7),
        ]
        
        for var_name, label, options, default in dropdown_config:
            self.create_dropdown_input(input_container, var_name, label, options, default)
        
        # Select inputs
        select_config = [
            ("caffeine_intake", "Caffeine Intake", ["None", "Low", "Moderate", "High"], "Low"),
            ("mood", "Mood Before Sleep", ["Happy", "Neutral", "Sad", "Anxious"], "Neutral"),
        ]
        
        for var_name, label, options, default in select_config:
            self.create_select_input(input_container, var_name, label, options, default)
        
        # Radio button for interruptions
        self.create_radio_input(input_container, "interruptions", "Sleep Interruptions")
        
        # Action buttons
        self.create_action_buttons(input_container)
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
    def create_slider_input(self, parent, var_name, label, min_val, max_val, default, unit):
        """Create modern slider input"""
        # Container for this input
        input_container = tk.Frame(parent, bg=self.colors['card'])
        input_container.pack(fill=tk.X, pady=(15, 10))
        
        # Label
        label_frame = tk.Frame(input_container, bg=self.colors['card'])
        label_frame.pack(fill=tk.X, pady=(0, 5))
        
        tk.Label(
            label_frame,
            text=label,
            font=self.fonts['label'],
            fg=self.colors['text_primary'],
            bg=self.colors['card']
        ).pack(side=tk.LEFT)
        
        # Value display
        self.input_vars[var_name] = tk.DoubleVar(value=default)
        value_label = tk.Label(
            label_frame,
            text=f"{default:.1f} {unit}",
            font=self.fonts['label'],
            fg=self.colors['accent'],
            bg=self.colors['card']
        )
        value_label.pack(side=tk.RIGHT)
        
        # Modern slider
        slider_frame = tk.Frame(input_container, bg=self.colors['card'])
        slider_frame.pack(fill=tk.X, pady=(0, 10))
        
        slider = ttk.Scale(
            slider_frame,
            from_=min_val,
            to=max_val,
            variable=self.input_vars[var_name],
            orient=tk.HORIZONTAL,
            length=400,
            command=lambda v: self.update_slider_value(var_name, v, value_label, unit)
        )
        slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Style slider
        style = ttk.Style()
        style.configure(
            "Modern.Horizontal.TScale",
            background=self.colors['card'],
            troughcolor=self.colors['input_bg'],
            bordercolor=self.colors['border'],
            lightcolor=self.colors['accent'],
            darkcolor=self.colors['accent']
        )
        slider.configure(style="Modern.Horizontal.TScale")
        
    def create_dropdown_input(self, parent, var_name, label, options, default):
        """Create modern dropdown input"""
        # Container for this input
        input_container = tk.Frame(parent, bg=self.colors['card'])
        input_container.pack(fill=tk.X, pady=(15, 10))
        
        # Label
        label_frame = tk.Frame(input_container, bg=self.colors['card'])
        label_frame.pack(fill=tk.X, pady=(0, 5))
        
        tk.Label(
            label_frame,
            text=label,
            font=self.fonts['label'],
            fg=self.colors['text_primary'],
            bg=self.colors['card']
        ).pack(side=tk.LEFT)
        
        # Dropdown
        self.input_vars[var_name] = tk.StringVar(value=default)
        combo = ttk.Combobox(
            label_frame,
            textvariable=self.input_vars[var_name],
            values=[f"{h:02d}:00" for h in options],
            state="readonly",
            width=15,
            font=self.fonts['label']
        )
        combo.pack(side=tk.RIGHT)
        
        # Style combobox
        style = ttk.Style()
        style.configure(
            "Modern.TCombobox",
            fieldbackground=self.colors['input_bg'],
            background=self.colors['input_bg'],
            foreground=self.colors['text_primary'],
            bordercolor=self.colors['border'],
            arrowcolor=self.colors['accent']
        )
        combo.configure(style="Modern.TCombobox")
        
    def create_select_input(self, parent, var_name, label, options, default):
        """Create modern select input"""
        # Container for this input
        input_container = tk.Frame(parent, bg=self.colors['card'])
        input_container.pack(fill=tk.X, pady=(15, 10))
        
        # Label
        label_frame = tk.Frame(input_container, bg=self.colors['card'])
        label_frame.pack(fill=tk.X, pady=(0, 5))
        
        tk.Label(
            label_frame,
            text=label,
            font=self.fonts['label'],
            fg=self.colors['text_primary'],
            bg=self.colors['card']
        ).pack(side=tk.LEFT)
        
        # Dropdown
        self.input_vars[var_name] = tk.StringVar(value=default)
        combo = ttk.Combobox(
            label_frame,
            textvariable=self.input_vars[var_name],
            values=options,
            state="readonly",
            width=15,
            font=self.fonts['label']
        )
        combo.pack(side=tk.RIGHT)
        combo.configure(style="Modern.TCombobox")
    
    def create_radio_input(self, parent, var_name, label):
        """Create modern radio input"""
        # Container for this input
        input_container = tk.Frame(parent, bg=self.colors['card'])
        input_container.pack(fill=tk.X, pady=(15, 10))
        
        # Label
        label_frame = tk.Frame(input_container, bg=self.colors['card'])
        label_frame.pack(fill=tk.X, pady=(0, 5))
        
        tk.Label(
            label_frame,
            text=label,
            font=self.fonts['label'],
            fg=self.colors['text_primary'],
            bg=self.colors['card']
        ).pack(side=tk.LEFT)
        
        # Radio buttons
        radio_frame = tk.Frame(label_frame, bg=self.colors['card'])
        radio_frame.pack(side=tk.RIGHT)
        
        self.input_vars[var_name] = tk.StringVar(value="No")
        
        for option in ["Yes", "No"]:
            rb = tk.Radiobutton(
                radio_frame,
                text=option,
                variable=self.input_vars[var_name],
                value=option,
                font=self.fonts['label'],
                fg=self.colors['text_primary'],
                bg=self.colors['card'],
                selectcolor=self.colors['accent'],
                activebackground=self.colors['card'],
                activeforeground=self.colors['text_primary']
            )
            rb.pack(side=tk.LEFT, padx=10)
    
    def create_action_buttons(self, parent):
        """Create modern action buttons"""
        button_frame = tk.Frame(parent, bg=self.colors['card'])
        button_frame.pack(fill=tk.X, pady=(20, 0))
        
        # Predict button
        self.predict_btn = tk.Button(
            button_frame,
            text="Predict Sleep Quality",
            font=self.fonts['button'],
            fg=self.colors['text_primary'],
            bg=self.colors['accent'],
            activebackground=self.colors['accent_hover'],
            activeforeground=self.colors['text_primary'],
            relief=tk.FLAT,
            padx=20,
            pady=12,
            cursor="hand2",
            command=self.predict_sleep_quality
        )
        self.predict_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # Reset button
        reset_btn = tk.Button(
            button_frame,
            text="Reset",
            font=self.fonts['button'],
            fg=self.colors['text_primary'],
            bg=self.colors['input_bg'],
            activebackground=self.colors['border'],
            activeforeground=self.colors['text_primary'],
            relief=tk.FLAT,
            padx=20,
            pady=12,
            cursor="hand2",
            command=self.reset_inputs
        )
        reset_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # History button
        history_btn = tk.Button(
            button_frame,
            text="View History",
            font=self.fonts['button'],
            fg=self.colors['text_primary'],
            bg=self.colors['input_bg'],
            activebackground=self.colors['border'],
            activeforeground=self.colors['text_primary'],
            relief=tk.FLAT,
            padx=20,
            pady=12,
            cursor="hand2",
            command=self.show_history
        )
        history_btn.pack(side=tk.LEFT)
        
    def create_modern_results_panel(self, parent):
        """Create modern results panel"""
        # Card container
        card_frame = tk.Frame(parent, bg=self.colors['card'], relief=tk.RAISED, bd=1)
        card_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # Card header
        header_frame = tk.Frame(card_frame, bg=self.colors['accent'], height=50)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        header_label = tk.Label(
            header_frame,
            text="Results & Insights",
            font=self.fonts['section'],
            fg=self.colors['text_primary'],
            bg=self.colors['accent']
        )
        header_label.pack(expand=True)
        
        # Content container
        content_frame = tk.Frame(card_frame, bg=self.colors['card'])
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Result display
        self.result_frame = tk.Frame(content_frame, bg=self.colors['card'])
        self.result_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.result_label = tk.Label(
            self.result_frame,
            text="Enter your data and click 'Predict'",
            font=self.fonts['result'],
            fg=self.colors['text_secondary'],
            bg=self.colors['card']
        )
        self.result_label.pack(pady=10)
        
        # Confidence bars container
        confidence_container = tk.Frame(content_frame, bg=self.colors['card'])
        confidence_container.pack(fill=tk.X, pady=(0, 20))
        
        tk.Label(
            confidence_container,
            text="Confidence Scores",
            font=self.fonts['section'],
            fg=self.colors['text_primary'],
            bg=self.colors['card']
        ).pack(anchor=tk.W, pady=(0, 10))
        
        self.confidence_frame = tk.Frame(confidence_container, bg=self.colors['card'])
        self.confidence_frame.pack(fill=tk.X)
        
        self.confidence_labels = {}
        self.confidence_bars = {}
        
        qualities = ['Poor', 'Average', 'Good']
        colors = [self.colors['poor_sleep'], self.colors['avg_sleep'], self.colors['good_sleep']]
        
        for quality, color in zip(qualities, colors):
            # Container for this confidence bar
            bar_container = tk.Frame(self.confidence_frame, bg=self.colors['card'])
            bar_container.pack(fill=tk.X, pady=5)
            
            # Label
            label = tk.Label(
                bar_container,
                text=quality,
                font=self.fonts['label'],
                fg=self.colors['text_secondary'],
                bg=self.colors['card'],
                width=8,
                anchor=tk.W
            )
            label.pack(side=tk.LEFT)
            
            # Progress bar container
            progress_container = tk.Frame(bar_container, bg=self.colors['card'])
            progress_container.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))
            
            # Background bar
            bg_bar = tk.Frame(progress_container, bg=self.colors['input_bg'], height=20)
            bg_bar.pack(fill=tk.X, expand=True)
            
            # Progress bar
            bar = tk.Frame(bg_bar, bg=color, height=20, width=0)
            bar.pack(side=tk.LEFT, fill=tk.Y)
            
            # Percentage label
            percent_label = tk.Label(
                bar_container,
                text="0%",
                font=self.fonts['label'],
                fg=self.colors['text_secondary'],
                bg=self.colors['card'],
                width=5
            )
            percent_label.pack(side=tk.RIGHT, padx=(10, 0))
            
            self.confidence_labels[quality] = percent_label
            self.confidence_bars[quality] = bar
        
        # Recommendations
        self.recommend_frame = tk.Frame(content_frame, bg=self.colors['card'])
        self.recommend_frame.pack(fill=tk.BOTH, expand=True)
        
        rec_header = tk.Label(
            self.recommend_frame,
            text="Personalized Recommendations",
            font=self.fonts['section'],
            fg=self.colors['text_primary'],
            bg=self.colors['card']
        )
        rec_header.pack(anchor=tk.W, pady=(0, 10))
        
        # Recommendations text area
        self.recommend_text = tk.Text(
            self.recommend_frame,
            height=12,
            wrap=tk.WORD,
            font=self.fonts['label'],
            fg=self.colors['text_primary'],
            bg=self.colors['input_bg'],
            relief=tk.FLAT,
            padx=15,
            pady=15
        )
        self.recommend_text.pack(fill=tk.BOTH, expand=True)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(self.recommend_text)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.recommend_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.recommend_text.yview)
        
    def create_modern_visualization_panel(self, parent):
        """Create modern visualization panel"""
        # Card container
        card_frame = tk.Frame(parent, bg=self.colors['card'], relief=tk.RAISED, bd=1)
        card_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        
        # Card header
        header_frame = tk.Frame(card_frame, bg=self.colors['accent'], height=50)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        header_label = tk.Label(
            header_frame,
            text="Sleep Quality Trends",
            font=self.fonts['section'],
            fg=self.colors['text_primary'],
            bg=self.colors['accent']
        )
        header_label.pack(expand=True)
        
        # Content container
        content_frame = tk.Frame(card_frame, bg=self.colors['card'])
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Create matplotlib figure with dark theme
        plt.style.use('dark_background')
        self.fig = Figure(figsize=(14, 3), dpi=80, facecolor=self.colors['card'])
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=content_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initial empty plot
        self.update_visualization()
        
    def update_slider_value(self, var_name, value, label, unit):
        """Update slider value display"""
        val = float(value)
        if var_name in ['sleep_duration']:
            label.config(text=f"{val:.1f} {unit}")
        else:
            label.config(text=f"{int(val)} {unit}")
        
    def get_input_data(self):
        """Get input data from form"""
        mood_map = {"Happy": 0, "Neutral": 1, "Sad": 2, "Anxious": 3}
        caffeine_map = {"None": 0, "Low": 1, "Moderate": 2, "High": 3}
        
        # Parse time values
        bedtime_str = self.input_vars['bedtime_hour'].get()
        wakeup_str = self.input_vars['wakeup_hour'].get()
        
        bedtime_hour = int(bedtime_str.split(':')[0])
        wakeup_hour = int(wakeup_str.split(':')[0])
        
        return {
            'sleep_duration': self.input_vars['sleep_duration'].get(),
            'bedtime_hour': bedtime_hour,
            'wakeup_hour': wakeup_hour,
            'caffeine_intake': caffeine_map[self.input_vars['caffeine_intake'].get()],
            'exercise_duration': int(self.input_vars['exercise_duration'].get()),
            'screen_time': int(self.input_vars['screen_time'].get()),
            'stress_level': int(self.input_vars['stress_level'].get()),
            'mood': mood_map[self.input_vars['mood'].get()],
            'interruptions': 1 if self.input_vars['interruptions'].get() == "Yes" else 0
        }
    
    def predict_sleep_quality(self):
        """Predict sleep quality with modern UI updates"""
        try:
            input_data = self.get_input_data()
            predicted_quality, probabilities = self.predictor.predict_sleep_quality(input_data)
            
            # Update result label with color
            colors = {"Good": self.colors['good_sleep'], "Average": self.colors['avg_sleep'], "Poor": self.colors['poor_sleep']}
            self.result_label.config(
                text=f"Predicted Sleep Quality: {predicted_quality}", 
                fg=colors[predicted_quality]
            )
            
            # Animate confidence bars
            self.animate_confidence_bars(probabilities)
            
            # Update recommendations
            recommendations = self.get_recommendations(input_data, predicted_quality)
            self.recommend_text.delete(1.0, tk.END)
            self.recommend_text.insert(1.0, recommendations)
            
            # Save to history
            self.save_to_history(input_data, predicted_quality, probabilities)
            
            # Update visualization
            self.update_visualization()
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Error predicting sleep quality: {str(e)}")
    
    def animate_confidence_bars(self, probabilities):
        """Animate confidence bars"""
        for quality, prob in probabilities.items():
            percentage = prob * 100
            self.confidence_labels[quality].config(text=f"{percentage:.0f}%")
            
            # Animate bar width
            bar = self.confidence_bars[quality]
            target_width = int(prob * 200)  # Max width of 200 pixels
            
            # Simple animation
            current_width = 0
            step = target_width / 10
            for i in range(10):
                current_width += step
                bar.config(width=int(current_width))
                self.root.update()
                self.root.after(20)
            
            bar.config(width=target_width)
    
    def get_recommendations(self, input_data, predicted_quality):
        """Get personalized recommendations"""
        recommendations = []
        
        if input_data['screen_time'] > 60:
            recommendations.append("Reduce screen time by at least 30 minutes before bed.")
        
        if input_data['exercise_duration'] < 30:
            recommendations.append("Try to get at least 30 minutes of exercise during the day.")
        
        if input_data['caffeine_intake'] >= 2:
            recommendations.append("Consider reducing caffeine intake, especially after 2 PM.")
        
        if input_data['stress_level'] > 7:
            recommendations.append("Practice relaxation techniques like meditation or deep breathing.")
        
        if not (22 <= input_data['bedtime_hour'] <= 24 or 0 <= input_data['bedtime_hour'] <= 1):
            recommendations.append("Try to maintain a consistent bedtime between 10 PM - 12 AM.")
        
        if input_data['sleep_duration'] < 6.5:
            recommendations.append("Aim for 7-9 hours of sleep per night for optimal health.")
        
        if input_data['interruptions'] == 1:
            recommendations.append("Create a darker, quieter sleeping environment to reduce interruptions.")
        
        if predicted_quality == "Good":
            recommendations.append("Great job! Keep maintaining these healthy sleep habits.")
        elif predicted_quality == "Average":
            recommendations.append("You're doing okay, but there's room for improvement.")
        else:
            recommendations.append("Focus on the areas above to significantly improve your sleep quality.")
        
        return "\n\n".join([f"{'  ' + rec}" for rec in recommendations])
    
    def reset_inputs(self):
        """Reset all input fields"""
        self.input_vars['sleep_duration'].set(7.0)
        self.input_vars['bedtime_hour'].set("23:00")
        self.input_vars['wakeup_hour'].set("07:00")
        self.input_vars['caffeine_intake'].set("Low")
        self.input_vars['exercise_duration'].set(30)
        self.input_vars['screen_time'].set(30)
        self.input_vars['stress_level'].set(5)
        self.input_vars['mood'].set("Neutral")
        self.input_vars['interruptions'].set("No")
        
        # Clear results
        self.result_label.config(text="Enter your data and click 'Predict'", fg=self.colors['text_secondary'])
        self.recommend_text.delete(1.0, tk.END)
        
        # Reset confidence bars
        for quality in ['Poor', 'Average', 'Good']:
            self.confidence_labels[quality].config(text="0%")
            self.confidence_bars[quality].config(width=0)
    
    def save_to_history(self, input_data, predicted_quality, probabilities):
        """Save prediction to history"""
        history_entry = {
            'timestamp': datetime.now().isoformat(),
            'input_data': input_data,
            'predicted_quality': predicted_quality,
            'probabilities': probabilities
        }
        
        self.history.append(history_entry)
        
        if len(self.history) > 50:
            self.history = self.history[-50:]
        
        try:
            with open(self.history_file, 'w') as f:
                json.dump(self.history, f, indent=2)
        except Exception as e:
            print(f"Error saving history: {e}")
    
    def load_history(self):
        """Load prediction history"""
        try:
            if os.path.exists(self.history_file):
                with open(self.history_file, 'r') as f:
                    self.history = json.load(f)
            else:
                self.history = []
        except:
            self.history = []
    
    def show_history(self):
        """Show prediction history in modern window"""
        history_window = tk.Toplevel(self.root)
        history_window.title("Sleep Quality History")
        history_window.geometry("900x600")
        history_window.configure(bg=self.colors['bg'])
        
        # Header
        header_frame = tk.Frame(history_window, bg=self.colors['accent'], height=60)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        header_label = tk.Label(
            header_frame,
            text="Sleep Quality History",
            font=self.fonts['title'],
            fg=self.colors['text_primary'],
            bg=self.colors['accent']
        )
        header_label.pack(expand=True)
        
        # Content
        content_frame = tk.Frame(history_window, bg=self.colors['card'])
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Create modern table
        columns = ('Date', 'Quality', 'Duration', 'Exercise', 'Screen Time', 'Stress')
        
        # Table header
        header_row = tk.Frame(content_frame, bg=self.colors['accent'])
        header_row.pack(fill=tk.X, pady=(0, 10))
        
        for i, col in enumerate(columns):
            label = tk.Label(
                header_row,
                text=col,
                font=self.fonts['label'],
                fg=self.colors['text_primary'],
                bg=self.colors['accent'],
                width=15
            )
            label.pack(side=tk.LEFT, padx=1, pady=5)
        
        # Table data
        data_frame = tk.Frame(content_frame, bg=self.colors['card'])
        data_frame.pack(fill=tk.BOTH, expand=True)
        
        # Add scrollbar
        canvas = tk.Canvas(data_frame, bg=self.colors['card'])
        scrollbar = ttk.Scrollbar(data_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.colors['card'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Add data rows
        for entry in reversed(self.history[-20:]):
            timestamp = datetime.fromisoformat(entry['timestamp'])
            date_str = timestamp.strftime("%m/%d %H:%M")
            
            row_frame = tk.Frame(scrollable_frame, bg=self.colors['input_bg'])
            row_frame.pack(fill=tk.X, pady=1)
            
            data = [
                date_str,
                entry['predicted_quality'],
                f"{entry['input_data']['sleep_duration']:.1f}h",
                f"{entry['input_data']['exercise_duration']}min",
                f"{entry['input_data']['screen_time']}min",
                f"{entry['input_data']['stress_level']}/10"
            ]
            
            for i, value in enumerate(data):
                label = tk.Label(
                    row_frame,
                    text=value,
                    font=self.fonts['label'],
                    fg=self.colors['text_primary'],
                    bg=self.colors['input_bg'],
                    width=15
                )
                label.pack(side=tk.LEFT, padx=1, pady=5)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Close button
        close_btn = tk.Button(
            history_window,
            text="Close",
            font=self.fonts['button'],
            fg=self.colors['text_primary'],
            bg=self.colors['accent'],
            activebackground=self.colors['accent_hover'],
            relief=tk.FLAT,
            padx=20,
            pady=10,
            command=history_window.destroy
        )
        close_btn.pack(pady=20)
    
    def update_visualization(self):
        """Update visualization charts with modern styling"""
        self.fig.clear()
        
        if len(self.history) > 0:
            # Create subplots
            ax1 = self.fig.add_subplot(131)
            ax2 = self.fig.add_subplot(132)
            ax3 = self.fig.add_subplot(133)
            
            # Prepare data
            recent_history = self.history[-10:]
            dates = [datetime.fromisoformat(entry['timestamp']).strftime("%m/%d") for entry in recent_history]
            qualities = [entry['predicted_quality'] for entry in recent_history]
            
            # Convert quality to numeric for plotting
            quality_map = {'Poor': 1, 'Average': 2, 'Good': 3}
            quality_scores = [quality_map[q] for q in qualities]
            
            # Plot 1: Sleep Quality Trend
            ax1.plot(range(len(dates)), quality_scores, marker='o', linewidth=3, markersize=8, 
                    color=self.colors['accent'], markerfacecolor=self.colors['good_sleep'])
            ax1.set_title('Sleep Quality Trend', fontsize=12, fontweight='bold', color=self.colors['text_primary'])
            ax1.set_xlabel('Recent Entries', color=self.colors['text_secondary'])
            ax1.set_ylabel('Quality Score', color=self.colors['text_secondary'])
            ax1.set_ylim(0.5, 3.5)
            ax1.set_yticks([1, 2, 3])
            ax1.set_yticklabels(['Poor', 'Average', 'Good'])
            ax1.grid(True, alpha=0.2)
            ax1.set_facecolor(self.colors['card'])
            
            # Plot 2: Quality Distribution
            quality_counts = pd.Series(qualities).value_counts()
            color_map = {'Good': self.colors['good_sleep'], 'Average': self.colors['avg_sleep'], 'Poor': self.colors['poor_sleep']}
            bar_colors = [color_map.get(q, self.colors['text_secondary']) for q in quality_counts.index]
            bars = ax2.bar(quality_counts.index, quality_counts.values, color=bar_colors)
            ax2.set_title('Quality Distribution', fontsize=12, fontweight='bold', color=self.colors['text_primary'])
            ax2.set_ylabel('Count', color=self.colors['text_secondary'])
            ax2.set_facecolor(self.colors['card'])
            ax2.grid(True, alpha=0.2)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom', color=self.colors['text_primary'])
            
            # Plot 3: Sleep Duration vs Quality
            durations = [entry['input_data']['sleep_duration'] for entry in recent_history]
            duration_colors = [self.colors['good_sleep'] if q == 'Good' else 
                             self.colors['avg_sleep'] if q == 'Average' else 
                             self.colors['poor_sleep'] for q in qualities]
            ax3.scatter(durations, quality_scores, c=duration_colors, s=150, alpha=0.8, edgecolors='white', linewidth=2)
            ax3.set_title('Duration vs Quality', fontsize=12, fontweight='bold', color=self.colors['text_primary'])
            ax3.set_xlabel('Sleep Duration (hours)', color=self.colors['text_secondary'])
            ax3.set_ylabel('Quality Score', color=self.colors['text_secondary'])
            ax3.set_ylim(0.5, 3.5)
            ax3.set_yticks([1, 2, 3])
            ax3.set_yticklabels(['Poor', 'Average', 'Good'])
            ax3.grid(True, alpha=0.2)
            ax3.set_facecolor(self.colors['card'])
            
        else:
            # Show placeholder
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, 'No data available yet.\nMake predictions to see trends here!', 
                   horizontalalignment='center', verticalalignment='center', 
                   transform=ax.transAxes, fontsize=14, color=self.colors['text_secondary'])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_facecolor(self.colors['card'])
        
        self.fig.tight_layout()
        self.canvas.draw()

def main():
    root = tk.Tk()
    app = ModernSleepQualityGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
