import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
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

class SleepQualityGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Sleep Quality Predictor")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f8ff')
        
        # Initialize predictor
        self.predictor = SleepQualityPredictor()
        self.load_or_train_model()
        
        # History storage
        self.history_file = "sleep_history.json"
        self.load_history()
        
        # Setup GUI
        self.setup_styles()
        self.create_widgets()
        
    def setup_styles(self):
        """Setup custom styles for the GUI"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure styles
        style.configure('Title.TLabel', font=('Poppins', 24, 'bold'), background='#f0f8ff', foreground='#2c3e50')
        style.configure('Subtitle.TLabel', font=('Poppins', 12), background='#f0f8ff', foreground='#34495e')
        style.configure('Input.TLabel', font=('Poppins', 10), background='#f0f8ff', foreground='#2c3e50')
        style.configure('Predict.TButton', font=('Poppins', 12, 'bold'))
        style.configure('Result.TLabel', font=('Poppins', 14, 'bold'), background='#f0f8ff')
        
    def load_or_train_model(self):
        """Load existing model or train a new one"""
        try:
            self.predictor.load_model('sleep_quality_model.pkl')
        except:
            try:
                # Try to train model if dataset exists
                if os.path.exists('sleep_quality_dataset.csv'):
                    df = pd.read_csv('sleep_quality_dataset.csv')
                    X, y = self.predictor.preprocess_data(df)
                    self.predictor.train_models(X, y)
                    self.predictor.save_model()
                else:
                    # Generate dataset and train
                    from sleep_data_generator import generate_sleep_dataset
                    df = generate_sleep_dataset(1000)
                    df.to_csv('sleep_quality_dataset.csv', index=False)
                    X, y = self.predictor.preprocess_data(df)
                    self.predictor.train_models(X, y)
                    self.predictor.save_model()
            except Exception as e:
                messagebox.showerror("Model Error", f"Failed to load/train model: {str(e)}")
    
    def create_widgets(self):
        """Create all GUI widgets"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="😴 Sleep Quality Predictor", style='Title.TLabel')
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 10))
        
        subtitle_label = ttk.Label(main_frame, text="A smart way to monitor and improve your sleep", style='Subtitle.TLabel')
        subtitle_label.grid(row=1, column=0, columnspan=3, pady=(0, 20))
        
        # Left panel - Input form
        self.create_input_panel(main_frame)
        
        # Right panel - Results and history
        self.create_results_panel(main_frame)
        
        # Bottom panel - Visualizations
        self.create_visualization_panel(main_frame)
        
    def create_input_panel(self, parent):
        """Create input form panel"""
        input_frame = ttk.LabelFrame(parent, text="📝 Input Your Sleep Data", padding="15")
        input_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Input variables
        self.input_vars = {}
        
        # Sleep Duration
        ttk.Label(input_frame, text="Sleep Duration (hours):", style='Input.TLabel').grid(row=0, column=0, sticky=tk.W, pady=5)
        self.input_vars['sleep_duration'] = tk.DoubleVar(value=7.0)
        ttk.Scale(input_frame, from_=0, to=12, variable=self.input_vars['sleep_duration'], 
                 orient=tk.HORIZONTAL, length=200).grid(row=0, column=1, pady=5)
        ttk.Label(input_frame, textvariable=self.input_vars['sleep_duration']).grid(row=0, column=2, pady=5)
        
        # Bedtime
        ttk.Label(input_frame, text="Bedtime (24-hour):", style='Input.TLabel').grid(row=1, column=0, sticky=tk.W, pady=5)
        self.input_vars['bedtime_hour'] = tk.DoubleVar(value=23.0)
        bedtime_frame = ttk.Frame(input_frame)
        bedtime_frame.grid(row=1, column=1, pady=5)
        ttk.Spinbox(bedtime_frame, from_=0, to=23, textvariable=self.input_vars['bedtime_hour'], 
                   width=5, increment=0.5).pack(side=tk.LEFT)
        ttk.Label(bedtime_frame, text=":00").pack(side=tk.LEFT)
        
        # Wake-up Time
        ttk.Label(input_frame, text="Wake-up Time (24-hour):", style='Input.TLabel').grid(row=2, column=0, sticky=tk.W, pady=5)
        self.input_vars['wakeup_hour'] = tk.DoubleVar(value=7.0)
        wakeup_frame = ttk.Frame(input_frame)
        wakeup_frame.grid(row=2, column=1, pady=5)
        ttk.Spinbox(wakeup_frame, from_=0, to=23, textvariable=self.input_vars['wakeup_hour'], 
                   width=5, increment=0.5).pack(side=tk.LEFT)
        ttk.Label(wakeup_frame, text=":00").pack(side=tk.LEFT)
        
        # Caffeine Intake
        ttk.Label(input_frame, text="Caffeine Intake:", style='Input.TLabel').grid(row=3, column=0, sticky=tk.W, pady=5)
        self.input_vars['caffeine_intake'] = tk.StringVar(value="Low")
        caffeine_combo = ttk.Combobox(input_frame, textvariable=self.input_vars['caffeine_intake'], 
                                     values=["None", "Low", "Moderate", "High"], state="readonly", width=15)
        caffeine_combo.grid(row=3, column=1, pady=5, sticky=tk.W)
        
        # Exercise Duration
        ttk.Label(input_frame, text="Exercise Duration (minutes):", style='Input.TLabel').grid(row=4, column=0, sticky=tk.W, pady=5)
        self.input_vars['exercise_duration'] = tk.IntVar(value=30)
        ttk.Scale(input_frame, from_=0, to=180, variable=self.input_vars['exercise_duration'], 
                 orient=tk.HORIZONTAL, length=200).grid(row=4, column=1, pady=5)
        ttk.Label(input_frame, textvariable=self.input_vars['exercise_duration']).grid(row=4, column=2, pady=5)
        
        # Screen Time Before Bed
        ttk.Label(input_frame, text="Screen Time Before Bed (minutes):", style='Input.TLabel').grid(row=5, column=0, sticky=tk.W, pady=5)
        self.input_vars['screen_time'] = tk.IntVar(value=30)
        ttk.Scale(input_frame, from_=0, to=240, variable=self.input_vars['screen_time'], 
                 orient=tk.HORIZONTAL, length=200).grid(row=5, column=1, pady=5)
        ttk.Label(input_frame, textvariable=self.input_vars['screen_time']).grid(row=5, column=2, pady=5)
        
        # Stress Level
        ttk.Label(input_frame, text="Stress Level (0-10):", style='Input.TLabel').grid(row=6, column=0, sticky=tk.W, pady=5)
        self.input_vars['stress_level'] = tk.IntVar(value=5)
        ttk.Scale(input_frame, from_=0, to=10, variable=self.input_vars['stress_level'], 
                 orient=tk.HORIZONTAL, length=200).grid(row=6, column=1, pady=5)
        ttk.Label(input_frame, textvariable=self.input_vars['stress_level']).grid(row=6, column=2, pady=5)
        
        # Mood Before Sleep
        ttk.Label(input_frame, text="Mood Before Sleep:", style='Input.TLabel').grid(row=7, column=0, sticky=tk.W, pady=5)
        self.input_vars['mood'] = tk.StringVar(value="Neutral")
        mood_combo = ttk.Combobox(input_frame, textvariable=self.input_vars['mood'], 
                                  values=["Happy", "Neutral", "Sad", "Anxious"], state="readonly", width=15)
        mood_combo.grid(row=7, column=1, pady=5, sticky=tk.W)
        
        # Sleep Interruptions
        ttk.Label(input_frame, text="Sleep Interruptions:", style='Input.TLabel').grid(row=8, column=0, sticky=tk.W, pady=5)
        self.input_vars['interruptions'] = tk.StringVar(value="No")
        interruption_frame = ttk.Frame(input_frame)
        interruption_frame.grid(row=8, column=1, pady=5, sticky=tk.W)
        ttk.Radiobutton(interruption_frame, text="Yes", variable=self.input_vars['interruptions'], 
                       value="Yes").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(interruption_frame, text="No", variable=self.input_vars['interruptions'], 
                       value="No").pack(side=tk.LEFT, padx=5)
        
        # Buttons
        button_frame = ttk.Frame(input_frame)
        button_frame.grid(row=9, column=0, columnspan=3, pady=20)
        
        ttk.Button(button_frame, text="🔮 Predict Sleep Quality", 
                  command=self.predict_sleep_quality, style='Predict.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="🔄 Reset", 
                  command=self.reset_inputs).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="📊 View History", 
                  command=self.show_history).pack(side=tk.LEFT, padx=5)
        
    def create_results_panel(self, parent):
        """Create results panel"""
        results_frame = ttk.LabelFrame(parent, text="📈 Results & Recommendations", padding="15")
        results_frame.grid(row=2, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0))
        
        # Prediction result
        self.result_label = ttk.Label(results_frame, text="Enter your data and click 'Predict'", 
                                     style='Result.TLabel', foreground='#34495e')
        self.result_label.grid(row=0, column=0, pady=10)
        
        # Probability display
        self.prob_text = scrolledtext.ScrolledText(results_frame, height=8, width=40, wrap=tk.WORD)
        self.prob_text.grid(row=1, column=0, pady=10, sticky=(tk.W, tk.E))
        
        # Recommendations
        self.recommend_text = scrolledtext.ScrolledText(results_frame, height=10, width=40, wrap=tk.WORD)
        self.recommend_text.grid(row=2, column=0, pady=10, sticky=(tk.W, tk.E))
        
    def create_visualization_panel(self, parent):
        """Create visualization panel"""
        viz_frame = ttk.LabelFrame(parent, text="📊 Sleep Quality Trends", padding="15")
        viz_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=20)
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(12, 4), dpi=80)
        self.fig.patch.set_facecolor('#f0f8ff')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=viz_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initial empty plot
        self.update_visualization()
        
    def get_input_data(self):
        """Get input data from form"""
        mood_map = {"Happy": 0, "Neutral": 1, "Sad": 2, "Anxious": 3}
        caffeine_map = {"None": 0, "Low": 1, "Moderate": 2, "High": 3}
        
        return {
            'sleep_duration': self.input_vars['sleep_duration'].get(),
            'bedtime_hour': self.input_vars['bedtime_hour'].get(),
            'wakeup_hour': self.input_vars['wakeup_hour'].get(),
            'caffeine_intake': caffeine_map[self.input_vars['caffeine_intake'].get()],
            'exercise_duration': self.input_vars['exercise_duration'].get(),
            'screen_time': self.input_vars['screen_time'].get(),
            'stress_level': self.input_vars['stress_level'].get(),
            'mood': mood_map[self.input_vars['mood'].get()],
            'interruptions': 1 if self.input_vars['interruptions'].get() == "Yes" else 0
        }
    
    def predict_sleep_quality(self):
        """Predict sleep quality based on input"""
        try:
            input_data = self.get_input_data()
            predicted_quality, probabilities = self.predictor.predict_sleep_quality(input_data)
            
            # Update result label with color
            colors = {"Good": "#27ae60", "Average": "#f39c12", "Poor": "#e74c3c"}
            self.result_label.config(text=f"Predicted Sleep Quality: {predicted_quality}", 
                                   foreground=colors[predicted_quality])
            
            # Update probability display
            self.prob_text.delete(1.0, tk.END)
            prob_text = "📊 Prediction Confidence:\n\n"
            for quality, prob in probabilities.items():
                prob_text += f"{quality}: {prob:.1%}\n"
            self.prob_text.insert(1.0, prob_text)
            
            # Update recommendations
            recommendations = self.get_recommendations(input_data, predicted_quality)
            self.recommend_text.delete(1.0, tk.END)
            self.recommend_text.insert(1.0, "💡 Personalized Recommendations:\n\n" + recommendations)
            
            # Save to history
            self.save_to_history(input_data, predicted_quality, probabilities)
            
            # Update visualization
            self.update_visualization()
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Error predicting sleep quality: {str(e)}")
    
    def get_recommendations(self, input_data, predicted_quality):
        """Get personalized recommendations based on input and prediction"""
        recommendations = []
        
        if input_data['screen_time'] > 60:
            recommendations.append("• Reduce screen time by at least 30 minutes before bed.")
        
        if input_data['exercise_duration'] < 30:
            recommendations.append("• Try to get at least 30 minutes of exercise during the day.")
        
        if input_data['caffeine_intake'] >= 2:
            recommendations.append("• Consider reducing caffeine intake, especially after 2 PM.")
        
        if input_data['stress_level'] > 7:
            recommendations.append("• Practice relaxation techniques like meditation or deep breathing.")
        
        if not (22 <= input_data['bedtime_hour'] <= 24 or 0 <= input_data['bedtime_hour'] <= 1):
            recommendations.append("• Try to maintain a consistent bedtime between 10 PM - 12 AM.")
        
        if input_data['sleep_duration'] < 6.5:
            recommendations.append("• Aim for 7-9 hours of sleep per night for optimal health.")
        
        if input_data['interruptions'] == 1:
            recommendations.append("• Create a darker, quieter sleeping environment to reduce interruptions.")
        
        if predicted_quality == "Good":
            recommendations.append("• Great job! Keep maintaining these healthy sleep habits.")
        elif predicted_quality == "Average":
            recommendations.append("• You're doing okay, but there's room for improvement.")
        else:
            recommendations.append("• Focus on the areas above to significantly improve your sleep quality.")
        
        return "\n".join(recommendations)
    
    def reset_inputs(self):
        """Reset all input fields to default values"""
        self.input_vars['sleep_duration'].set(7.0)
        self.input_vars['bedtime_hour'].set(23.0)
        self.input_vars['wakeup_hour'].set(7.0)
        self.input_vars['caffeine_intake'].set("Low")
        self.input_vars['exercise_duration'].set(30)
        self.input_vars['screen_time'].set(30)
        self.input_vars['stress_level'].set(5)
        self.input_vars['mood'].set("Neutral")
        self.input_vars['interruptions'].set("No")
        
        # Clear results
        self.result_label.config(text="Enter your data and click 'Predict'", foreground='#34495e')
        self.prob_text.delete(1.0, tk.END)
        self.recommend_text.delete(1.0, tk.END)
    
    def save_to_history(self, input_data, predicted_quality, probabilities):
        """Save prediction to history"""
        history_entry = {
            'timestamp': datetime.now().isoformat(),
            'input_data': input_data,
            'predicted_quality': predicted_quality,
            'probabilities': probabilities
        }
        
        self.history.append(history_entry)
        
        # Keep only last 50 entries
        if len(self.history) > 50:
            self.history = self.history[-50:]
        
        # Save to file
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
        """Show prediction history in a new window"""
        history_window = tk.Toplevel(self.root)
        history_window.title("Sleep Quality History")
        history_window.geometry("800x600")
        history_window.configure(bg='#f0f8ff')
        
        # Create treeview for history
        columns = ('Date', 'Sleep Quality', 'Duration', 'Exercise', 'Screen Time', 'Stress')
        tree = ttk.Treeview(history_window, columns=columns, show='headings', height=20)
        
        # Define headings
        tree.heading('Date', text='Date & Time')
        tree.heading('Sleep Quality', text='Sleep Quality')
        tree.heading('Duration', text='Duration (h)')
        tree.heading('Exercise', text='Exercise (min)')
        tree.heading('Screen Time', text='Screen Time (min)')
        tree.heading('Stress', text='Stress Level')
        
        # Configure column widths
        tree.column('Date', width=150)
        tree.column('Sleep Quality', width=100)
        tree.column('Duration', width=80)
        tree.column('Exercise', width=80)
        tree.column('Screen Time', width=100)
        tree.column('Stress', width=80)
        
        # Add data
        for entry in reversed(self.history[-20:]):  # Show last 20 entries
            timestamp = datetime.fromisoformat(entry['timestamp'])
            date_str = timestamp.strftime("%Y-%m-%d %H:%M")
            
            tree.insert('', tk.END, values=(
                date_str,
                entry['predicted_quality'],
                f"{entry['input_data']['sleep_duration']:.1f}",
                entry['input_data']['exercise_duration'],
                entry['input_data']['screen_time'],
                entry['input_data']['stress_level']
            ))
        
        tree.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        # Close button
        ttk.Button(history_window, text="Close", 
                  command=history_window.destroy).pack(pady=10)
    
    def update_visualization(self):
        """Update visualization charts"""
        self.fig.clear()
        
        if len(self.history) > 0:
            # Create subplots
            ax1 = self.fig.add_subplot(131)
            ax2 = self.fig.add_subplot(132)
            ax3 = self.fig.add_subplot(133)
            
            # Prepare data
            recent_history = self.history[-10:]  # Last 10 entries
            dates = [datetime.fromisoformat(entry['timestamp']).strftime("%m/%d") for entry in recent_history]
            qualities = [entry['predicted_quality'] for entry in recent_history]
            
            # Convert quality to numeric for plotting
            quality_map = {'Poor': 1, 'Average': 2, 'Good': 3}
            quality_scores = [quality_map[q] for q in qualities]
            
            # Plot 1: Sleep Quality Trend
            ax1.plot(range(len(dates)), quality_scores, marker='o', linewidth=2, markersize=8, color='#3498db')
            ax1.set_title('Sleep Quality Trend', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Recent Entries')
            ax1.set_ylabel('Quality Score')
            ax1.set_ylim(0.5, 3.5)
            ax1.set_yticks([1, 2, 3])
            ax1.set_yticklabels(['Poor', 'Average', 'Good'])
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Quality Distribution
            quality_counts = pd.Series(qualities).value_counts()
            colors = {'Good': '#27ae60', 'Average': '#f39c12', 'Poor': '#e74c3c'}
            bar_colors = [colors.get(q, '#95a5a6') for q in quality_counts.index]
            ax2.bar(quality_counts.index, quality_counts.values, color=bar_colors)
            ax2.set_title('Quality Distribution', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Count')
            
            # Plot 3: Sleep Duration vs Quality
            durations = [entry['input_data']['sleep_duration'] for entry in recent_history]
            duration_colors = [colors[q] for q in qualities]
            ax3.scatter(durations, quality_scores, c=duration_colors, s=100, alpha=0.7)
            ax3.set_title('Duration vs Quality', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Sleep Duration (hours)')
            ax3.set_ylabel('Quality Score')
            ax3.set_ylim(0.5, 3.5)
            ax3.set_yticks([1, 2, 3])
            ax3.set_yticklabels(['Poor', 'Average', 'Good'])
            ax3.grid(True, alpha=0.3)
            
        else:
            # Show placeholder when no data
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, 'No data available yet.\nMake predictions to see trends here!', 
                   horizontalalignment='center', verticalalignment='center', 
                   transform=ax.transAxes, fontsize=14, color='#7f8c8d')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
        
        self.fig.tight_layout()
        self.canvas.draw()

def main():
    root = tk.Tk()
    app = SleepQualityGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
