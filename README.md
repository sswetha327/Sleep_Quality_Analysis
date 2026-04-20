# 😴 Sleep Quality Predictor

A comprehensive Machine Learning-based application that analyzes lifestyle, behavioral, and physiological factors to predict and improve sleep quality.

## 🎯 Project Overview

Sleep is essential for physical and mental well-being. This project uses supervised machine learning algorithms to predict sleep quality based on daily habits and health data, providing users with actionable insights to improve their sleep health.

## ✨ Features

- **🤖 ML-Powered Predictions**: Uses Random Forest, Logistic Regression, Decision Tree, and SVM algorithms
- **📊 Interactive GUI**: User-friendly interface with real-time predictions
- **📈 Trend Visualization**: Track sleep quality patterns over time
- **💡 Personalized Recommendations**: Get tailored tips based on your sleep data
- **📝 History Tracking**: Monitor your sleep quality progress
- **🎨 Beautiful Design**: Calming sleep-themed UI with soft blues and purples

## 🔧 Technologies Used

### Language
- **Python 3.x**

### Core Libraries
- **scikit-learn** - Machine learning model training and evaluation
- **pandas & NumPy** - Data preprocessing and manipulation
- **matplotlib & seaborn** - Data visualization
- **tkinter** - GUI framework
- **joblib** - Model serialization

### ML Algorithms
- Random Forest
- Logistic Regression
- Decision Tree
- Support Vector Machine (SVM)

## 📋 Input Features

The application analyzes the following factors:

- **Sleep Duration** (hours)
- **Bedtime** (24-hour format)
- **Wake-up Time** (24-hour format)
- **Caffeine Intake** (None/Low/Moderate/High)
- **Exercise Duration** (minutes)
- **Screen Time Before Bed** (minutes)
- **Stress Level** (0-10 scale)
- **Mood Before Sleep** (Happy/Neutral/Sad/Anxious)
- **Sleep Interruptions** (Yes/No)

## 🎯 Output Categories

- **Good Sleep** (7-9 hours, optimal conditions)
- **Average Sleep** (some room for improvement)
- **Poor Sleep** (needs significant improvement)

## 🚀 Quick Start

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Installation

1. **Clone or download the project files**
   ```bash
   # Navigate to the project directory
   cd /path/to/sleep-quality-predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python main.py
   ```

### Alternative: Direct GUI Launch
```bash
python sleep_gui.py
```

## 📁 Project Structure

```
sleep-quality-predictor/
├── main.py                 # Main application entry point
├── sleep_gui.py           # GUI application
├── sleep_model.py         # ML models and prediction logic
├── sleep_data_generator.py # Dataset generation
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── sleep_quality_dataset.csv  # Generated dataset
├── sleep_quality_model.pkl    # Trained ML model
└── sleep_history.json    # User prediction history
```

## 🎮 How to Use

1. **Launch the Application**
   - Run `python main.py` to start the GUI

2. **Enter Your Sleep Data**
   - Fill in all the input fields with your daily sleep information
   - Use sliders for numeric values and dropdowns for categorical data

3. **Get Prediction**
   - Click "🔮 Predict Sleep Quality" to see your results
   - View the confidence scores for each category

4. **Read Recommendations**
   - Get personalized tips to improve your sleep quality
   - Focus on the areas that need the most attention

5. **Track Progress**
   - Click "📊 View History" to see your past predictions
   - Monitor trends in the visualization panel

## 🤖 ML Model Details

### Data Generation
- Generates 1000 synthetic sleep records based on realistic sleep patterns
- Features are engineered to capture sleep quality determinants

### Model Training
- Trains 4 different ML algorithms
- Automatically selects the best-performing model
- Uses cross-validation for robust evaluation

### Feature Engineering
- Sleep efficiency calculation
- Bedtime and exercise scoring
- Screen time and caffeine penalties
- Composite feature creation for better predictions

## 📊 Visualization Features

- **Sleep Quality Trend**: Line chart showing quality scores over time
- **Quality Distribution**: Bar chart of Good/Average/Poor sleep counts
- **Duration vs Quality**: Scatter plot showing relationship between sleep duration and quality

## 💡 Personalized Recommendations

The app provides context-aware suggestions based on:

- High screen time before bed
- Insufficient exercise
- Excessive caffeine intake
- High stress levels
- Irregular sleep schedules
- Sleep interruptions

## 🔧 Model Performance

The application automatically evaluates and selects the best model based on accuracy. Typical performance metrics:

- **Random Forest**: Usually performs best with ~85-90% accuracy
- **Logistic Regression**: Good baseline with ~80-85% accuracy
- **Decision Tree**: Interpretable with ~75-85% accuracy
- **SVM**: Strong performance with ~82-88% accuracy

## 🎨 Design Features

- **Color Scheme**: Soft blues (#3498db) and purples for calming effect
- **Typography**: Clean, readable fonts (Poppins/Roboto style)
- **Icons**: Sleep-themed emojis for visual appeal
- **Responsive Layout**: Adapts to different screen sizes
- **Interactive Elements**: Smooth sliders and intuitive controls

## 📈 Future Enhancements

- **Mobile App**: Convert to React Native or Flutter app
- **Web Integration**: Deploy as a web application
- **Wearable Integration**: Connect with fitness trackers
- **Advanced Analytics**: Sleep cycle analysis
- **Multi-language Support**: Internationalization
- **Voice Input**: Add speech recognition for data entry

## 🐛 Troubleshooting

### Common Issues

1. **Model Not Found**
   - The application automatically trains a model if none exists
   - Ensure you have internet connection for first-time setup

2. **GUI Not Launching**
   - Check if tkinter is installed: `python -m tkinter`
   - On macOS: tkinter comes pre-installed with Python
   - On Linux: `sudo apt-get install python3-tk`

3. **Import Errors**
   - Install all dependencies: `pip install -r requirements.txt`
   - Check Python version compatibility (3.7+)

4. **Performance Issues**
   - The model training happens only once on first run
   - Subsequent launches use the pre-trained model

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and enhancement requests.

## 📞 Support

For any questions or issues, please check the troubleshooting section or create an issue in the project repository.

---

**Sweet Dreams! 😴💤**
