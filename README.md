# 🧋 CodeX Beverage Price Predictor

A machine learning-powered web application that predicts optimal price ranges for CodeX beverages based on consumer demographics, consumption habits, and brand preferences.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green)

## 🌟 Features

- **Interactive Web Interface**: User-friendly form with multiple input parameters
- **Real-time Predictions**: Instant price range predictions using XGBoost model
- **Beautiful UI**: Gradient backgrounds with smooth animations
- **Comprehensive Analysis**: Considers 15+ factors including demographics, consumption patterns, and brand preferences
- **Price Range Categories**: Predicts prices in 4 distinct ranges (₹50-100, ₹100-150, ₹150-200, ₹200-250)

## 📁 Project Structure

```
codex-beverage-predictor/
│
├── artifacts/
│   ├── best_model.json          # Trained XGBoost model
│   └── onehot_encoder.pkl       # OneHot encoder for categorical features
│
├── app.py                       # Main Streamlit application
├── requirements.txt             # Python dependencies
├── ss0                          # Screenshot
├── ss1                          # Screenshot
└── README.md                    # Project documentation
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Local Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/codex-beverage-predictor.git
   cd codex-beverage-predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open your browser**
   
   The app will automatically open at `http://localhost:8501`


## 🎯 How to Use

1. **Enter Demographics**: Age, gender, location zone, occupation, and income level
2. **Consumption Habits**: Weekly frequency, preferred size, consumption situations, health consciousness, and flavor preferences
3. **Brand Preferences**: Current brand status, brand awareness, decision factors, packaging preference, and purchase channel
4. **Get Prediction**: Click the "🎯 Predict Price Range" button to see the optimal price range

## 🧠 Model Information

- **Algorithm**: XGBoost Classifier
- **Features**: 24 engineered features including demographic, behavioral, and preference-based variables
- **Output**: 4 price range categories
- **Accuracy, Precision, Recall and F1**: above 92%

### Feature Engineering

The model includes several engineered features such as:
- **CF-AB Score**: Consumption frequency to brand awareness ratio
- **ZAS Score**: Zone and income interaction score
- **BSI**: Brand Switching Indicator

## 🎨 UI Features

- Animated gradient background
- Responsive design with glassmorphic effects
- Clean, organized input sections
- Visual feedback with color-coded results
- Mobile-friendly interface

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Machine learning powered by [XGBoost](https://xgboost.readthedocs.io/)
- Data processing with [Pandas](https://pandas.pydata.org/) and [Scikit-learn](https://scikit-learn.org/)

---

⭐ If you find this project useful, please consider giving it a star!
