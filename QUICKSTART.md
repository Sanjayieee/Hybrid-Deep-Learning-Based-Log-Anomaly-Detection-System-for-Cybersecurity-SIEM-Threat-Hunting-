# 🚀 Quick Start Guide

## AI-Powered Log Anomaly Detection

### Step-by-Step Setup and Execution

---

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 2GB RAM minimum (4GB recommended)
- 500MB free disk space

---

## 🔧 Installation

### 1. Install Python Dependencies

Open your terminal/command prompt in the project directory and run:

```bash
pip install -r requirements.txt
```

This will install all required packages:
- pandas
- numpy
- scikit-learn
- matplotlib
- plotly
- seaborn
- pyod
- streamlit
- kaleido
- scipy

**Installation time:** ~2-5 minutes (depending on internet speed)

---

## 🎯 Usage

### Step 1: Generate Sample Log Data

First, generate the synthetic log dataset:

```bash
python data_generator.py
```

**Output:**
- Creates `logs.csv` with 10,000 log entries
- Contains normal and anomalous behavior patterns
- Includes realistic security scenarios

**Expected time:** ~10-20 seconds

---

### Step 2: Run Complete Analysis

Execute the main analysis pipeline:

```bash
python main_analysis.py
```

**What it does:**
1. Loads and preprocesses log data
2. Trains multiple ML models (Isolation Forest, One-Class SVM, Autoencoder)
3. Detects anomalies
4. Generates visualizations
5. Creates detailed anomaly report

**Output files in `outputs/` directory:**
- `*_anomalies_report.csv` - Detailed list of detected anomalies
- `*_score_distribution.png` - Anomaly score distribution
- `*_timeline.html` - Interactive timeline (open in browser)
- `*_timeline.png` - Static timeline image
- `anomalies_by_user.png` - User-based anomaly analysis
- `anomalies_by_ip.png` - IP-based anomaly analysis
- `*_ratio.png` - Normal vs Anomaly ratio

**Expected time:** ~1-3 minutes

---

### Step 3: Launch Interactive Dashboard (BONUS)

Start the Streamlit web dashboard:

```bash
streamlit run dashboard.py
```

**Features:**
- Real-time anomaly detection
- Interactive filters (date, user, IP, status)
- Dynamic visualizations
- Download anomaly reports
- Threat level indicators

**Access:** Opens automatically in your browser at `http://localhost:8501`

Press `Ctrl+C` in terminal to stop the dashboard.

---

## 🧪 Testing Individual Components

### Test Data Generation Only
```bash
python data_generator.py
```

### Test Preprocessing Only
```bash
python preprocessing.py
```

### Test Models Only
```bash
python models.py
```

### Test Visualization Only
```bash
python visualization.py
```

---

## 📊 Understanding the Output

### Anomaly Report CSV Columns:
- **timestamp**: When the event occurred
- **source_ip**: Origin IP address
- **user**: User account involved
- **response_time**: Response time in milliseconds
- **bytes_sent**: Amount of data transferred
- **login_attempts**: Number of login attempts
- **status_code**: HTTP status code
- **anomaly_score**: Higher = more anomalous

### Anomaly Types Detected:
1. **Brute Force Attacks**: Multiple failed login attempts
2. **SQL Injection**: Malicious query patterns
3. **DDoS**: Service overload patterns
4. **Data Exfiltration**: Unusual large data transfers
5. **Suspicious Access**: Unknown IPs or users
6. **Unusual Timing**: Access at odd hours
7. **Port Scanning**: Rapid connection attempts

---

## 🎛️ Customization

### Adjust Anomaly Detection Sensitivity

Edit the contamination parameter in `main_analysis.py`:

```python
detector = AnomalyDetector(contamination=0.1)  # 10% expected anomalies
```

- Lower value (e.g., 0.05) = More strict, fewer anomalies detected
- Higher value (e.g., 0.20) = More lenient, more anomalies detected

### Change Dataset Size

Edit in `data_generator.py`:

```python
generator = LogDataGenerator(n_samples=10000, anomaly_ratio=0.1)
```

- `n_samples`: Total number of log entries
- `anomaly_ratio`: Proportion of anomalies (0.1 = 10%)

---

## 🔍 Troubleshooting

### Issue: "logs.csv not found"
**Solution:** Run `python data_generator.py` first

### Issue: "Module not found"
**Solution:** Run `pip install -r requirements.txt`

### Issue: Visualizations not displaying
**Solution:** 
- For PNG files: Check `outputs/` directory
- For HTML files: Open with a web browser
- For dashboard: Ensure port 8501 is available

### Issue: Low memory errors
**Solution:** Reduce dataset size in `data_generator.py`:
```python
generator = LogDataGenerator(n_samples=5000)  # Reduced from 10000
```

### Issue: Streamlit port already in use
**Solution:** Use a different port:
```bash
streamlit run dashboard.py --server.port 8502
```

---

## 📝 Typical Workflow

```
1. python data_generator.py       → Generate logs.csv
2. python main_analysis.py        → Run analysis, get reports
3. Review outputs/ directory      → Check visualizations
4. streamlit run dashboard.py     → Interactive exploration
5. Analyze anomalies_report.csv   → Investigate threats
```

---

## 🎓 Learning Resources

### Understanding the ML Models:

**Isolation Forest:**
- Fast and efficient
- Works by isolating anomalies in decision trees
- Best for high-dimensional data

**One-Class SVM:**
- Creates a boundary around normal data
- Points outside = anomalies
- Good for complex patterns

**Autoencoder (if PyOD available):**
- Neural network approach
- Learns to reconstruct normal data
- High reconstruction error = anomaly

---

## 💡 Best Practices

1. **Start small**: Test with 5,000 logs before scaling up
2. **Review visuals**: Check graphs before diving into CSV
3. **Use filters**: Dashboard filters help narrow down threats
4. **Adjust sensitivity**: Tune contamination based on your needs
5. **Regular updates**: Retrain models with new data periodically

---

## 📞 Need Help?

- Check README.md for detailed documentation
- Review code comments in each module
- All scripts have `--help` or docstrings

---

## ✅ Success Checklist

- [ ] Python 3.8+ installed
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Data generated (`logs.csv` created)
- [ ] Analysis completed (`outputs/` folder populated)
- [ ] Visualizations reviewed
- [ ] Dashboard launched successfully
- [ ] Anomaly report examined

---

**🎉 You're all set! Happy threat hunting!**
